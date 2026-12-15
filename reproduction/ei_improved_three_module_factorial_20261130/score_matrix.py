"""Score all eight locked combinations from aligned fresh frozen exports."""
from pathlib import Path
import csv
import hashlib
import itertools
import json
import sys

import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import cohen_kappa_score, log_loss, roc_auc_score

HERE=Path(__file__).resolve().parent
R=HERE.parent
M1=R/'msra_extra_oct_selector_formal_20261128'
M2=R/'module2_scores_only_formal_Test_20261128'
M3=R/'module3_preserve_module2_commits_20261129'
HOLD=R/'ei_m3_flip_only_holdout122_20261123'
CHECK=R/'ei_m3_confirmed_flip_independent_readiness_20261123'
sys.path[:0]=[str(x) for x in (M2,M3,HOLD,CHECK,R/'ei_dsmil_patch_interface_20261108',R/'ei_formal_Test_fixed8_20261116')]
from scores_readout import Module2ScoreReadout
from protected_writeback import guarded_writeback
from frozen_writeback import confirm_oct_flip
from evaluate import candidate, verify_sources
from single_label_metrics import CLASS_NAMES, evaluate

HASHES={}

def pin(path,digest=None):
    actual=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest is None or actual==digest,str(path)
    HASHES[str(path.relative_to(R.parent))]=actual
    return path

def read(path,digest=None):
    return json.loads(pin(path,digest).read_text(encoding='utf-8-sig'))

def arrays(path,digest=None):
    with np.load(pin(path,digest),allow_pickle=False) as z:
        return dict(z)

def save(name,rows):
    with (HERE/name).open('x',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def save_json(name,d):
    with (HERE/name).open('x',encoding='utf-8') as f:
        json.dump(d,f,indent=2,ensure_ascii=False,allow_nan=False)

def branch(pack,m1):
    switch=pack['m1_switched'] if m1 else np.zeros(len(pack['ids']),dtype=bool)
    row_mask=np.repeat(switch,pack['counts'])
    chosen={}
    for field in ('single','f','mean_oct','g','maps','slice_scores'):
        original=pack[('base_' if m1 else 'plain_')+field]
        rank=pack['rank_'+field]
        mask=row_mask if field in ('maps','slice_scores') else switch
        dimensions=(len(mask),)+(1,)*(original.ndim-1)
        chosen[field]=np.where(mask.reshape(dimensions),rank,original)
    if m1:
        assert np.array_equal(chosen['single'],pack['m1_single'])
    chosen.update(counts=pack['counts'],offsets=pack['offsets'])
    return chosen

def compute(b,mask,head,params):
    with torch.inference_mode():
        v=torch.from_numpy
        slices=[v(b['slice_scores'][i:j]) for i,j in zip(b['offsets'][:-1],b['offsets'][1:])]
        if mask[1]=='1':
            out,trace=head(v(b['f']),v(b['mean_oct']),slices,v(b['g']),diagnostics=True)
            s=out.numpy()
            commit=trace['committed'].numpy()
            assert np.array_equal(s.argmax(1)!=trace['original'].numpy().argmax(1),commit)
            assert np.array_equal(s[~commit],trace['original'].numpy()[~commit])
            single=b['counts']==1
            expected=(torch.stack((v(b['f']),v(b['mean_oct'])),dim=1)*v(b['g']).unsqueeze(-1)).sum(1).numpy()
            assert not commit[single].any() and np.array_equal(s[single],expected[single])
        else:
            s=b['single']
            commit=np.zeros(len(s),dtype=bool)
    confirmed=np.zeros(len(s),dtype=bool)
    applied=confirmed.copy()
    if mask[2]=='1':
        proposal=candidate(b,s,params)[0]['flip_only']
        _,confirmed=confirm_oct_flip(s,proposal,b['slice_scores'],b['offsets'])
        pred,applied=guarded_writeback(s,proposal,confirmed,commit)
        assert np.array_equal(pred[~applied],s[~applied])
        assert np.array_equal(pred.argmax(1)!=s.argmax(1),applied)
    else:
        pred=s
    return np.asarray(pred,dtype=np.float64),commit,confirmed,applied

def outcomes(split,mask,scores,y,orig):
    result=evaluate(scores,y)
    e=result['metrics']['softmax']
    p=scores.argmax(1)
    correct=(p==y)
    old=orig.argmax(1)==y
    cm=np.asarray(e['confusion_matrix'])
    prob=softmax(scores,axis=1)
    conf=prob.max(1)
    ib=np.clip(np.searchsorted(np.linspace(0,1,16),conf,side='left')-1,0,14)
    ece=sum(float((ib==i).mean())*abs(float(correct[ib==i].mean())-float(conf[ib==i].mean()))
            for i in range(15) if (ib==i).any())
    pair=np.isin(y,(2,3))
    def ra(i): return e['recall'][i]
    summary=dict(split=split,combination=mask,M1=int(mask[0]),M2=int(mask[1]),M3=int(mask[2]),N=len(y),correct=int(correct.sum()),
        Accuracy=e['accuracy'],Macro_Precision=e['Precision'],Macro_Recall=e['Recall'],Macro_F1=e['F1'],
        mAP=e['mAP'],mAUC=e['mAUC'],mS2=e['mS2'],Macro_Specificity=float(np.mean(e['specificity'])),
        Kappa=float(cohen_kappa_score(y,p)),ECE_15=ece,Log_Loss=float(log_loss(y,prob,labels=np.arange(4))),
        PCV_vs_wet_AUC=float(roc_auc_score(y[pair]==2,scores[pair,2]-scores[pair,3])),
        PCV_recall=ra(2),wet_recall=ra(3),PCV_to_wet=int(cm[2,3]),wet_to_PCV=int(cm[3,2]),
        repaired_vs_EI=int((~old&correct).sum()),new_errors_vs_EI=int((old&~correct).sum()))
    for k in ('weighted','micro'):
        summary.update({k+'_'+label:v for label,v in result['averaging'][k].items()})
    classes=[dict(split=split,combination=mask,label=label,N=int(cm[i].sum()),correct=int(cm[i,i]),
                  Precision=e['class_precision'][i],Recall=e['recall'][i],F1=e['class_F1'][i],
                  AP=e['class_AP'][i],AUC=e['class_AUC'][i],Specificity=e['specificity'][i],S2=e['class_S2'][i],
                  **{'pred_'+name:int(cm[i,j]) for j,name in enumerate(CLASS_NAMES)})
             for i,label in enumerate(CLASS_NAMES)]
    assert sum(c['correct'] for c in classes)==summary['correct']
    return summary,classes,result['metrics']['raw']

def main():
    protocol=read(HERE/'matrix_protocol.json')
    upstream=read(M1/'test_protocol.json',protocol['module1_protocol_SHA256'])
    settings=read(M2/'locked_protocol.json',protocol['module2_protocol_SHA256'])
    protect=read(M3/'protection_receipt.json',protocol['module3_receipt_SHA256'])
    frozen,params=verify_sources()
    assert upstream['base_checkpoint_SHA256']!=settings['checkpoint_sha256']
    assert frozen['ei_checkpoint_sha256']==settings['checkpoint_sha256']
    for file,directory,digest in (
            ('protected_writeback.py',M3,protect['rule_sha256']),
            ('scores_readout.py',M2,settings['readout_sha256']),
            ('fit.py',R/'ei_m3_spatial_evidence_matched_20261123',frozen['feature_code_sha256']),
            ('fit_sealed.json',R/'ei_m3_spatial_evidence_matched_20261123',frozen['fit_sealed_sha256'])):
        pin(directory/file,digest)
    source_pins=read(R/'ei_m3_confirmed_flip_mixed119_20261123/protocol.json')['source_SHA256']
    pin(CHECK/'frozen_writeback.py',source_pins['reproduction/'+CHECK.name+'/frozen_writeback.py'])
    pin(HOLD/'evaluate.py',source_pins['reproduction/'+HOLD.name+'/evaluate.py'])
    pin(R/'ei_formal_Test_fixed8_20261116/single_label_metrics.py')
    head=Module2ScoreReadout(pin(M2/'fixed_heads.json',settings['fixed_head_sha256'])).eval()
    remote=HERE/'verified_remote'
    files=read(remote/'SHA256.json')
    exp=read(remote/'completed.json',files['completed.json'])
    launch=next(x for x in (json.loads(l) for l in pin(HERE/'server_events.jsonl').read_text().splitlines())
                if x['event']=='launched')
    for name,digest in launch['SHA256'].items():
        pin(HERE/name,digest)
    assert exp['optimizer_updates']==0 and exp['model_state_unchanged'] and exp['dev_module1_exact']
    m1_test_receipt=read(M1/'verified_remote/completed.json')
    m1_test=arrays(M1/'verified_remote/test_outputs.npz',m1_test_receipt['output_SHA256'])
    stored,bclass,raw_rows,records,edges=[],[],[],[],[]
    observed={}
    for split,key in (('development79','val'),('formal_test79','test')):
        digest=files[split+'.npz']
        assert digest==exp['exports'][split]['SHA256']
        p=arrays(remote/(split+'.npz'),digest)
        observed[split]=set(p['ids'])
        assert len(observed[split])==79
        anno=pin(R.parent/f'datasplit/mmc-amd_{key}/anno.txt',upstream['annotation_SHA256'][key])
        reference=[r.rsplit('\t',1) for r in anno.read_text(encoding='utf-8-sig').splitlines() if r.strip()]
        assert p['ids'].tolist()==[i for i,y in reference]
        assert [CLASS_NAMES[i] for i in p['labels']]==[y for i,y in reference]
        if key=='test':
            for old,new in [('ids','ids'),('labels','labels'),('counts','counts'),('single','base_single'),
                            ('rank','rank_single'),('selector','m1_single'),('eligible','m1_eligible'),('switched','m1_switched')]:
                assert np.array_equal(m1_test[old],p[new]),old
        b={str(i):branch(p,bool(i)) for i in (0,1)}
        z={mask:compute(b[mask[0]],mask,head,params) for mask in protocol['matrix']}
        assert len(z)==8 and set(z)=={''.join(t) for t in itertools.product('01',repeat=3)}
        assert np.array_equal(z['100'][0],p['m1_single']) and np.array_equal(z['000'][0],p['plain_single'])
        y=p['labels']
        for mask,(s,m2,m3_checked,m3_applied) in z.items():
            row,cls,raw=outcomes(split,mask,s,y,z['000'][0])
            row.update(M1_switches=int(p['m1_switched'].sum()) if mask[0]=='1' else 0,
                       M2_score_commits=int(m2.sum()),M3_confirmed=int(m3_checked.sum()),
                       M3_blocked_by_M2=int((m3_checked&~m3_applied).sum()),M3_applied=int(m3_applied.sum()))
            stored.append(row)
            bclass.extend(cls)
            raw_rows.append(dict(split=split,combination=mask,raw_logit_mAP=raw['mAP'],raw_logit_mAUC=raw['mAUC']))
            probabilities=softmax(s,axis=1)
            for i,rid in enumerate(p['ids']):
                records.append(dict(split=split,combination=mask,record_id=rid,truth=CLASS_NAMES[y[i]],
                    prediction=CLASS_NAMES[s[i].argmax()],OCT_count=int(p['counts'][i]),
                    module1_switch=bool(mask[0]=='1' and p['m1_switched'][i]),module2_committed=bool(m2[i]),
                    module3_confirmed=bool(m3_checked[i]),module3_applied=bool(m3_applied[i]),
                    **{k+'_logit':float(s[i,j]) for j,k in enumerate(CLASS_NAMES)},
                    **{k+'_prob':float(probabilities[i,j]) for j,k in enumerate(CLASS_NAMES)}))
            for i,val in enumerate(mask):
                if val=='0':
                    continue
                old=mask[:i]+'0'+mask[i+1:]
                a=z[old][0].argmax(1)
                current=s.argmax(1)
                gain=(a!=y)&(current==y)
                harm=(a==y)&(current!=y)
                edges.append(dict(split=split,module=i+1,before=old,after=mask,correct_before=int((a==y).sum()),
                    correct_after=int((current==y).sum()),repaired=int(gain.sum()),new_errors=int(harm.sum()),
                    net=int(gain.sum()-harm.sum()),prediction_changes=int((a!=current).sum())))
    assert observed['development79'].isdisjoint(observed['formal_test79'])
    assert len(stored)==16 and len(bclass)==64 and len(records)==16*79 and len(edges)==24
    save('overall_metrics.csv',stored)
    save('per_class_metrics.csv',bclass)
    save('per_record_predictions.csv',records)
    save('incremental_ablation.csv',edges)
    save('raw_logits_reference.csv',raw_rows)
    save_json('results.json',dict(overall=stored,classes=bclass,edges=edges,raw_reference=raw_rows))
    save_json('receipt.json',dict(input_SHA256=HASHES,official_n_per_cohort=79,source_EI_checkpoint=upstream['base_checkpoint_SHA256'],
         module1_bitwise_replay_both_cohorts=True,head_training_checkpoint=settings['checkpoint_sha256'],
         transfers_frozen=True,patient_independence='UNKNOWN',partition_already_used=True,
         GPU=exp['device'],server_export_seconds=exp['seconds'],peak_GPU_MiB=exp['peak_allocated']/1024**2,
         optimizer_updates=0,model_state_unchanged=True))
    for r in stored:
        print(r['split'],r['combination'],r['correct'],*(round(100*r[k],4) for k in ('Macro_F1','mAP','mAUC','mS2')))

if __name__=='__main__':
    main()

