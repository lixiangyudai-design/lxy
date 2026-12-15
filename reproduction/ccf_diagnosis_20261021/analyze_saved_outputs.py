"""CPU-only diagnosis from existing validation outputs and small CCF deltas.

No model inference, training, Test access, source edits or threshold search.
One attenuation factor0.1 is fixed before this analysis, not scanned on val.
"""
from pathlib import Path
import sys,json,re,csv,hashlib
import numpy as np
import torch
from sklearn.metrics import average_precision_score,roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from reproduction.ccf_residual_20261021 import CrossMaskResidual
SRC=ROOT/'reproduction/ccf_preparation_20261021/verified_small'
OUT=Path(__file__).resolve().parent
CLASSES=['no_amd','dry_amd','PCV','wet_amd']
ALPHA=.1


def score_stats(s,y):
    y=y.astype(int);pred=s.argmax(1);one=np.eye(4)[y]
    cm=np.bincount(y*4+pred,minlength=16).reshape(4,4);tp=cm.diagonal()
    rec=tp/cm.sum(1);tn=len(y)-cm.sum(0)-cm.sum(1)+tp;spec=tn/(len(y)-cm.sum(1))
    s2=np.divide(2*rec*spec,rec+spec,out=np.zeros(4),where=(rec+spec)>0)
    p=tp/np.maximum(cm.sum(0),1);f=2*tp/(cm.sum(0)+cm.sum(1))
    logp=s-np.logaddexp.reduce(s,axis=1,keepdims=True);prob=np.exp(logp)
    ce=-logp[np.arange(len(y)),y]
    return {'mAP':float(average_precision_score(one,s,average='macro')),
            'mAUC':float(roc_auc_score(one,s,average='macro')),'mS2':float(s2.mean()),
            'Precision':float(p.mean()),'Recall':float(rec.mean()),'F1':float(f.mean()),
            'Accuracy':float((y==pred).mean()),'confusion_matrix':cm.tolist(),
            'predicted_counts':np.bincount(pred,minlength=4).tolist(),'recall':rec.tolist(),
            'specificity':spec.tolist(),'class_S2':s2.tolist(),'CE':float(ce.mean()),
            'class_CE':[float(ce[y==c].mean()) for c in range(4)],
            'brier':float(np.square(prob-one).sum(1).mean()),
            'mean_confidence_on_errors':float(prob.max(1)[pred!=y].mean()) if np.any(pred!=y) else None}


if __name__=='__main__':
    torch.set_num_threads(4)
    base=np.load(SRC/'screen/validation_step0000.npz',allow_pickle=False)
    z0=base['scores'].astype(np.float64);y=base['labels'];ids=base['ids'];p0=z0.argmax(1)
    baseline=score_stats(z0,y);bcenter=z0-z0.mean(1,keepdims=True)
    result={'state':'ANALYZED','scope':'saved-output arithmetic / CPU parameter inspection, no model rerun or training',
            'fixed_attenuation_before_analysis':ALPHA,'baseline':baseline,'trajectory':[],
            'input_sha256':{},'no_test':True,'new_GPU_inference':False,'new_training':False}
    case_rows=[]
    for path in sorted((SRC/'screen').glob('validation_step*.npz')):
        z=np.load(path,allow_pickle=False)
        assert np.array_equal(z['ids'],ids) and np.array_equal(z['labels'],y)
        s=z['scores'].astype(np.float64);step=int(path.stem[-4:]);d=s-z0;dc=d-d.mean(1,keepdims=True)
        pred=s.argmax(1);metrics=score_stats(s,y)
        base_other=z0.copy();base_other[np.arange(len(y)),y]=-np.inf
        candidate_other=s.copy();candidate_other[np.arange(len(y)),y]=-np.inf
        margin0=z0[np.arange(len(y)),y]-base_other.max(1)
        margin1=s[np.arange(len(y)),y]-candidate_other.max(1)
        wrong=(p0==y)&(pred!=y);correct=(p0!=y)&(pred==y)
        corrected_counts=np.bincount(y[correct],minlength=4).tolist()
        damaged_counts=np.bincount(y[wrong],minlength=4).tolist()
        conf0=z0-np.logaddexp.reduce(z0,axis=1,keepdims=True)
        conf1=s-np.logaddexp.reduce(s,axis=1,keepdims=True)
        row={'iteration':step,'metrics':metrics,
             'effective_centered_delta_RMS':float(np.sqrt(np.mean(dc**2))),
             'baseline_centered_logit_RMS':float(np.sqrt(np.mean(bcenter**2))),
             'effective_delta_to_baseline_RMS_ratio':float(np.sqrt(np.mean(dc**2))/np.sqrt(np.mean(bcenter**2))),
             'mean_centered_class_logit_change':dc.mean(0).tolist(),
             'class_mean_PCV_minus_wet_logit_change':[float((d[:,2]-d[:,3])[y==c].mean()) for c in range(4)],
             'mean_KL_base_to_candidate':float(np.mean(np.sum(np.exp(conf0)*(conf0-conf1),axis=1))),
             'changed_predictions':int((pred!=p0).sum()),'correct_to_wrong':int(wrong.sum()),
             'wrong_to_correct':int(correct.sum()),'corrected_class_counts':corrected_counts,
             'damaged_class_counts':damaged_counts,
             'mean_true_margin_change_by_class':[float((margin1-margin0)[y==c].mean()) for c in range(4)],
             'class_mS2_contribution_change_pp':((np.array(metrics['class_S2'])-baseline['class_S2'])*25).tolist()}
        if step in [147,1470]:
            # This is an arithmetic counterfactual on saved, rounded logits only.
            # It is not a fresh trained checkpoint or an actual BF16 model replay.
            scaled=z0+ALPHA*d
            row['fixed_0p1_saved_logit_counterfactual']=score_stats(scaled,y)
            row['fixed_0p1_pred_flips_vs_baseline']=int((scaled.argmax(1)!=p0).sum())
            for i in range(len(y)):
                case_rows.append({'step':step,'id':str(ids[i]),'label':CLASSES[y[i]],
                    'base_pred':CLASSES[p0[i]],'ccf_pred':CLASSES[pred[i]],
                    'base_correct':bool(p0[i]==y[i]),'ccf_correct':bool(pred[i]==y[i]),
                    'base_true_margin':float(margin0[i]),'ccf_true_margin':float(margin1[i]),
                    'delta_no':float(dc[i,0]),'delta_dry':float(dc[i,1]),
                    'delta_PCV':float(dc[i,2]),'delta_wet':float(dc[i,3])})
            row['damaged_cases']=[str(v) for v in ids[wrong]]
            row['corrected_cases']=[str(v) for v in ids[correct]]
        result['trajectory'].append(row)
        result['input_sha256'][str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    init=CrossMaskResidual().state_dict();stats={}
    for name in ['best_ccf_delta.pt','final_ccf_delta.pt']:
        path=next((SRC/'outputs').rglob(name));sd=torch.load(path,map_location='cpu',weights_only=True)['ccf_state_dict']
        stats[name]={k:{'norm':float(v.norm()),'initial_norm':float(init[k].norm()),
                       'change_norm':float((v-init[k]).norm()),'max_abs':float(v.abs().max())} for k,v in sd.items()}
        result['input_sha256'][str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    result['parameter_stats']=stats
    log=SRC/'pipeline_logs/ccf_seed0_screen_20261021.log';records=[]
    pattern=r'iteration (\d+), loss=([\d.e+-]+), lr=([\d.e+-]+), metric=([\d.e+-]+)'
    for line in log.read_text().splitlines():
        m=re.search(pattern,line)
        if m:records.append(dict(step=int(m[1]),total_train_loss=float(m[2]),lr=float(m[3]),minibatch_AP=float(m[4])))
    assert len(records)==1470
    result['train_log_windows']={}
    for label,start,end in [('first147',1,147),('middle147',663,809),('last147',1324,1470)]:
        rows=[r for r in records if start<=r['step']<=end]
        result['train_log_windows'][label]={'mean_total_loss':float(np.mean([r['total_train_loss'] for r in rows])),
                                           'mean_minibatch_AP':float(np.mean([r['minibatch_AP'] for r in rows]))}
    result['scheduler']={'warmup_steps':147,'configured_total_steps':50*147,'actual_cap':1470,
                         'first_logged_lr':records[0]['lr'],'logged_lr_step147':records[146]['lr'],
                         'final_logged_lr':records[-1]['lr'],
                         'final_to_peak_ratio':records[-1]['lr']/max(r['lr'] for r in records),
                         'observation':'Schedule retained original50-epoch horizon; did not anneal close to zero within10-epoch screen. This was intentional protocol reuse, not a scheduler implementation bug.'}
    result['balanced_training_label_counts']={'no_amd':292,'dry_amd':292,'PCV':292,'wet_amd':292}
    result['validation_counts']=np.bincount(y,minlength=4).tolist()
    (OUT/'saved_output_diagnosis.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    with (OUT/'case_margin_changes.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(case_rows[0]));w.writeheader();w.writerows(case_rows)
    short={'baseline':baseline,'best':result['trajectory'][1], 'final':result['trajectory'][-1],
           'weights':stats,'scheduler':result['scheduler'],'train_log_windows':result['train_log_windows']}
    print(json.dumps(short))
