"""Evaluate the fixed Patch candidate and its label-free flip-only writeback."""
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PATCH = HERE.parent/'ei_m3_spatial_evidence_matched_20261123'
AUDIT = HERE.parent/'ei_m3_pcv_ranking_attribution_20261123'
CHAIN = HERE.parent/'ei_correction_calibration_protocol_20261118'
BASE = HERE.parent/'ei_m3_calibration97_pair_build_20261123'
sys.path.insert(0,str(PATCH))
import fit as original


def verify_sources():
    lock = original.read(HERE/'protocol.json')
    src = lock['frozen_ancestors']
    assert original.sha(PATCH/'fit.py')==src['feature_code_sha256']
    assert original.sha(PATCH/'fit_sealed.json')==src['fit_sealed_sha256']
    assert original.sha(AUDIT/'outcome.json')==src['calibration_ranking_receipt_sha256']
    f = original.read(PATCH/'fit_sealed.json')
    assert f['fit_only'] and f['calibration_opened_after_fit']
    return src, f['parameters']['permuted_layout']


def candidate(bag,z,param):
    assert len(bag['offsets'])==len(z)+1
    assert np.array_equal(np.diff(bag['offsets']),bag['counts'])
    assert bag['offsets'][0]==0 and int(bag['offsets'][-1])==len(bag['maps'])
    x = original.views(bag)['permuted_layout']
    d = ((x-param['mean'])/param['scale'])@param['coefficients']+param['intercept']
    full,active,blocked = original.apply(z,d)
    flips = z.argmax(1)!=full.argmax(1)
    flip_only = np.where(flips[:,None],full,z.astype(float))
    assert np.array_equal(flip_only[~flips],z[~flips])
    assert np.array_equal(flip_only[flips],full[flips])
    assert np.array_equal(flip_only.argmax(1),full.argmax(1))
    assert np.allclose(original.softmax(flip_only,axis=1)[:,:2],
                       original.softmax(z.astype(float),axis=1)[:,:2],atol=1e-12,rtol=0)
    return dict(baseline=z,full_patch=full,flip_only=flip_only),d,active,blocked


def smoke():
    src,param = verify_sources()
    exp = original.read(PATCH/'server_results/export_complete.json')
    old = original.read(PATCH/'outcome.json')
    receipt = original.read(BASE/'server_results/backbone_completed.json')
    data,z = original.load_role('calibration97','calibration97.npz',97,exp,receipt)
    outputs,_,_,_ = candidate(data,z['base'],param)
    frozen = original.arrays(PATCH/'calibration_outputs.npz',old['hashes']['calibration_outputs.npz'])
    assert np.array_equal(frozen['ids'],z['ids'])
    assert np.array_equal(outputs['full_patch'],frozen['permuted_layout'])
    replay = original.read(AUDIT/'outcome.json')['results']['permuted_layout']['metrics']['only_corrected']
    m = original.evaluate(outputs['flip_only'],z['labels'])['metrics']['softmax']
    assert all(m[key]==replay[key] for key in ('mAP','mAUC'))
    correct = int((outputs['flip_only'].argmax(1)==z['labels']).sum())
    assert correct==replay['correct']
    result=dict(status='INTERFACE_AND_OLD_CACHED_REPLAY_PASS',same_patch_arrays_exact=True,
        fit_SHA256=src['fit_sealed_sha256'],correct=correct,calibration_mAP=m['mAP'],calibration_mAUC=m['mAUC'],
        new_model_runs=0,holdout_evaluated=False)
    if not (HERE/'calibration_interface_check.json').exists():
        original.write(HERE/'calibration_interface_check.json',result)
    print(result)


def evaluate_holdout():
    src,param = verify_sources()
    assert original.read(HERE/'calibration_interface_check.json')['same_patch_arrays_exact']
    exp = original.read(HERE/'server_results/export_complete.json')
    match = {'frozen_state_SHA256':'frozen_model_state_sha256','checkpoint_sha256':'ei_checkpoint_sha256',
             'adapter_sha256':'adapter_checkpoint_sha256'}
    assert all(exp[key]==src[value] for key,value in match.items())
    assert exp['protocol_SHA256']==original.sha(HERE/'protocol.json')
    assert exp['state']=='COMPLETE' and set(exp['exports'])=={'development122'} and not exp['excluded_roles_read']
    entry = exp['exports']['development122']
    annotation = CHAIN/'collections/development122/anno.txt'
    assert original.sha(annotation)==src['holdout_annotation_sha256']==entry['annotation_SHA256']
    manifest = CHAIN/'split_execution.json'
    assert original.sha(manifest)==src['split_sha256']
    roles = original.read(manifest)
    expected = [line.rsplit('\t',1) for line in annotation.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    d = original.arrays(HERE/'server_results'/entry['path'],entry['sha256'])
    assert d['ids'].tolist()==roles['development_ids']==[row[0] for row in expected]
    assert len(set(d['ids']))==122 and not set(d['ids']) & set(roles['upstream_ids']+roles['calibration_ids'])
    y = d['labels']
    assert [original.CLASS_NAMES[j] for j in y]==[row[1] for row in expected]
    assert np.bincount(y,minlength=4).tolist()==[31,4,29,58]
    assert np.array_equal((np.stack((d['f'],d['o']),1)*d['g'][:,:,None]).sum(1),d['base'])
    outputs,residual,active,blocked = candidate(d,d['base'],param)
    base = d['base'].argmax(1)
    old = base==y
    rows, per_class, details = [],[],[]
    preds = {name:z.argmax(1) for name,z in outputs.items()}
    for name,z in outputs.items():
        m = original.evaluate(z,y)['metrics']['softmax']
        p = preds[name]
        good = p==y
        rows.append(dict(condition=name,N=len(y),correct=int(good.sum()),repaired=int((~old&good).sum()),
                         harmed=int((old&~good).sum()),flips=int((p!=base).sum()),
                         **{k:m[k] for k in ('mAP','mAUC','mS2','Precision','Recall','F1','accuracy')}))
        for c,label in enumerate(original.CLASS_NAMES):
            subset = y==c
            per_class.append(dict(condition=name,class_name=label,N=int(subset.sum()),correct=int((subset&good).sum()),
                              repaired=int((subset&~old&good).sum()),harmed=int((subset&old&~good).sum()),
                              AP=m['class_AP'][c],AUC=m['class_AUC'][c],Recall=m['recall'][c],
                              Precision=m['class_precision'][c],F1=m['class_F1'][c],S2=m['class_S2'][c],
                              confusion_row=str(m['confusion_matrix'][c])))
    probabilities={name:original.softmax(z.astype(float),axis=1) for name,z in outputs.items()}
    for i,rid in enumerate(d['ids']):
        r=dict(record_id=rid,true_class=original.CLASS_NAMES[y[i]],OCT_count=int(d['counts'][i]),
               eligible=bool(original.eligible(d['base'])[i]),full_active=bool(active[i]),full_blocked=bool(blocked[i]),
               signed_patch_residual=float(residual[i]))
        for name,z in outputs.items():
            pred=preds[name][i]
            r[name+'_prediction']=original.CLASS_NAMES[pred]
            r[name+'_repaired']=int(not old[i] and pred==y[i])
            r[name+'_harmed']=int(old[i] and pred!=y[i])
            for k,cl in enumerate(original.CLASS_NAMES):
                r[name+'_'+cl+'_logit']=float(z[i,k])
                r[name+'_'+cl+'_prob']=float(probabilities[name][i,k])
        details.append(r)
    original.csvdump(HERE/'holdout_metrics.csv',rows)
    original.csvdump(HERE/'holdout_per_class.csv',per_class)
    original.csvdump(HERE/'holdout_per_record.csv',details)
    with (HERE/'holdout_outputs.npz').open('xb') as stream:
        np.savez_compressed(stream,ids=d['ids'],labels=y,patch_residual=residual,**outputs)
    b,_,s = rows
    gates=dict(net_correct_positive=s['correct']>b['correct'],zero_harms=s['harmed']==0,
               mAP_protected=s['mAP']>=b['mAP'],mAUC_protected=s['mAUC']>=b['mAUC'],
               macro_F1_protected=s['F1']>=b['F1'],
               all_class_recall_protected=all(t['Recall']>=u['Recall'] for t,u in zip(per_class[8:12],per_class[:4])))
    output=dict(N=len(y),metrics=rows,by_class=per_class,gate=gates,passes=all(gates.values()),
                patient_independence='UNKNOWN',previous_studies_used_role=True,retraining_performed=False,
                model_updates=0,threshold_search=False,formal_Test_accessed=False,joined119_accessed=False)
    original.write(HERE/'outcome.json',output)
    print(output)


if __name__=='__main__':
    {'smoke':smoke,'holdout':evaluate_holdout}[sys.argv[1]]()

