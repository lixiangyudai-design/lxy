"""Evaluate equally sized low-capacity classifier probes from the two boxes."""
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
REPRO=HERE.parent
BASE=REPRO/'module3_mirage_matched_readout_20261130'
sys.path.insert(0,str(BASE))
from score import arrays, certified, ei_inputs, fit_head, read, sha

spec=importlib.util.spec_from_file_location('previous_fixed_comparison',REPRO/'module3_mirage_local_patch_20261130'/'compare_local.py')
reference_code=importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference_code)
evaluate=reference_code.evaluate

BASELINE='historical_protected_M3'
GLOBAL='MIRAGE_OCT_linear'
CAND='MIRAGE_PED_box'
CTRL='MIRAGE_mirror_box'
CLASSES=('no_amd','dry_amd','pcv','wet_amd')


def write_rows(path,rows):
    with (HERE/path).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def measure_direction(anchor, scores, truth, eligibility, source, target):
    mask=eligibility & (anchor==source) & (scores.argmax(1)==target)
    true_repair=mask & (truth==target)
    harm=mask & (truth==source)
    wrong_to_wrong=mask & ~(true_repair|harm)
    margin=scores[:,target]-scores[:,source]
    a,b=margin[true_repair],margin[harm]
    diff=a[:,None]-b
    at5=np.sort(a)[-5] if len(a)>=5 else None
    return dict(proposals=int(mask.sum()),repairs=len(a),harms=len(b),
                wrong_to_wrong=int(wrong_to_wrong.sum()),
                directional_net=len(a)-len(b),
                ranking_auc=float(((diff>0).sum()+0.5*(diff==0).sum())/diff.size) if diff.size else None,
                harms_at_5_repairs=int((b>=at5).sum()) if at5 is not None else None)


def main():
    sources={}
    plan=read(certified(BASE/'protocol.json','8733ddecdf059bf3a9b538a49c08a82ac562dcb440291327e135ec8aaf6e506c',sources))
    history=arrays(BASE/'predictions.npz','f71b8e9a30a48a1fb086dd6430d238304ff43a56d52c88b50bfc7ea3133f997b',sources)
    receipt=read(HERE/'feature_receipt.json')
    assert receipt['protocol_SHA256']==sha(HERE/'protocol.json') and not receipt['official_test_read']
    assert receipt['finite'] and receipt['global_cls_replay_exact'] and receipt['mirrored_geometry_exact']
    feature=arrays(HERE/'region_features.npz',receipt['features_SHA256'],sources)
    split=read(certified(REPRO/'ei_correction_calibration_protocol_20261118'/'split_execution.json',plan['split_SHA256'],sources))
    ei=ei_inputs(plan,split,sources)
    offset=0
    grouped={}
    for role,size in plan['roles'].items():
        rr=slice(offset,offset+size)
        assert feature['ids'][rr].tolist()==split[role]==ei[role]['ids'].tolist()
        np.testing.assert_array_equal(feature['counts'][rr],ei[role]['counts'])
        grouped[role]=dict(ids=feature['ids'][rr],has_box=feature['available'][rr],
                           candidate=feature['mean'][rr,0].astype(np.float64),
                           control=feature['mean'][rr,1].astype(np.float64),labels=ei[role]['labels'])
        offset+=size
    assert offset==609
    train=grouped['upstream_ids']
    assert np.bincount(train['labels']).tolist()==[99,12,92,187]
    native_heads={name:fit_head(train[field],train['labels']) for name,field in ((CAND,'candidate'),(CTRL,'control'))}
    for arm,(scale,head) in native_heads.items():
        assert head.coef_.size+head.intercept_.size==3076
        with (HERE/f'{arm}_head.npz').open('xb') as f:
            np.savez_compressed(f,center=scale.mean_,scale=scale.scale_,weights=head.coef_,bias=head.intercept_)
    metrics,directions,cases,confusions=[],[],[],[]
    logits_export={}
    coverage={}
    for cohort in ('calibration_ids','development_ids'):
        group=grouped[cohort]
        y=group['labels']
        np.testing.assert_array_equal(y,history[f'{cohort}_labels'])
        np.testing.assert_array_equal(group['ids'],history[f'{cohort}_ids'])
        elig=group['has_box']
        coverage[cohort]={'records':len(y),'with_ROI':int(elig.sum()),'without_ROI':int((~elig).sum())}
        logits={name:history[f'{cohort}_{name}'] for name in (BASELINE,GLOBAL)}
        for name,field in [(CAND,'candidate'),(CTRL,'control')]:
            S,H=native_heads[name]
            logits[name]=H.decision_function(S.transform(group[field]))
        pred={k:v.argmax(1) for k,v in logits.items()}
        anchor=pred[BASELINE]
        for arm,value in logits.items():
            p,cm,m,pc=evaluate(value,y)
            metrics.append(dict(cohort=cohort,arm=arm,N=len(y),correct=int((p==y).sum()),**m))
            for i,label in enumerate(CLASSES):
                confusions.append(dict(cohort=cohort,arm=arm,truth=label,N=int(cm[i].sum()),correct=int(cm[i,i]),
                                       **dict(zip(CLASSES,cm[i].tolist()))))
            if arm != BASELINE:
                for direction in ((3,2),(2,3)):
                    s,t=direction
                    dirs=dict(cohort=cohort,arm=arm,direction=f'{CLASSES[s]}_to_{CLASSES[t]}')
                    directions.append(dict(**dirs,scope='box_eligible_common',**measure_direction(anchor,value,y,elig,s,t)))
                    if arm==GLOBAL:
                        directions.append(dict(**dirs,scope='historical_full',**measure_direction(anchor,value,y,np.ones_like(elig),s,t)))
            logits_export[f'{cohort}_{arm}']=value
        logits_export[f'{cohort}_labels']=y
        logits_export[f'{cohort}_ids']=group['ids']
        logits_export[f'{cohort}_has_box']=elig
        for i,rid in enumerate(group['ids']):
            cases.append(dict(cohort=cohort,id=rid,truth=CLASSES[y[i]],with_box=bool(elig[i]),
                              **{a:CLASSES[v[i]] for a,v in pred.items()}))
    d={r['arm']:r for r in directions if r['cohort']=='development_ids' and r['direction']=='wet_amd_to_pcv'
       and r['scope']=='box_eligible_common'}
    a,b,g=d[CAND],d[CTRL],d[GLOBAL]
    gates=dict(keep_five_pcv_repairs=a['repairs']>=5,keep_mirror_pcv_repairs=a['repairs']>=b['repairs'],
               fewer_harms_than_mirror=a['harms']<b['harms'],fewer_harms_than_global=a['harms']<g['harms'])
    for name, rows in [('metrics.csv',metrics),('directional_changes.csv',directions),
                       ('per_record.csv',cases),('per_class_confusions.csv',confusions)]:
        write_rows(name,rows)
    pred_path=HERE/'predictions.npz'
    with pred_path.open('xb') as f:
        np.savez_compressed(f,**logits_export)
    record=dict(gates=gates,passed=all(gates.values()),coverage=coverage,parameters_per_head=3076,
                locked_train_rows=390,no_fusion_fitting=True,official_test_read=False,predictions_SHA256=sha(pred_path),
                baseline_source_SHA256=sources)
    with (HERE/'comparison_receipt.json').open('x',encoding='utf-8') as f:
        json.dump(record,f,indent=2)
    print(json.dumps(dict(primary_tests=gates,primary_table=d,coverage=coverage),indent=2),flush=True)


if __name__=='__main__':
    main()
