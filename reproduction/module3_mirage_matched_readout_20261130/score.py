"""Train two matched linear OCT heads and audit unique held-out correction coverage."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
CHAIN = REPRO/'ei_correction_calibration_protocol_20261118'
OLDER = REPRO/'module3_slice_signal_repair_20261130'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def certified(path, expected, inputs):
    assert sha(path)==expected,path
    inputs[str(path)]=expected
    return path


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def arrays(path, expected, inputs):
    with np.load(certified(path,expected,inputs),allow_pickle=False) as f:
        return dict(f)


def table(name, rows):
    with (HERE/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ei_inputs(plan, split, inputs):
    root = REPRO/'ei_oct_cross_layer_cls_20261119'
    cross = read(root/'protocol.json')
    assert cross['original_checkpoint_SHA256']==plan['ei_checkpoint_SHA256']
    result = root/'server_results/cuda_run'
    fit = arrays(result/'fit390.npz','204c5e672fc4ef35c85ff7e2579bec712c48a7fb77ea43f492ef982288b6f35a',inputs)
    held = arrays(result/'held122.npz','fe51fed743b915d331cb6392f3be8504f0e69fc3471c909c7fe95edd684b13b8',inputs)
    stage_receipt = read(CHAIN/'verified_download/calibration_export_completed.json')
    assert stage_receipt['checkpoint_SHA256']==plan['ei_checkpoint_SHA256']
    c = arrays(CHAIN/'verified_download/calibration97_outputs.npz','c32bfe39b8f37177ae8adf8c2bd635ff13993501a611d6605005edd28e4aff2e',inputs)
    assert stage_receipt['outputs_SHA256']['calibration97_outputs.npz']==inputs[str(CHAIN/'verified_download/calibration97_outputs.npz')]
    original_fit = arrays(REPRO/'ei_full_cls_train390_readout_20261118/verified_download/train390_outputs.npz',
                          '4449231bd80fe3cf382a30917ce24e2f21cf7d3f42281758fa34f40a671a2df0',inputs)
    assert np.array_equal(fit['ids'],original_fit['ids']) and np.array_equal(fit['final_cls'],original_fit['OCT_mean_CLS'])
    original_held = arrays(REPRO/'ei_pre_int_oct_holdout122_20261118/fixed_holdout122_scores.npz',
                           '44a408a542c1769358d13605d6c93e5432c1dc09c2361a789b8beb54b038cdb3',inputs)
    for key in ('ids','labels','counts','EI_mean','OCT_second_mean'):
        assert np.array_equal(held[key],original_held[key])
    c['final_cls']=c['OCT_mean_CLS']
    groups = {'upstream_ids':fit,'calibration_ids':c,'development_ids':held}
    for role,b in groups.items():
        assert b['ids'].tolist()==split[role]
        assert b['final_cls'].shape==(len(split[role]),768)
        assert np.isfinite(b['final_cls']).all()
    return groups


def references():
    spec = importlib.util.spec_from_file_location('previous_module3',OLDER/'audit.py')
    archived = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archived)
    old,a,_,setup = archived.load_archived()
    roles = {'calibration_ids':old.historical_input('calibration97',**setup),
             'development_ids':old.historical_input('development122',**setup)}
    return a,roles


def fit_head(x,y):
    scale = StandardScaler().fit(x)
    head = LogisticRegression(C=1,solver='lbfgs',class_weight='balanced',max_iter=2000)
    with threadpool_limits(limits=2):
        head.fit(scale.transform(x),y)
    assert head.n_iter_.max()<head.max_iter and head.coef_.shape==(4,768)
    assert head.classes_.tolist()==[0,1,2,3]
    return scale,head


def main():
    plan = read(HERE/'protocol.json')
    receipt = read(HERE/'extraction_receipt.json')
    assert receipt['records']==609 and receipt['slices']==950 and receipt['trained_parameters']==0 and not receipt['official_test_read']
    sources = {}
    split = read(certified(CHAIN/'split_execution.json',plan['split_SHA256'],sources))
    mirage = arrays(HERE/'mirage_embeddings.npz',receipt['output_SHA256'],sources)
    ei = ei_inputs(plan,split,sources)
    asst,previous = references()
    role_names = list(plan['roles'])
    all_ids = [r for k in role_names for r in ei[k]['ids']]
    assert mirage['ids'].tolist()==all_ids and len(set(all_ids))==609
    assert np.array_equal(mirage['counts'],np.concatenate([ei[k]['counts'] for k in role_names]))
    targets = ei['upstream_ids']['labels']
    assert np.bincount(targets,minlength=4).tolist()==[99,12,92,187]
    offset = np.r_[0,np.cumsum([len(ei[r]['ids']) for r in role_names])]
    m = {r:mirage['mean'][a:b] for r,a,b in zip(role_names,offset[:-1],offset[1:])}
    inputs = {'EI_OCT_linear':{r:ei[r]['final_cls'].astype(np.float64) for r in role_names},
              'MIRAGE_OCT_linear':{r:m[r].astype(np.float64) for r in role_names}}
    trained = {stage:fit_head(x['upstream_ids'],targets) for stage,x in inputs.items()}
    for name,(norm,est) in trained.items():
        with (HERE/f'{name}.npz').open('xb') as f:
            np.savez_compressed(f,center=norm.mean_,scale=norm.scale_,coefficient=est.coef_,intercept=est.intercept_)
    totals, classes, coverage, cases, metrics_by_role = [],[],[],[],{}
    payload={}
    for role,reference in previous.items():
        y = ei[role]['labels']
        assert np.array_equal(reference['y'],y) and np.array_equal(reference['ids'],ei[role]['ids'])
        logits = {'historical_module2':reference['base'],'historical_protected_M3':reference['old']}
        for name,(scale,head) in trained.items():
            logits[name] = head.decision_function(scale.transform(inputs[name][role]))
        pred = {name:s.argmax(1) for name,s in logits.items()}
        ok = {name:z==y for name,z in pred.items()}
        base = ok['historical_protected_M3']
        only_ei = ~base & ok['EI_OCT_linear'] & ~ok['MIRAGE_OCT_linear']
        only_mirage = ~base & ~ok['EI_OCT_linear'] & ok['MIRAGE_OCT_linear']
        both = ~base & ok['EI_OCT_linear'] & ok['MIRAGE_OCT_linear']
        for label,mask in [('all',np.ones_like(y,dtype=bool)),*[(k,y==i) for i,k in enumerate(asst.CLASSES)]]:
            coverage.append(dict(role=role,cls=label,N=int(mask.sum()),old_errors=int((mask&~base).sum()),
                                 EI_unique=int((mask&only_ei).sum()),MIRAGE_unique=int((mask&only_mirage).sum()),
                                 both=int((mask&both).sum()),neither=int((mask&~base&~only_ei&~only_mirage&~both).sum())))
        metrics_by_role[role] = {}
        for name,scores in logits.items():
            value = asst.original.evaluate(scores,y)['metrics']['softmax']
            metrics_by_role[role][name] = value
            totals.append(dict(role=role,arm=name,N=len(y),correct=int(ok[name].sum()),
                               repaired_vs_M3=int((~base&ok[name]).sum()),harmed_vs_M3=int((base&~ok[name]).sum()),
                               **{k:value[k] for k in ('accuracy','Precision','Recall','F1','mAP','mAUC','mS2')}))
            for c,k in enumerate(asst.CLASSES):
                classes.append(dict(role=role,arm=name,cls=k,N=value['class_support'][c],
                                    recall=value['recall'][c],AP=value['class_AP'][c],AUC=value['class_AUC'][c],
                                    **{f'pred_{l}':v for l,v in zip(asst.CLASSES,value['confusion_matrix'][c])}))
            payload[role+'_'+name] = scores
        payload[role+'_ids']=reference['ids']
        payload[role+'_labels']=y
        for i,rid in enumerate(reference['ids']):
            cases.append(dict(role=role,record_id=rid,truth=asst.CLASSES[y[i]],
                              **{name:asst.CLASSES[z[i]] for name,z in pred.items()}))
    u = next(r for r in coverage if r['role']=='development_ids' and r['cls']=='all')
    held = metrics_by_role['development_ids']
    new,old = held['MIRAGE_OCT_linear'],held['EI_OCT_linear']
    checks = dict(unique_correct=u['MIRAGE_unique']>u['EI_unique'], better_F1_or_mAP=(new['F1']>old['F1'] or new['mAP']>old['mAP']),
                  accuracy=new['accuracy']>=old['accuracy'], pcv_and_wet=all(new['recall'][i]>=old['recall'][i] for i in (2,3)))
    table('metrics.csv',totals)
    table('per_class.csv',classes)
    table('unique_coverage.csv',coverage)
    table('per_record.csv',cases)
    with (HERE/'predictions.npz').open('xb') as f:
        np.savez_compressed(f,**payload)
    with (HERE/'comparison_receipt.json').open('x',encoding='utf-8') as f:
        json.dump(dict(gate_pass=all(checks.values()),checks=checks,fit_records=390,heldout_roles=[97,122],
                       independent_patient_claim=False,official_test_read=False,encoder_weight_updates=0,
                       only_heads_fitted=True,source_SHA256=sources),f,indent=2)
    print(json.dumps(dict(checks=checks,metrics=totals,held_coverage=u)))


if __name__=='__main__':
    main()
