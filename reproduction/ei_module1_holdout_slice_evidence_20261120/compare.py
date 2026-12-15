import csv, hashlib, json, sys, time
from pathlib import Path
from collections import Counter
import numpy as np

H=Path(__file__).resolve().parent
R=H.parent
sys.path.insert(0,str(R/'ei_module1_remaining_error_audit_20261120'))
from audit import reweighting_geometry, prob, C, margin

fixed=R/'ei_pre_int_oct_holdout122_20261118/fixed_holdout122_scores.npz'
entry=H/'server_results/holdout122_per_slice_logits.npz'
audit=H/'server_results/completion.json'
cal=R/'ei_correction_calibration_protocol_20261118/verified_download/calibration97_outputs.npz'
first=R/'ei_pre_int_evidence_20261118/first_stage_calibration97.npz'
checkpoint="6d2c61ceaeadece3743fc4fd97eca78b909cb30c93878d438bf26fff7d213bee"

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def npz(path,keys=None):
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in (keys or f.files)}
def write(name,rows):
    assert rows
    with (H/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def run(name,base,slices):
    assert all(np.array_equal(base[k],slices[k]) for k in ('ids','labels','counts'))
    n=len(base['labels'])
    y=base['labels']
    assert len(set(base['ids'].tolist()))==n
    assert np.array_equal(np.diff(slices['offsets']),base['counts'])
    assert slices['offsets'][-1]==len(slices['paths'])==len(slices['per_image_scores'])
    m=np.stack([prob(base[k]) for k in ('OCT_first','CFP_second','OCT_second_mean','EI_mean')],axis=1)
    p=(m[:,0]+m[:,3])*.5
    pred=p.argmax(1)
    assert n== (122 if name=='train_excluded122' else 97) and int((pred==y).sum())==(103 if n==122 else 84)
    rows=[]
    for i,rid in enumerate(base['ids']):
        a,b=slices['offsets'][i:i+2]
        paths=slices['paths'][a:b]
        assert paths.tolist()==sorted(rid.split(',',1)[1].split())
        ls=slices['per_image_scores'][a:b].astype(np.float64)
        ps=prob(ls); ys=int(y[i]); correct=pred[i]==ys
        assert np.isfinite(ls).all() and ls.shape==(base['counts'][i],4)
        d=ls[:,2]-ls[:,3]
        to_other=ls[:,3]-ls[:,2] if ys==2 else ls[:,2]-ls[:,3]
        individual_top1=np.array([margin(q,ys)>0 for q in ps])
        g0,s0=reweighting_geometry(m[i],ys)
        g1,s1=reweighting_geometry(np.vstack((m[i],ps)),ys)
        main_true_top1=sum(margin(q,ys)>0 for q in m[i])
        any_opponent=(to_other>0).any() if ys in (2,3) else None
        other_top1=(ls.argmax(1)==(3 if ys==2 else 2)).any() if ys in (2,3) else None
        rows.append(dict(split=name,record_id=rid,truth=C[ys],B0_pred=C[pred[i]],B0_correct=bool(correct),K=int(b-a),
            main_true_top1_count=main_true_top1,slice_true_top1_count=int(individual_top1.sum()),
            main_mix_status=s0,main_mix_max_true_margin=g0,extended_mix_status=s1,extended_mix_max_true_margin=g1,
            strict_lost_signal=bool(not correct and main_true_top1==0 and s0=='INFEASIBLE' and individual_top1.any()),
            any_opposite_pair=bool(any_opponent) if ys in (2,3) else None,
            any_opposite_class_top1=bool(other_top1) if ys in (2,3) else None,
            pcv_wet_cross_zero=bool(d.min()<0<d.max()),pcv_minus_wet_min=float(d.min()),pcv_minus_wet_mean=float(d.mean()),
            pcv_minus_wet_max=float(d.max()),pcv_minus_wet_range=float(d.max()-d.min()),
            slice_truth_top1_paths=';'.join(paths[individual_top1].tolist()),
            individual_scores=json.dumps(ls.tolist(),separators=(',',':'))))
    return rows

start=time.monotonic()
receipts=read(H/'server_results/SHA256.json')
for n,h in receipts.items():assert sha(H/'server_results'/n)==h
ex=read(audit)
assert ex['status']=='COMPLETE' and ex['optimizer_steps']==0 and not ex['Test'] and not ex['calibration97_forward']
assert ex['all_original_holdout_arrays_bitwise_equal'] and ex['output_SHA256']==sha(entry)
assert ex['protocol_SHA256']==sha(H/'protocol.json')
assert checkpoint in ex['input_SHA256'].values() and ex['slices']==194
inputs={fixed:'44a408a542c1769358d13605d6c93e5432c1dc09c2361a789b8beb54b038cdb3',cal:'c32bfe39b8f37177ae8adf8c2bd635ff13993501a611d6605005edd28e4aff2e',
        first:'e1db26333ed650b79e644c3bfb4a48d56f9654727d0b2a1ee62b8d4e0e869add'}
for f,digest in inputs.items():assert sha(f)==digest
db=npz(cal,('ids','labels','counts','paths','offsets','per_image_scores','CFP','mean','OCT_mean'))
fa=npz(first,('ids','labels','OCT_first'))
assert all(np.array_equal(fa[k],db[k]) for k in ('ids','labels'))
old=run('development97',dict(db,CFP_second=db['CFP'],EI_mean=db['mean'],OCT_second_mean=db['OCT_mean'],OCT_first=fa['OCT_first']),db)
new=run('train_excluded122',npz(fixed),npz(entry))
assert not set(r['record_id'] for r in old)&set(r['record_id'] for r in new)
by=[]
for rr in (old,new):
    for c in ('ALL','pcv','wet_amd'):
        for b0_ok in (False,True):
            r=[r for r in rr if (c=='ALL' or r['truth']==c) and r['B0_correct']==b0_ok and r['K']>1]
            by.append(dict(split=rr[0]['split'],truth=c,B0_correct=b0_ok,n_multi_OCT=len(r),
                strict_lost_signal=sum(s['strict_lost_signal'] for s in r),
                any_opposite_pair=sum(s['any_opposite_pair']==True for s in r),
                any_opposite_class_top1=sum(s['any_opposite_class_top1']==True for s in r),
                total_pair_cases=sum(s['truth'] in ('pcv','wet_amd') for s in r),
                crossing_pair_sign=sum(s['pcv_wet_cross_zero'] for s in r),
                range_median=float(np.median([s['pcv_minus_wet_range'] for s in r])) if r else None,
                already_main_mix_feasible=sum(s['main_mix_status']=='STRICTLY_FEASIBLE' for s in r),
                extended_mix_feasible=sum(s['extended_mix_status']=='STRICTLY_FEASIBLE' for s in r)))
write('per_record_slice_evidence.csv',old+new)
write('multi_oct_correct_error_summary.csv',by)
cases=[r for r in old+new if r['strict_lost_signal']]
assert len([r for r in cases if r['split']=='development97'])==2
write('strict_lost_signal_cases.csv',cases)
record=dict(status='COMPLETE_NO_RULE_FIT', checkpoint_SHA256=checkpoint, counts={'97':dict(correct=sum(r['B0_correct'] for r in old),strict_lost_signal=sum(r['strict_lost_signal'] for r in old)), '122':dict(correct=sum(r['B0_correct'] for r in new),strict_lost_signal=sum(r['strict_lost_signal'] for r in new))},
            earliest_forward_completion=ex, input_SHA256={str(f):h for f,h in inputs.items()}, no_new_model_training=True,
            patient_independence='UNKNOWN', development97_new_forward=False, accessed_Test=False, groups=by, elapsed_seconds=time.monotonic()-start)
with (H/'offline_execution.json').open('x',encoding='utf-8') as f:json.dump(record,f,ensure_ascii=False,allow_nan=False,indent=2)
print(json.dumps(record['counts'],ensure_ascii=False))
for r in by: print(r)
for r in cases: print(r['split'],r['record_id'],r['B0_pred'],r['slice_truth_top1_paths'])