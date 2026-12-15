"""NumPy-only review of saved derivatives; no model import or parameter update."""
from pathlib import Path
import csv, json, hashlib, time
import numpy as np

P=Path(__file__).resolve().parent
start=time.monotonic(); reads={}
def mark(p):
    reads[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    return p
def js(p):return json.loads(mark(p).read_text(encoding='utf-8'))
def table(p):
    with mark(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
receipt=js(P/'objective_gradient_receipt.json')
split=js(P.parent/'trust4conflict_prior_anchor_repair_20261114/split_locked.json')
rows=table(P/'per_record_correction_direction.csv')
cosrows=table(P/'subgroup_gradient_cosines.csv')
path=Path(next(k for k in receipt['source_SHA256'] if k.endswith('train_endpoint_diagnostics.npz')))
assert hashlib.sha256(path.read_bytes()).hexdigest()==receipt['source_SHA256'][str(path)]
fit=np.asarray(split['fit_indices'])
with np.load(mark(path),allow_pickle=False) as z:
    ids=z['ids'][fit];y=z['labels'][fit]
    f=z['CFP'][0,fit].astype(np.float64);o=z['corrected'][0,fit].astype(np.float64)
    route=z['route'][0,fit].astype(np.float64);base=z['prediction'][0,fit].astype(np.float64)
assert ids.tolist()==[r['record_id'] for r in rows]==split['fit_ids']
assert np.array_equal(y,[int(r['true_class']) for r in rows])
actions=np.asarray([r['action'] for r in rows])
protect=actions=='KEEP_OR_SAFE_INTERVAL'
correct=np.isin(actions,['INCREASE_CFP','INCREASE_OCT'])
assert np.array_equal(base.argmax(1)==y,protect)
delta_dot=np.asarray([float(r['delta_direction']) for r in rows])
scale=route.prod(1)/route.sum(1)
score_dot=(f-o)*scale[:,None]*delta_dot[:,None]
margin_dot=score_dot[np.arange(len(y)),y,None]-score_dot
prob=np.exp(base-base.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
err=prob.copy();err[np.arange(len(y)),y]-=1
ce_dot=(err*score_dot).sum(1)
assert np.max(np.abs(ce_dot-[float(r['CE_direction']) for r in rows]))<1e-12
rival=np.arange(4)[None,:]!=y[:,None]
pairdot=margin_dot[rival].reshape(-1,3)
assert np.array_equal((pairdot<0).sum(1),[int(r['decreasing_true_vs_rival_margins']) for r in rows])
assert np.max(np.abs(pairdot.min(1)-[float(r['true_margin_direction_min']) for r in rows]))<1e-12
assert np.max(np.abs(pairdot.max(1)-[float(r['true_margin_direction_max']) for r in rows]))<1e-12
with np.load(mark(P/'zero_update_gradients_NOT_WEIGHTS.npz'),allow_pickle=False) as z:
    saved={k:z[k].copy() for k in z.files}
G=saved['correction_gradient']
assert G.shape==(97,) and np.isfinite(G).all()
assert np.count_nonzero(G[:88])==0
assert np.count_nonzero(saved['protection_gradient'])==0
weighted_class=(5*saved['pcv_correction']+23*saved['wet_correction'])/28
weighted_action=(27*saved['increase_CFP']+saved['increase_OCT'])/28
class_error=float(np.max(np.abs(G-weighted_class)))
action_error=float(np.max(np.abs(G-weighted_action)))
assert class_error<1e-6 and action_error<1e-6
cos_error=0.
for r in cosrows:
    a=saved[r['group_a']];b=saved[r['group_b']]
    actual=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
    cos_error=max(cos_error,abs(actual-float(r['cosine'])))
assert cos_error<1e-12
quadratic=float(np.mean(np.maximum(-pairdot[protect],0)**2))
assert abs(quadratic-receipt['protection_local_one_sided_quadratic_coefficient'])<1e-12
direction_error=abs(float(ce_dot[correct].mean())+float(G@G))
assert direction_error<1e-6
comp=base.copy();comp[np.arange(len(y)),y]=-np.inf
competitor=comp.argmax(1)
nearest_dot=margin_dot[np.arange(len(y)),competitor]
nearest_base=base[np.arange(len(y)),y]-base[np.arange(len(y)),competitor]
detail=[]
for i in range(len(y)):
    for k in range(4):
        if k==y[i]:continue
        detail.append(dict(record_id=str(ids[i]),true_class=int(y[i]),action=str(actions[i]),rival_class=k,baseline_margin=float(base[i,y[i]]-base[i,k]),margin_direction=float(margin_dot[i,k]),baseline_strongest_competitor=k==competitor[i],note='Derivative only; no parameter step or flip computed'))
with (P/'independent_margin_direction_check.csv').open('x',encoding='utf-8-sig',newline='') as h:
    w=csv.DictWriter(h,fieldnames=list(detail[0]));w.writeheader();w.writerows(detail)
class_stats=[]
for k,name in enumerate(['no_amd','dry_amd','pcv','wet_amd']):
    mask=protect&(y==k)
    class_stats.append(dict(true_class=name,protected_count=int(mask.sum()),any_margin_decreases=int((mask&(pairdot.min(1)<0)).sum()),strongest_competitor_margin_decreases=int((mask&(nearest_dot<0)).sum())))
result=dict(state='PASS_INDEPENDENT_NUMPY_ARITHMETIC',scope='Saved fit488 arrays and derivatives only; no model forward, no update',source_SHA256=reads,protected_strongest_competitor_margin_decreases=int((protect&(nearest_dot<0)).sum()),protected_class_breakdown=class_stats,correction_CE_increase_records=[dict(record_id=str(ids[i]),true_class=int(y[i]),action=str(actions[i]),CE_direction=float(ce_dot[i])) for i in np.where(correct&(ce_dot>0))[0]],correction_mean_direction=float(ce_dot[correct].mean()),negative_squared_gradient_norm=float(-G@G),direction_identity_error=direction_error,class_gradient_composition_max_error=class_error,action_gradient_composition_max_error=action_error,cosine_recompute_max_error=cos_error,protection_quadratic_recomputed=quadratic,DEV79=False,Test=False,parameter_updates=0,elapsed_seconds=time.monotonic()-start)
with (P/'independent_arithmetic_receipt.json').open('x',encoding='utf-8') as h:json.dump(result,h,ensure_ascii=False,indent=2,allow_nan=False)
print(json.dumps(result,ensure_ascii=False,indent=2))
