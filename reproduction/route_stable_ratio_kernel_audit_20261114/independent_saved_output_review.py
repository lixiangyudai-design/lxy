"""NumPy review of persisted kernel outputs and analytic saturated derivative."""
from pathlib import Path
import csv,json,hashlib,time
import numpy as np
from scipy.special import expit
P=Path(__file__).resolve().parent;R=P.parent;READS={};T=time.monotonic()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def js(p):return json.loads(mark(p).read_text(encoding='utf-8'))
r=js(P/'execution_receipt.json');assert r['state']=='PASS_ISOLATED_STABLE_RATIO_KERNEL_AUDIT'
with np.load(mark(P/'kernel_probe_outputs_NOT_WEIGHTS.npz'),allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
split=js(R/'trust4conflict_prior_anchor_repair_20261114/split_locked.json');fit=np.asarray(split['fit_indices'])
cache=R/'cdra_train_class_margin_residual_audit_20261113/attempt_02_tap_outputs/train_endpoint_diagnostics.npz'
with np.load(mark(cache),allow_pickle=False) as z:
    assert np.array_equal(a['record_ids'],z['ids'][fit]) and np.array_equal(a['labels'],z['labels'][fit])
    g=z['route'][0,fit].astype(np.float64);baseline=z['prediction'][0,fit].copy()
assert np.array_equal(a['neutral_logits'],baseline)
with np.load(mark(R/'route_decision_protected_control_protocol_20261114/run/failure_readonly_review/failed_first_candidate_route_DIAGNOSTIC_ONLY.npz'),allow_pickle=False) as z:
    assert np.array_equal(a['record_ids'],z['record_ids']);delta=z['delta'][:,0].astype(np.float64)
prob=expit(np.log(g[:,0])-np.log(g[:,1])+delta)
route=np.column_stack((prob,1-prob))*g.sum(1,keepdims=True)
error=float(np.max(np.abs(route-a['repaired_failed_route'])))
expected_grad=(2*route.prod(1)/g.sum(1)/len(g))[:,None]
grad_error=float(np.max(np.abs(expected_grad-a['repaired_failed_delta_gradient'])))
assert (a['repaired_failed_route']>=0).all() and np.isfinite(a['repaired_failed_route']).all()
assert error<=1e-7 and grad_error<=1e-7
pred0=baseline.argmax(1);pred1=a['fixed_positive_logits'].argmax(1);y=a['labels'];keep=pred0==y
assert int(((~keep)&(pred1==y)).sum())==2 and int((keep&(pred1!=y)).sum())==0
with mark(P/'synthetic_kernel_checks.csv').open(encoding='utf-8-sig') as q:rows=list(csv.DictReader(q))
assert len(rows)==18 and all(x['nonnegative']=='True' and x['all_finite']=='True' for x in rows)
assert all(x['zero_identity_exact']=='True' for x in rows if x['delta']=='0')
for path,h in r['source_SHA256'].items():assert sha(Path(path))==h
out=dict(state='PASS_INDEPENDENT_SAVED_OUTPUT_CHECK',source_SHA256=READS,neutral_logits_exact=True,synthetic_fixed_cases=18,failed_route_max_difference_vs_independent_ratio=error,failed_delta_gradient_max_difference_vs_independent_analytic=grad_error,previous_fixed_positive_corrections=2,previous_fixed_positive_new_errors=0,model_forward_calls=0,gradient_calls=0,training_updates=0,original_inputs_unchanged=True,elapsed_seconds=time.monotonic()-T)
with (P/'independent_review_receipt.json').open('x',encoding='utf-8') as q:json.dump(out,q,ensure_ascii=False,indent=2,allow_nan=False)
print(json.dumps({k:v for k,v in out.items() if k!='source_SHA256'},ensure_ascii=False,indent=2))
