"""Create a numerical-only kernel revision in a new directory, never patch history."""
from pathlib import Path
import json,hashlib,difflib,datetime
P=Path(__file__).resolve().parent;R=P.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=R/'route_decision_protected_control_protocol_20261114/route_residual.py'
assert sha(old)=='ca5a233588613cefa07f70a97c79b1efa40037809ced2217f21170736f874041'
text=old.read_text(encoding='utf-8');start=text.index('    gf,go=g.unbind(1);em1=');end=text.index('    return route',start)+len('    return route')
replacement='''    # Same positive-ratio mapping; avoid subtracting nearly equal FP32 weights.
    gd=g.to(torch.float64)
    shift_logits=torch.cat((delta.to(torch.float64),torch.zeros_like(delta,dtype=torch.float64)),1)
    route64=torch.softmax(torch.log(gd)+shift_logits,dim=1)*gd.sum(1,keepdim=True)
    route=route64.to(torch.float32)
    if not torch.isfinite(route).all() or (route<0).any():raise ValueError('Invalid corrected route')
    return route'''
new=text[:start]+replacement+text[end:]
assert new[new.index('class RouteConditionedResidual'):]==text[text.index('class RouteConditionedResidual'):]
with (P/'route_residual_legacy.py').open('xb') as q:q.write(old.read_bytes())
with (P/'route_residual_stable.py').open('x',encoding='utf-8') as q:q.write(new)
with (P/'numerical_kernel_only.diff').open('x',encoding='utf-8') as q:q.writelines(difflib.unified_diff(text.splitlines(True),new.splitlines(True),fromfile=str(old),tofile=str(P/'route_residual_stable.py')))
paths=[old,R/'route_decision_protected_control_protocol_20261114/training_protocol.json',R/'route_decision_protected_control_protocol_20261114/run/failure_readonly_review/diagnostic_receipt.json',R/'route_decision_protected_control_protocol_20261114/run/failure_readonly_review/failed_first_candidate_route_DIAGNOSTIC_ONLY.npz',R/'route_decision_protected_control_protocol_20261114/run/A_MEAN_CE/failed_last_accepted_DIAGNOSTIC_ONLY.pt',R/'route_fixed_precision_readout_check_20261114/execution_receipt.json',R/'route_fixed_precision_readout_check_20261114/fixed_candidate_readout_NOT_CHECKPOINT.npz',R/'route_correction_protection_zero_update_20261114/zero_update_gradients_NOT_WEIGHTS.npz',R/'route_conditioned_correction_feasibility_20261114/verified_outputs/fit488_action_and_sensitivity.csv',R/'trust4conflict_prior_anchor_repair_20261114/split_locked.json',R/'cdra_train_class_margin_residual_audit_20261113/attempt_02_tap_outputs/train_endpoint_diagnostics.npz']
for receiptpath in [paths[2],paths[5]]:
    receipt=json.loads(receiptpath.read_text(encoding='utf-8'))
    for k,h in receipt['source_SHA256'].items():assert sha(Path(k))==h
protocol=dict(fixed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),scope='Isolated numerical kernel and derivative audit, no training or resumption',mapping='FP64 softmax(log(original_positive_route)+[delta,0]) times original FP64 row sum, then cast FP32; no clipping, no hard delta0 branch, no detach on delta',unchanged='Input/output signatures, validations,97parameter architecture, seed0, zero output initialization, frozen original scores and route; only inner route arithmetic revised',source_SHA256={str(p):sha(p) for p in paths},synthetic=dict(original_route_dtypes=['FP32','BF16'],fixed_deltas=[0,-2,2,-20,20,-80,80,-1000,1000],include_nonunit_row_sums=True,nonnegative_not_strict_positive_under_extreme_underflow=True),real=dict(fit_records=488,no_internal122=True,neutral_logits_exact=True,gradient_objective='Existing fixed28 meanCE, same masks as original diagnostic',failed_candidate='Use saved delta only, no recomputation or candidate step search',positive_candidate='Same previously fixed t=.5300853896435778 functional head only; never write parameters',six_step_checkpoint='Readonly functional comparison of saved state, no continuation'),tolerances=dict(normal_region_route_max_absolute_difference=3e-7,readout_max_logit_difference=1e-5,analytic_delta_gradient_max_absolute_difference=1e-7,initial_parameter_gradient_max_difference_vs_saved=1e-6,row_sum_max_absolute_difference=2e-7),stop='If any required check fails, preserve evidence and stop. No thresholds relaxed, no historical code changed, no training rerun, no DEV79 or Test')
with (P/'protocol.json').open('x',encoding='utf-8') as q:json.dump(protocol,q,ensure_ascii=False,indent=2,allow_nan=False)
print('CREATED_INDEPENDENT_NUMERICAL_KERNEL_REVISION_NO_HISTORY_PATCHED')
