"""Kernel values and autograd checks only; no optimizer or parameter update."""
from pathlib import Path
import csv,json,hashlib,time,traceback
import numpy as np
import torch
from torch.nn import functional as F
from torch.func import functional_call
from route_residual_stable import RouteConditionedResidual as StableHead,apply_route_residual as stable
from route_residual_legacy import RouteConditionedResidual as LegacyHead,apply_route_residual as legacy
P=Path(__file__).resolve().parent;R=P.parent;READS={};START=time.monotonic()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def js(p):return json.loads(mark(p).read_text(encoding='utf-8'))
def state(m):return {n:hashlib.sha256(v.detach().numpy().tobytes()).hexdigest() for n,v in m.state_dict().items()}
def save(n,v):
    with (P/n).open('x',encoding='utf-8') as q:json.dump(v,q,ensure_ascii=False,indent=2,allow_nan=False)
def csvsave(n,rows):
    with (P/n).open('x',encoding='utf-8-sig',newline='') as q:w=csv.DictWriter(q,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    torch.set_num_threads(4);torch.manual_seed(0);p=js(P/'protocol.json');tol=p['tolerances']
    for path,h in p['source_SHA256'].items():assert sha(Path(path))==h;mark(Path(path))
    oldtext=(P/'route_residual_legacy.py').read_text(encoding='utf-8');newtext=(P/'route_residual_stable.py').read_text(encoding='utf-8')
    assert oldtext[oldtext.index('class RouteConditionedResidual'):]==newtext[newtext.index('class RouteConditionedResidual'):]
    mark(P/'route_residual_stable.py');mark(P/'route_residual_legacy.py')
    raw=torch.tensor([[.001,.999],[.01,.99],[.1,.9],[.5,.5],[.9,.1],[.99,.01],[.999,.001],[.3,.8],[.1,.3],[2**-30,1.],[1.,2**-30],[1e-12,1e-6]],dtype=torch.float32)
    synthetic=[]
    for dtype in [torch.float32,torch.bfloat16]:
        g=raw.to(dtype);gd=g.double()
        for value in p['synthetic']['fixed_deltas']:
            d=torch.full((len(g),1),float(value));route=stable(g,d)
            assert route.dtype==torch.float32 and torch.isfinite(route).all() and (route>=0).all()
            rowerror=float((route.sum(1).double()-gd.sum(1)).abs().max());assert rowerror<=tol['row_sum_max_absolute_difference']
            identity=torch.equal(route,g.float()) if value==0 else None
            if value==0:assert identity
            oldvalid=True;diff=None
            try:before=legacy(g,d)
            except ValueError:oldvalid=False
            if oldvalid:
                diff=float((route-before).abs().max())
                if abs(value)<=2:assert diff<=tol['normal_region_route_max_absolute_difference']
            synthetic.append(dict(original_dtype=str(dtype),delta=value,rows=len(g),all_finite=True,nonnegative=True,row_sum_error=rowerror,zero_identity_exact=identity,legacy_valid=oldvalid,legacy_route_max_difference=diff))
        d=torch.zeros(len(g),1,requires_grad=True);route=stable(g,d)
        grad=torch.autograd.grad((route[:,0]-route[:,1]).sum(),d)[0]
        expected=(2*gd.prod(1)/gd.sum(1)).float()[:,None]
        error=float((grad-expected).abs().max());assert error<=tol['analytic_delta_gradient_max_absolute_difference'] and (grad>0).all()
    guards=[]
    for name,g,d in [('zero_original',torch.tensor([[0.,1.]]),torch.zeros(1,1)),('negative_original',torch.tensor([[-.1,1.1]]),torch.zeros(1,1)),('nan_original',torch.tensor([[float('nan'),1.]]),torch.zeros(1,1)),('inf_delta',torch.tensor([[.2,.8]]),torch.tensor([[float('inf')]])),('nan_delta',torch.tensor([[.2,.8]]),torch.tensor([[float('nan')]]))]:
        try:stable(g,d)
        except ValueError:guards.append(name)
        else:raise AssertionError('Missing input guard '+name)
    split=js(R/'trust4conflict_prior_anchor_repair_20261114/split_locked.json');fit=np.asarray(split['fit_indices'])
    cache=R/'cdra_train_class_margin_residual_audit_20261113/attempt_02_tap_outputs/train_endpoint_diagnostics.npz'
    with np.load(mark(cache),allow_pickle=False) as z:
        assert z['steps'][0]==0
        ids=z['ids'][fit].copy();labels=z['labels'][fit].copy();sf=torch.from_numpy(z['CFP'][0,fit].copy()).requires_grad_(True);so=torch.from_numpy(z['corrected'][0,fit].copy()).requires_grad_(True);g=torch.from_numpy(z['route'][0,fit].copy()).requires_grad_(True);baseline=torch.from_numpy(z['prediction'][0,fit].copy())
    assert ids.tolist()==split['fit_ids']
    ap=R/'route_conditioned_correction_feasibility_20261114/verified_outputs/fit488_action_and_sensitivity.csv'
    with mark(ap).open(encoding='utf-8-sig') as q:actionrows=list(csv.DictReader(q))
    assert [a['record_id'] for a in actionrows]==ids.tolist()
    correct=torch.from_numpy(np.asarray([a['action_label'] in ['INCREASE_CFP','INCREASE_OCT'] for a in actionrows]));assert int(correct.sum())==28
    m=StableHead().float().eval();old=LegacyHead().float().eval();initial=state(m)
    assert initial==state(old) and sum(v.numel() for v in m.parameters())==97
    out=m(sf,so,g);assert torch.equal(out['prediction'],baseline) and torch.equal(out['route'],g.detach())
    y=torch.from_numpy(labels);loss=F.cross_entropy(out['prediction'][correct],y[correct])
    parameters=list(m.parameters());grads=torch.autograd.grad(loss,parameters+[out['delta'],sf,so,g],allow_unused=True)
    assert all(v is None for v in grads[-3:])
    pg=grads[:4];dg=grads[4]
    assert all(v is not None and torch.isfinite(v).all() for v in pg)
    assert torch.count_nonzero(pg[0])==0 and torch.count_nonzero(pg[1])==0 and sum(float(v.square().sum()) for v in pg[2:])>0
    flat=torch.cat([v.detach().double().reshape(-1) for v in pg]).numpy()
    gp=R/'route_correction_protection_zero_update_20261114/zero_update_gradients_NOT_WEIGHTS.npz'
    with np.load(mark(gp),allow_pickle=False) as z:prior_gradient=z['correction_gradient'].copy()
    grad_error=float(np.max(np.abs(flat-prior_gradient)));assert grad_error<=tol['initial_parameter_gradient_max_difference_vs_saved']
    prob=torch.softmax(baseline,1);err=prob.clone();err[torch.arange(len(y)),y]-=1
    gd=g.detach().double();scale=(gd.prod(1)/gd.sum(1)).float()
    analytic=scale*(err*(sf.detach()-so.detach())).sum(1)/28;analytic[~correct]=0
    analytic_error=float((dg[:,0]-analytic).abs().max());assert analytic_error<=tol['analytic_delta_gradient_max_absolute_difference']
    # Saved failed delta is replayed without recomputing an update direction.
    failed=R/'route_decision_protected_control_protocol_20261114/run/failure_readonly_review/failed_first_candidate_route_DIAGNOSTIC_ONLY.npz'
    with np.load(mark(failed),allow_pickle=False) as z:
        assert np.array_equal(ids,z['record_ids']);bad_delta=torch.from_numpy(z['delta'].copy()).requires_grad_(True);legacy_bad=z['legacy_route'].copy();reference=z['stable_FP64_route'].copy()
    fixed_bad=stable(g.detach(),bad_delta)
    assert torch.isfinite(fixed_bad).all() and (fixed_bad>=0).all() and int((legacy_bad<0).any(1).sum())==3
    failure_value_error=float(np.max(np.abs(fixed_bad.detach().numpy()-reference.astype(np.float32))));assert failure_value_error==0
    bad_grad=torch.autograd.grad((fixed_bad[:,0]-fixed_bad[:,1]).mean(),bad_delta)[0]
    bad_expected=torch.from_numpy((2*reference.prod(1)/g.detach().double().numpy().sum(1)/488).astype(np.float32))[:,None]
    failure_grad_error=float((bad_grad-bad_expected).abs().max());assert torch.isfinite(bad_grad).all() and failure_grad_error<=tol['analytic_delta_gradient_max_absolute_difference']
    # Same fixed positive functional candidate; no new t or parameter assignment.
    prev=R/'route_fixed_precision_readout_check_20261114/fixed_candidate_readout_NOT_CHECKPOINT.npz'
    with np.load(mark(prev),allow_pickle=False) as z:
        assert np.array_equal(ids,z['record_ids']) and np.array_equal(labels,z['labels']);oldpositive=z['candidate_logits'].copy();fixed_t=float(z['fixed_t'])
    vp=R/'route_correction_protection_direction_feasibility_20261114/initialization_jacobians_NOT_WEIGHTS.npz'
    with np.load(mark(vp),allow_pickle=False) as z:d=z['case_direction_vectors'][z['case_names'].tolist().index('NONE__EVERY_CORRECTION_RECORD_NONINCREASING_CE')].copy()
    params=dict(m.named_parameters());params['output.weight']=torch.from_numpy((fixed_t*d[:8]).astype(np.float32)[None,:]);params['output.bias']=torch.from_numpy((fixed_t*d[8:]).astype(np.float32))
    with torch.inference_mode():positive=functional_call(m,params,(sf.detach(),so.detach(),g.detach()),strict=True)
    positive_error=float(np.max(np.abs(positive['prediction'].numpy()-oldpositive)));assert positive_error<=tol['readout_max_logit_difference']
    assert np.array_equal(positive['prediction'].argmax(1).numpy(),oldpositive.argmax(1))
    orig=baseline.argmax(1).numpy();pred=positive['prediction'].argmax(1).numpy();keep=orig==labels
    corrections=int(((~keep)&(pred==labels)).sum());new_errors=int((keep&(pred!=labels)).sum());assert (corrections,new_errors)==(2,0)
    checkpoint=R/'route_decision_protected_control_protocol_20261114/run/A_MEAN_CE/failed_last_accepted_DIAGNOSTIC_ONLY.pt'
    ck=torch.load(mark(checkpoint),map_location='cpu',weights_only=True);assert ck['accepted_updates']==6
    with torch.inference_mode():
        six_new=functional_call(m,ck['state_dict'],(sf.detach(),so.detach(),g.detach()),strict=True)
        six_old=functional_call(old,ck['state_dict'],(sf.detach(),so.detach(),g.detach()),strict=True)
    six_error=float((six_new['prediction']-six_old['prediction']).abs().max());assert six_error<=tol['readout_max_logit_difference']
    assert torch.equal(six_new['prediction'].argmax(1),six_old['prediction'].argmax(1))
    assert state(m)==initial and state(old)==initial and all(v.grad is None for v in parameters)
    assert all(sha(Path(k))==h for k,h in READS.items()) and not torch.cuda.is_initialized()
    csvsave('synthetic_kernel_checks.csv',synthetic)
    with (P/'kernel_probe_outputs_NOT_WEIGHTS.npz').open('xb') as q:np.savez_compressed(q,record_ids=ids,labels=labels,neutral_logits=out['prediction'].detach().numpy(),fixed_positive_logits=positive['prediction'].numpy(),repaired_failed_route=fixed_bad.detach().numpy(),repaired_failed_delta_gradient=bad_grad.detach().numpy(),initial_parameter_gradient=flat)
    result=dict(state='PASS_ISOLATED_STABLE_RATIO_KERNEL_AUDIT',source_SHA256=READS,class_architecture_byte_identical=True,total_parameters=97,real_fit_records=488,neutral_logits_exact=True,neutral_route_exact=True,input_gradients_None=True,hidden_initial_gradient_zero_expected=True,output_initial_gradient_nonzero=True,initial_parameter_gradient_max_difference_vs_saved=grad_error,initial_delta_gradient_max_analytic_error=analytic_error,saved_failed_candidate_negative_records_before=3,saved_failed_candidate_negative_records_after=0,saved_failed_candidate_route_exact_FP64_reference_cast=True,saved_failed_candidate_gradient_max_analytic_error=failure_grad_error,positive_fixed_candidate_max_logit_difference=positive_error,positive_fixed_candidate_corrections=2,positive_fixed_candidate_new_errors=0,six_step_readonly_max_logit_difference=six_error,six_step_readonly_argmax_unchanged=488,guards_passed=guards,state_before=initial,state_after=state(m),training_updates=0,optimizer_instances=0,checkpoint_written=False,original_EI_forward=0,training_resumed=False,replacement_installed_in_training=False,internal122=False,DEV79=False,Test=False,CUDA_BF16='NOT_RUN',torch_version=torch.__version__,elapsed_seconds=time.monotonic()-START)
    save('execution_receipt.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['source_SHA256','state_before','state_after']},ensure_ascii=False,indent=2))

if __name__=='__main__':
    try:main()
    except Exception as e:
        save('failed.json',dict(error=repr(e),traceback=traceback.format_exc(),training_updates=0,automatic_retry=False));raise
