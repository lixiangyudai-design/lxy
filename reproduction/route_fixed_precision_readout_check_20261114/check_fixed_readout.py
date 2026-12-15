"""One cached functional candidate. No optimizer, backward or checkpoint write."""
from pathlib import Path
import json,csv,hashlib,time,traceback
import numpy as np
import torch
from scipy.special import expit
from torch.func import functional_call
from route_residual import RouteConditionedResidual
P=Path(__file__).resolve().parent;R=P.parent
B=R/'route_direction_safe_interval_audit_20261114';D=R/'route_correction_protection_direction_feasibility_20261114'
START=time.monotonic();READS={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def js(p):return json.loads(mark(p).read_text(encoding='utf-8'))
def state(m):return {n:hashlib.sha256(v.detach().numpy().tobytes()).hexdigest() for n,v in m.state_dict().items()}
def save(n,v):
    with (P/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
    with (P/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    torch.set_num_threads(4);p=js(P/'protocol.json')
    interface=R/'route_conditioned_residual_interface_20261114/route_residual.py'
    assert sha(mark(P/'route_residual.py'))==sha(mark(interface))
    boundary=js(B/'execution_receipt.json');bi=js(B/'independent_review_receipt.json')
    assert boundary['state']=='COMPLETE_FIXED_RAY_BOUNDARY_AUDIT' and bi['state']=='PASS_INDEPENDENT_RATIO_HALF_LINE_CHECK'
    for path,h in boundary['source_SHA256'].items():assert sha(Path(path))==h;mark(Path(path))
    previous=js(D/'independent_review_receipt.json')
    for path,h in previous['source_SHA256'].items():assert sha(Path(path))==h;mark(Path(path))
    split=js(R/'trust4conflict_prior_anchor_repair_20261114/split_locked.json');fit=np.asarray(split['fit_indices'])
    cache=Path(next(k for k in boundary['source_SHA256'] if k.endswith('train_endpoint_diagnostics.npz')))
    with np.load(mark(cache),allow_pickle=False) as z:
        assert z['steps'][0]==0
        ids=z['ids'][fit].copy();labels=z['labels'][fit].copy()
        f=torch.from_numpy(z['CFP'][0,fit].copy());o=torch.from_numpy(z['corrected'][0,fit].copy());g=torch.from_numpy(z['route'][0,fit].copy());base=torch.from_numpy(z['prediction'][0,fit].copy())
    with np.load(mark(D/'initialization_jacobians_NOT_WEIGHTS.npz'),allow_pickle=False) as z:
        assert np.array_equal(ids,z['record_ids']) and np.array_equal(labels,z['labels'])
        name='NONE__EVERY_CORRECTION_RECORD_NONINCREASING_CE';idx=z['case_names'].tolist().index(name)
        d=z['case_direction_vectors'][idx].copy();H=z['hidden_features'].copy()
    assert ids.tolist()==split['fit_ids'] and len(ids)==488
    expected_ids=set(boundary['directions'][0]['safe_correction_records']);assert len(expected_ids)==2
    # Mechanical midpoint from prior intervals, before looking at candidate outputs.
    with mark(B/'per_record_exact_class_intervals.csv').open(encoding='utf-8-sig') as q:rows=list(csv.DictReader(q))
    selected=[r for r in rows if r['direction']=='PRIMARY_INDIVIDUAL_SAFE_CE_DIRECTION' and r['record_id'] in expected_ids]
    lower=max(float(r['t_lower']) for r in selected);upper=boundary['directions'][0]['first_protected_exit_boundary']
    fixed_t=float(p['fixed_t']);assert fixed_t==(lower+upper)/2 and lower<fixed_t<upper
    m=RouteConditionedResidual().float().eval();before=state(m)
    original_receipt=js(R/'route_conditioned_residual_interface_20261114/interface_receipt.json')
    assert before==original_receipt['state_before'] and sum(v.numel() for v in m.parameters())==97
    temporary=dict(m.named_parameters())
    temporary['output.weight']=torch.from_numpy((fixed_t*d[:8]).astype(np.float32).reshape(1,8))
    temporary['output.bias']=torch.from_numpy((fixed_t*d[8:]).astype(np.float32))
    with torch.inference_mode():
        neutral=m(f,o,g)
        assert torch.equal(neutral['prediction'],base) and torch.equal(neutral['route'],g.float())
        candidate=functional_call(m,temporary,(f,o,g),strict=True)
        with torch.autocast('cpu',dtype=torch.bfloat16):context=functional_call(m,temporary,(f,o,g),strict=True)
    # Persist the sole candidate before checking results, including any failure evidence.
    with (P/'fixed_candidate_readout_NOT_CHECKPOINT.npz').open('xb') as q:
        np.savez_compressed(q,record_ids=ids,labels=labels,CFP=f.numpy(),corrected_OCT=o.numpy(),original_route=g.numpy(),baseline_logits=base.numpy(),candidate_logits=candidate['prediction'].numpy(),candidate_route=candidate['route'].numpy(),candidate_delta=candidate['delta'].numpy(),outer_CPU_BF16_context_logits=context['prediction'].numpy(),fixed_t=np.asarray(fixed_t))
    for key in ['prediction','route','delta']:
        assert torch.isfinite(candidate[key]).all()
        assert torch.equal(candidate[key],context[key]), 'FP32 enclave changed in outer CPU BF16 context'
        assert candidate[key].dtype==torch.float32
    assert (candidate['route']>=0).all()
    route_sum_error=float((candidate['route'].sum(1)-g.sum(1)).abs().max());assert route_sum_error<=2e-7
    # Prior mathematical ray, not new inference or tuned scores.
    delta64=(fixed_t*(H@d))[:,None]
    gd=g.numpy().astype(np.float64); ratio=np.log(gd[:,0])-np.log(gd[:,1])+delta64[:,0]
    wf=expit(ratio);rr=np.column_stack((wf,1-wf))*gd.sum(1,keepdims=True)
    ideal=f.numpy().astype(np.float64)*rr[:,0,None]+o.numpy().astype(np.float64)*rr[:,1,None]
    delta_error=float(np.max(np.abs(candidate['delta'].numpy().astype(np.float64)-delta64)))
    logit_error=float(np.max(np.abs(candidate['prediction'].numpy().astype(np.float64)-ideal)))
    assert logit_error<=1e-5
    pred=candidate['prediction'].argmax(1).numpy();old=base.argmax(1).numpy()
    assert np.array_equal(pred,ideal.argmax(1)), 'Continuous ray and actual FP32 classes differ'
    protected=old==labels;corrected=(~protected)&(pred==labels);new_error=protected&(pred!=labels)
    assert int(protected.sum())==449 and not new_error.any()
    assert set(ids[corrected].tolist())==expected_ids, 'Unexpected correction set'
    logits=candidate['prediction'].numpy();scores=logits.copy();scores[np.arange(len(labels)),labels]=-np.inf
    margin=logits[np.arange(len(labels)),labels]-scores.max(1)
    per=[]
    for i in range(len(ids)):
        row=dict(record_id=str(ids[i]),true_class=int(labels[i]),baseline_prediction=int(old[i]),candidate_prediction=int(pred[i]),baseline_correct=bool(protected[i]),candidate_correct=bool(pred[i]==labels[i]),corrected=bool(corrected[i]),new_error=bool(new_error[i]),delta=float(candidate['delta'][i,0]),original_CFP_route=float(g[i,0]),candidate_CFP_route=float(candidate['route'][i,0]),true_vs_strongest_margin=float(margin[i]),note='Single fit-derived functional candidate, not trained or independently evaluated')
        row.update({f'baseline_logit_{k}':float(base[i,k]) for k in range(4)})
        row.update({f'candidate_logit_{k}':float(logits[i,k]) for k in range(4)})
        per.append(row)
    table('per_record_fixed_candidate_check.csv',per)
    assert state(m)==before and all(v.grad is None for v in m.parameters())
    assert all(sha(Path(k))==h for k,h in READS.items()) and not torch.cuda.is_initialized()
    summary=dict(state='PASS_FIXED_CPU_FP32_FUNCTIONAL_READOUT',fixed_t=fixed_t,t_is_learning_rate=False,protected_original_correct=449,protected_retained_correct=int((protected&(pred==labels)).sum()),corrections=int(corrected.sum()),new_errors=int(new_error.sum()),wrong_class_changes_without_correction=int(((old!=pred)&(~protected)&(pred!=labels)).sum()),corrected_record_ids=ids[corrected].tolist(),baseline_correct=int(protected.sum()),candidate_correct=int((pred==labels).sum()),precision='CPU FP32 head and fusion on original cached scores',continuous_ray_max_logit_difference=logit_error,continuous_ray_max_delta_difference=delta_error,continuous_ray_argmax_agreement=488,route_sum_max_difference=route_sum_error,outer_CPU_BF16_context_exactly_equal=True,min_protected_true_vs_strongest_margin=float(margin[protected].min()),state_before=before,state_after=state(m),neutral_head_unchanged=True,temporary_functional_parameters_used=9,temporary_parameters_written_back=False,checkpoint_saved=False,training_parameter_updates=0,optimizer_instances=0,backward_calls=0,original_EI_model_forward_calls=0,isolated_head_forward_calls=3,CUDA_BF16_end_to_end='NOT_RUN',internal122=False,DEV79=False,Test=False,source_SHA256=READS,torch_version=torch.__version__,elapsed_seconds=time.monotonic()-START)
    save('execution_receipt.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['source_SHA256','state_before','state_after']},ensure_ascii=False,indent=2))

if __name__=='__main__':
    try:main()
    except Exception as e:
        save('failed.json',dict(error=repr(e),traceback=traceback.format_exc(),training_parameter_updates=0,auto_retry=False));raise
