"""Synthetic plus TRAIN-cache identity and fit-only gradient checks; no optimizer."""
from pathlib import Path
import json,hashlib,csv,time,traceback
import numpy as np
import torch
from torch.nn import functional as F
from route_residual import RouteConditionedResidual,apply_route_residual
P=Path(__file__).resolve().parent;R=P.parent;READS={};START=time.monotonic()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):READS[str(p)]=sha(p);return json.loads(p.read_text(encoding='utf-8-sig'))
def mark(p):READS[str(p)]=sha(p);return p
def state(m):return {n:hashlib.sha256(v.detach().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest() for n,v in m.state_dict().items()}
def save(n,v):
    with (P/n).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False)
def main():
    torch.set_num_threads(4);torch.manual_seed(0);read(P/'protocol.json');m=RouteConditionedResidual().float().eval()
    assert sum(p.numel() for p in m.parameters())==97;initial=state(m);synthetic=[]
    for dtype in [torch.float32,torch.bfloat16]:
        f=torch.randn(8,4);o=torch.randn(8,4);g=torch.softmax(torch.randn(8,2),1).to(dtype)
        with torch.no_grad():r=m(f,o,g)
        baseline=(torch.stack([f,o],1)*g[:,:,None]).sum(1)
        assert torch.equal(r['prediction'],baseline) and torch.equal(r['route'],g.float()) and torch.count_nonzero(r['delta'])==0
        for delta in [-2.,2.]:
            out=apply_route_residual(g,torch.full((8,1),delta));gd=g.double();ratio=torch.softmax(torch.log(gd)+torch.tensor([delta,0.],dtype=torch.float64),1)*gd.sum(1,keepdim=True)
            error=float((out.double()-ratio).abs().max());assert error<=2e-7
            assert torch.all(out[:,0]>g[:,0]) if delta>0 else torch.all(out[:,0]<g[:,0])
            synthetic.append(dict(route_dtype=str(dtype),residual=delta,algebra_max_abs_difference=error,neutral_logits_exact=True,neutral_route_exact=True))
    guards=[]
    for name,g,delta in [('zero_original_weight',torch.tensor([[0.,1.]]),torch.zeros(1,1)),('nan_residual',torch.tensor([[.2,.8]]),torch.full((1,1),float('nan'))),('infinite_residual',torch.tensor([[.2,.8]]),torch.full((1,1),float('inf')))]:
        try:apply_route_residual(g,delta)
        except ValueError:guards.append(name)
        else:raise AssertionError('Missing guard '+name)
    identity=read(R/'trust4conflict_ei_train_cache_identity_20261114/cache_identity_receipt.json');assert identity['state']=='PASS_TRAIN_CACHED_INTERFACE_IDENTITY_ONLY'
    path=Path(next(k for k in identity['source_SHA256'] if k.endswith('train_endpoint_diagnostics.npz')));assert sha(path)==identity['source_SHA256'][str(path)]
    with np.load(mark(path),allow_pickle=False) as z:
        assert z['steps'][0]==0
        ids=z['ids'].copy();labels=z['labels'].copy();sf=torch.from_numpy(z['CFP'][0].copy());so=torch.from_numpy(z['corrected'][0].copy());g=torch.from_numpy(z['route'][0].copy());expected=torch.from_numpy(z['prediction'][0].copy())
    baselinepath=Path(next(k for k in identity['source_SHA256'] if k.endswith('train_baseline_reference.npz')));assert sha(baselinepath)==identity['source_SHA256'][str(baselinepath)]
    with np.load(mark(baselinepath),allow_pickle=False) as z:
        assert np.array_equal(z['ids'],ids) and np.array_equal(z['labels'],labels) and np.array_equal(z['baseline_logits'],expected.numpy())
    assert len(ids)==len(set(ids))==610 and torch.equal((torch.stack([sf,so],1)*g[:,:,None]).sum(1),expected)
    split=read(R/'trust4conflict_prior_anchor_repair_20261114/split_locked.json');fit=np.array(split['fit_indices']);assert len(fit)==488 and ids[fit].tolist()==split['fit_ids']
    rows=[]
    with torch.inference_mode():
        for start in range(0,610,8):
            sl=slice(start,min(start+8,610));out=m(sf[sl],so[sl],g[sl]);assert torch.equal(out['route'],g[sl]) and torch.equal(out['prediction'],expected[sl])
            assert torch.equal(torch.softmax(out['prediction'],1),torch.softmax(expected[sl],1))
            m.train();train=m(sf[sl],so[sl],g[sl]);m.eval();assert torch.equal(train['prediction'],out['prediction'])
            for j,i in enumerate(range(sl.start,sl.stop)):rows.append(dict(record_id=str(ids[i]),label=int(labels[i]),delta=float(out['delta'][j,0]),max_logit_difference=float((out['prediction'][j]-expected[i]).abs().max()),max_route_difference=float((out['route'][j]-g[i]).abs().max()),prediction_equal=bool(out['prediction'][j].argmax()==expected[i].argmax())))
    # Diagnostic only: the actual fit488 fused CE gradient reaches the zero head.
    f=sf[fit].clone().requires_grad_(True);o=so[fit].clone().requires_grad_(True);rr=g[fit].clone().requires_grad_(True);y=torch.from_numpy(labels[fit].copy())
    out=m(f,o,rr);loss=F.cross_entropy(out['prediction'],y);names=list(m.named_parameters())
    grads=torch.autograd.grad(loss,[p for n,p in names]+[out['delta'],f,o,rr],retain_graph=True,allow_unused=True)
    assert all(x is None for x in grads[-3:])
    paramgrads=grads[:len(names)];delta_grad=grads[len(names)]
    assert all(x is not None and torch.isfinite(x).all() for x in paramgrads) and torch.isfinite(delta_grad).all()
    assert all(torch.count_nonzero(x)==0 for (n,p),x in zip(names,paramgrads) if n.startswith('hidden.'))
    assert sum(float(x.square().sum()) for (n,p),x in zip(names,paramgrads) if n.startswith('output.'))>0
    error=torch.softmax(out['prediction'].detach(),1);error[torch.arange(len(y)),y]-=1
    analytic=(g[fit,0]*g[fit,1]/g[fit].sum(1))*(error*(f.detach()-o.detach())).sum(1)/len(fit)
    derivative_error=float((analytic[:,None]-delta_grad).abs().max());assert derivative_error<1e-7
    gradsave=[dict(parameter=n,norm=float(gg.double().norm()),expected_initial_zero=n.startswith('hidden.')) for (n,p),gg in zip(names,paramgrads)]
    assert state(m)==initial and all(p.grad is None for p in m.parameters()) and all(sha(Path(k))==h for k,h in READS.items()) and not torch.cuda.is_initialized()
    with (P/'per_record_initialization.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    save('interface_receipt.json',dict(state='PASS_ZERO_UPDATE_INTERFACE',parameters=97,parameter_shapes={n:list(p.shape) for n,p in names},synthetic_checks=synthetic,guards=guards,real_train_cached_records=610,unchanged_predictions=610,max_logit_difference=0.,max_route_difference=0.,gradient_records=488,gradient_scope='FusedCE diagnostic only, no training objective approved',gradient_norms=gradsave,analytic_delta_gradient_max_error=derivative_error,upstream_score_and_router_gradients_None=True,hidden_zero_expected=True,hidden_after_update_check='NOT_RUN_NO_UPDATES',state_before=initial,state_after=state(m),all_gradients_None=True,source_SHA256=READS,original_model_loaded=False,original_model_forward=0,optimizer_instances=0,parameter_updates=0,DEV79=False,Test=False,real_CUDA_entry='NOT_RUN',elapsed_seconds=time.monotonic()-START,torch_version=torch.__version__))
    print('PASS97_PARAMETER_INTERFACE_610_CACHE_EXACT_FIT488_GRADIENT_NO_UPDATES')
if __name__=='__main__':
    try:main()
    except Exception as e:
        save('failed_interface.json',dict(error=repr(e),traceback=traceback.format_exc(),updates=0,auto_retry=False));raise
