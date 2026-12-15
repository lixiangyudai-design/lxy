"""Synthetic-only CPU tests; no training, optimizer, datasets or model weights."""
from pathlib import Path
import hashlib,json,time
import numpy as np
import torch
from torch.nn import functional as F
from ei_bilinear_referral import EIBilinearReferral,modulate_route
from isolated_readout import FrozenReadout
from median_readout import CenteredMedianEvidence

P=Path(__file__).resolve().parent;start=time.monotonic()
def state(model):
    return {n:hashlib.sha256(v.detach().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest() for n,v in model.state_dict().items()}
def save(n,v):
    with (P/n).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False)
torch.set_num_threads(4);torch.manual_seed(0);rng=np.random.default_rng(0)
protocol=json.loads((P/'protocol.json').read_text())
w={}
for prefix,dim in [('cfp',768),('oct',768),('route',1536)]:
    out=2 if prefix=='route' else 4
    w[prefix+'_W']=(rng.standard_normal((out,dim))/np.sqrt(dim)).astype('float32')
    w[prefix+'_b']=(rng.standard_normal(out)*0.1).astype('float32')
readout=FrozenReadout(w,CenteredMedianEvidence()).eval().requires_grad_(False)
op=EIBilinearReferral().float().eval()
assert sum(p.numel() for p in op.parameters())==12292
before=state(op);frozen_before=state(readout);results=[];gradient_rows=[]
counts=[1,2,3,4,1,3,2,5];mask=torch.arange(5)[None,:]<torch.tensor(counts)[:,None]
f=torch.randn(8,768,requires_grad=True);o=torch.randn(8,5,768,requires_grad=True)
for bf16 in [False,True]:
    out=readout(f,o,mask,native_bf16=bf16)
    result=op(f,out['pooled'],out['CFP'],out['corrected'],out['route'])
    assert torch.equal(result['trust'],torch.full((8,2),0.5))
    assert torch.equal(result['route'],out['route'].float())
    assert torch.equal(result['prediction'],out['prediction'])
    assert torch.equal(result['branch_probabilities'][:,1],torch.softmax(out['corrected'].float(),1))
    assert not torch.equal(out['corrected'],out['OCT']),'Synthetic fixture failed to distinguish corrected vs native scores'
    assert not torch.equal(result['branch_probabilities'][:,1],torch.softmax(out['OCT'].float(),1))
    for i,n in enumerate(counts):
        if n==1:assert torch.equal(out['corrected'][i],out['OCT'][i])
    # All original parameters remain frozen; inputs are explicitly detached.
    synthetic_labels=torch.arange(8)%4
    # Symmetric targets at trust=.5 cancel each summed bias derivative.
    balanced_targets=torch.tensor([[0.,1.],[1.,0.]]*4)
    balanced=F.mse_loss(result['trust'],balanced_targets)
    balanced_grads=torch.autograd.grad(balanced,list(op.parameters()),retain_graph=True)
    assert all(torch.isfinite(g).all() for g in balanced_grads)
    assert torch.count_nonzero(balanced_grads[1])==0 and torch.count_nonzero(balanced_grads[3])==0
    assert balanced_grads[0].norm()>0 and balanced_grads[2].norm()>0
    # Asymmetric synthetic targets probe bias paths without this cancellation.
    targets=torch.tensor([[0.,1.],[1.,0.],[1.,1.],[1.,0.],[0.,1.],[1.,0.],[1.,1.],[0.,1.]])
    losses={'correctness_MSE':F.mse_loss(result['trust'],targets),'fusion_CE':F.cross_entropy(result['prediction'],synthetic_labels)}
    for name,loss in losses.items():
        named=list(op.named_parameters());grads=torch.autograd.grad(loss,[p for _,p in named]+[f,o],retain_graph=True,allow_unused=True)
        assert grads[-2] is None and grads[-1] is None
        for (n,p),g in zip(named,grads[:-2]):
            assert g is not None and torch.isfinite(g).all() and g.norm()>0
            gradient_rows.append(dict(precision='CPU_BF16_readout' if bf16 else 'CPU_FP32_readout',loss=name,parameter=n,norm=float(g.double().norm())))
    assert all(p.grad is None for p in op.parameters())
    assert all(p.grad is None and not p.requires_grad for p in readout.parameters())
    op.train();train=op(f,out['pooled'],out['CFP'],out['corrected'],out['route']);op.eval()
    assert torch.equal(train['prediction'],result['prediction'])
    # Finite padding must have no effect on the frozen mean, median or referral.
    changed=o.detach().clone();changed[~mask]=12345
    other=readout(f,changed,mask,native_bf16=bf16)
    other_result=op(f,other['pooled'],other['CFP'],other['corrected'],other['route'])
    assert torch.equal(other_result['prediction'],result['prediction'])
    r=torch.tensor([[0.2,0.8]]*8,dtype=torch.float32)
    modulated=modulate_route(out['route'],r);g=out['route'].float()
    algebra=g.sum(1,keepdim=True)*(g*r)/(g*r).sum(1,keepdim=True)
    algebra_error=float((modulated-algebra).abs().max());assert algebra_error<=2e-7
    assert torch.allclose(modulated.sum(1),g.sum(1),atol=1.2e-7,rtol=0)
    assert torch.equal(modulate_route(out['route'],torch.full((8,2),0.75)),g)
    results.append(dict(precision='CPU_BF16_frozen_synthetic_readout' if bf16 else 'CPU_FP32_frozen_synthetic_readout',records=8,counts=counts,zero_init_max_logit_difference=float((result['prediction']-out['prediction']).abs().max()),neutral_route_exact=True,trust_half_exact=True,uses_corrected_OCT_probability=True,train_eval_equal=True,padding_ignored=True,original_input_gradients_None=True,nonneutral_algebra_max_error=algebra_error,original_route_row_sum_preserved=True))
assert state(op)==before and state(readout)==frozen_before
guards=[]
for name,args in [('negative_route',(torch.tensor([[-1.,2.]]),torch.full((1,2),0.5))),('zero_route',(torch.zeros(1,2),torch.full((1,2),0.5))),('nan_trust',(torch.ones(1,2)/2,torch.full((1,2),float('nan')))),('endpoint_trust',(torch.ones(1,2)/2,torch.tensor([[0.,1.]])))]:
    try:modulate_route(*args)
    except ValueError:guards.append(name)
    else:raise AssertionError(name+' guard failed')
for p,h in protocol['preserved_sources_SHA256'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
save('synthetic_interface_receipt.json',dict(state='PASS_SYNTHETIC_INTERFACE_ONLY',checks=results,parameter_count=12292,parameter_shapes={n:list(v.shape) for n,v in op.named_parameters()},gradient_norms=gradient_rows,invalid_input_guards=guards,new_head_state_unchanged=True,synthetic_frozen_readout_unchanged=True,all_parameter_gradients_None=True,parameter_updates=0,optimizer_instances=0,real_checkpoint_loaded=False,real_data_read=False,development79_run=False,Test_access=False,real_EI_or_CUDA_equivalence='NOT_RUN',elapsed_seconds=time.monotonic()-start,torch_version=torch.__version__))
print('PASS_SYNTHETIC_INTERFACE_ONLY; zero parameter updates; real EI/CUDA NOT_RUN')
