"""Synthetic CPU checks only; no optimizer or update."""
from pathlib import Path
import json,torch
from max_readout import MaxReadout,objectives,ranking_loss
H=Path(__file__).resolve().parent
with torch.random.fork_rng(devices=[]):
 torch.manual_seed(0);model=MaxReadout();assert sum(p.numel() for p in model.parameters())==6152
 batch=dict(CFP_patch=[torch.randn(7,768) for _ in range(4)],OCT_patches=[[torch.randn(7,768),torch.randn(7,768)] for _ in range(4)],route=torch.tensor([[.3,.7]]*4),baseline_logits=torch.randn(4,4))
 z=model(batch);assert torch.equal(z,batch['baseline_logits'])
 y=torch.arange(4);w=torch.ones(4);ce,rank,counts=objectives(z,y,w);assert counts==[3,3,3,3]
 (ce+.1*rank).backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
 gnorm=float(sum(p.grad.double().square().sum() for p in model.parameters()).sqrt());assert gnorm>0
 model.zero_grad(set_to_none=True);assert all(p.grad is None for p in model.parameters())
 x=torch.randn(8,4,dtype=torch.float64,requires_grad=True);labels=torch.arange(8)%4;v,c=ranking_loss(x,labels);perm=torch.tensor([7,3,1,0,6,5,2,4]);pv,_=ranking_loss(x[perm],labels[perm]);sv,_=ranking_loss(x+torch.arange(8,dtype=torch.float64)[:,None],labels)
 assert torch.allclose(v,pv,atol=1e-14,rtol=0) and torch.allclose(v,sv,atol=1e-14,rtol=0)
 single,_=ranking_loss(x,torch.zeros(8,dtype=torch.long));assert float(single)==0
 assert torch.autograd.grad(single,x)[0].count_nonzero()==0
 with (H/'local_preflight.json').open('x',encoding='utf-8') as f:json.dump(dict(state='passed',synthetic_only=True,parameters=6152,initial_baseline_exact=True,finite_nonzero_gradient=True,gradient_norm=gnorm,ranking_permutation_invariant=True,ranking_row_shift_invariant=True,single_class_batch_zero_loss=True,optimizer_instances=0,updates=0,real_feature_or_EI_forward=False),f,indent=2)
 print('Synthetic preflight passed; no parameter updates')
