"""Synthetic CPU AP-value/gradient checks without optimizer updates."""
from pathlib import Path
import json,torch
from sklearn.metrics import average_precision_score
from smooth_ap_ovr import smooth_ap_loss,smooth_ap_scores
from max_readout import MaxReadout
H=Path(__file__).resolve().parent
with torch.random.fork_rng(devices=[]):
 torch.manual_seed(0);model=MaxReadout();assert sum(p.numel() for p in model.parameters())==6152
 scores=torch.tensor([[0.,0.,.9,.1],[0.,0.,.7,.3],[0.,0.,.8,.2],[0.,0.,.6,.4]],dtype=torch.float64);labels=torch.tensor([2,2,3,3]);aps,c=smooth_ap_scores(scores,labels,1e-4)
 true=torch.tensor([average_precision_score((labels==k).numpy(),scores[:,k].numpy()) for k in [2,3]],dtype=torch.float64)
 assert torch.allclose(aps,true,atol=1e-12,rtol=0)
 x=torch.randn(9,4,dtype=torch.float64,requires_grad=True);y=torch.arange(9)%4
 loss,counts=smooth_ap_loss(x,y);g=torch.autograd.grad(loss,x,retain_graph=True)[0];assert torch.isfinite(g).all() and torch.count_nonzero(g)>0
 perm=torch.tensor([8,4,1,6,3,0,2,5,7]);pl,_=smooth_ap_loss(x[perm],y[perm]);sl,_=smooth_ap_loss(x+torch.arange(9,dtype=torch.float64)[:,None],y)
 assert torch.allclose(loss,pl,atol=1e-13,rtol=0) and torch.allclose(loss,sl,atol=1e-13,rtol=0)
 assert torch.autograd.gradcheck(lambda z:smooth_ap_loss(z,y)[0],(x,),eps=1e-6,atol=1e-4,rtol=1e-3)
 ties=torch.zeros(4,4,dtype=torch.float64,requires_grad=True);tl,_=smooth_ap_loss(ties,labels);assert torch.isfinite(tl) and 0<=float(tl.detach())<=1 and torch.isfinite(torch.autograd.grad(tl,ties)[0]).all()
 single,_=smooth_ap_loss(x,torch.zeros(9,dtype=torch.long));assert float(single.detach())==0
 with (H/'preflight.json').open('x',encoding='utf-8') as f:json.dump(dict(state='passed',synthetic_only=True,parameters=6152,OVR_shape=True,no_tie_small_tau_AP_limit=True,finite_nonzero_gradient=True,finite_difference_gradcheck=True,permutation_invariant=True,row_shift_invariant=True,ties_finite_bounded=True,ties_not_claimed_equivalent_to_sklearn_AP=True,no_eligible_class_zero_loss=True,optimizer_instances=0,updates=0),f,indent=2)
 print('AP synthetic CPU preflight passed; zero updates')
