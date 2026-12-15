"""Matched affine score-conditioned route residual; no hidden training."""
import math
import numpy as np
import torch
from torch import nn
from route_residual import RouteConditionedResidual,apply_route_residual
from interval_helpers import weight_interval,logit

class AffineRouteCorrection(RouteConditionedResidual):
    def __init__(self):
        super().__init__();self.act=nn.Identity()
        for p in self.hidden.parameters():p.requires_grad_(False)

def safe_scale(f,o,g,y,baseline,delta):
    constraints=[]
    for i in np.where(baseline.argmax(1)==y)[0]:
        L,U,lc,uc,valid=weight_interval(f[i],o[i],int(y[i]));assert valid
        a=float(delta[i,0])
        if a==0:constraints.append((1.,True));continue
        q=math.log(float(g[i,0]))-math.log(float(g[i,1]));lo=(logit(L)-q)/a;hi=(logit(U)-q)/a
        if a<0:lo,hi,lc,uc=hi,lo,uc,lc
        if lo<0:lo=0.;lc=True
        if hi>1:hi=1.;uc=True
        assert lo==0 and lc and hi>=0
        constraints.append((hi,uc))
    upper=min(a for a,b in constraints);closed=all(b for a,b in constraints if a==upper)
    return (1. if upper==1 and closed else .99*upper),upper,closed

def replay(model,f,o,g,k):
    with torch.inference_mode():
        raw=model(f,o,g);delta=raw['delta']*np.float32(k);route=apply_route_residual(g,delta)
        prediction=(torch.stack((f,o),1)*route[:,:,None]).sum(1)
    return dict(logits=prediction.numpy(),delta=delta.numpy(),route=route.numpy())
