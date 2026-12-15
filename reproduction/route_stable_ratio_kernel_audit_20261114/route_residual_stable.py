"""Isolated score-and-original-route conditioned adapter, not a trainer."""
import torch
from torch import nn

def apply_route_residual(original_route,delta):
    if original_route.ndim!=2 or original_route.shape[1]!=2 or delta.shape!=(len(original_route),1):
        raise ValueError('Expected route[B,2] and residual[B,1]')
    if original_route.dtype not in (torch.float32,torch.bfloat16) or delta.dtype!=torch.float32:
        raise ValueError('FP32/BF16 route and FP32 residual required')
    g=original_route.detach().float()
    if not torch.isfinite(g).all() or not (g>0).all():
        raise ValueError('Both original weights must be strictly positive for a ratio residual')
    if not torch.isfinite(delta).all():raise ValueError('Nonfinite route residual')
    # Same positive-ratio mapping; avoid subtracting nearly equal FP32 weights.
    gd=g.to(torch.float64)
    shift_logits=torch.cat((delta.to(torch.float64),torch.zeros_like(delta,dtype=torch.float64)),1)
    route64=torch.softmax(torch.log(gd)+shift_logits,dim=1)*gd.sum(1,keepdim=True)
    route=route64.to(torch.float32)
    if not torch.isfinite(route).all() or (route<0).any():raise ValueError('Invalid corrected route')
    return route

class RouteConditionedResidual(nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.hidden=nn.Linear(10,8)
            self.act=nn.GELU(approximate='none')
            self.output=nn.Linear(8,1)
            nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self,cfp_scores,corrected_oct_scores,original_route):
        if cfp_scores.ndim!=2 or cfp_scores.shape[1]!=4 or corrected_oct_scores.shape!=cfp_scores.shape:
            raise ValueError('Both frozen four-class scores[B,4] required')
        if original_route.shape!=(len(cfp_scores),2) or len(cfp_scores)==0:raise ValueError('Invalid paired route')
        if any(x.device!=self.output.weight.device for x in [cfp_scores,corrected_oct_scores,original_route]):raise ValueError('Devices differ')
        if self.output.weight.dtype!=torch.float32:raise ValueError('New head must remain FP32')
        with torch.autocast(cfp_scores.device.type,enabled=False):
            f=cfp_scores.detach().float();o=corrected_oct_scores.detach().float();g=original_route.detach()
            if not torch.isfinite(f).all() or not torch.isfinite(o).all():raise ValueError('Nonfinite frozen scores')
            x=torch.cat([f-f.mean(1,keepdim=True),o-o.mean(1,keepdim=True),g.float()],1)
            delta=self.output(self.act(self.hidden(x)))
            route=apply_route_residual(g,delta)
            prediction=(torch.stack([f,o],1)*route[:,:,None]).sum(1)
        if not torch.isfinite(prediction).all():raise ValueError('Nonfinite fused output')
        return dict(prediction=prediction,route=route,delta=delta,condition_features=x)
