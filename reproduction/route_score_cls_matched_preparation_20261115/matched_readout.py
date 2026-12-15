"""Identical tiny affine heads, external frozen views and frozen observed anchor."""
import torch
from torch import nn
from stable_route_kernel import apply_route_residual
class MatchedContextReadout(nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0);self.output=nn.Linear(8,1)
            nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
    def forward(self,context8,cfp_scores,corrected_oct_scores,anchor_route):
        if context8.shape!=(len(cfp_scores),8):raise ValueError('Expected paired8-dimensional frozen context')
        if cfp_scores.shape!=(len(context8),4) or corrected_oct_scores.shape!=cfp_scores.shape:raise ValueError('Expected four-class paired scores')
        with torch.autocast(context8.device.type,enabled=False):
            delta=self.output(context8.detach().float());route=apply_route_residual(anchor_route.detach(),delta)
            logits=(torch.stack((cfp_scores.detach().float(),corrected_oct_scores.detach().float()),1)*route[:,:,None]).sum(1)
        return dict(delta=delta,route=route,logits=logits)
