"""Isolated probability interface. Original EI is not imported or modified."""
import torch
from torch import nn

def redistribute(base_probability,delta):
    """Tilt PCV/wet conditional odds; preserve baseline exactly atdelta0.

    Baseline no_amd/dry predictions bypass the branch. This does not guarantee
    that an originally correct PCV/wet prediction stays correct after learning.
    Positive/negative formulations keep exponentials<=1 and shifts bounded by
    the probability mass being moved. No fitted threshold or temperature.
    """
    p=base_probability.detach().double();d=delta.double().reshape(-1)
    assert p.shape==(len(d),4) and torch.isfinite(p).all() and torch.isfinite(d).all()
    assert (p>=0).all() and torch.allclose(p.sum(1),torch.ones_like(d),rtol=0,atol=1e-14)
    eligible=(p.argmax(1)==2)|(p.argmax(1)==3)
    a,b=p[:,2],p[:,3];tiny=torch.finfo(torch.float64).tiny
    positive=d.clamp_min(0);negative=d.clamp_max(0)
    # Atzero, clamp_min has derivative1; abs(delta) would incorrectly give0.
    up=b*(a/(a+b*torch.exp(-positive)).clamp_min(tiny))*(-torch.expm1(-positive))
    down=-a*(b/(b+a*torch.exp(negative)).clamp_min(tiny))*(-torch.expm1(negative))
    shift=torch.where(eligible,torch.where(d>=0,up,down),torch.zeros_like(d))
    return torch.stack([p[:,0],p[:,1],a+shift,b-shift],1)

class PairSpecialist(nn.Module):
    def __init__(self,dim=1536):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.head=nn.Linear(dim,1)
            nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,features,base_probability):
        delta=self.head(features.detach().float()).squeeze(-1)
        return redistribute(base_probability,delta)
