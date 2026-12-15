"""PDF-inspired TCP estimators and a separately disclosed EI interface adapter.

This is not the original PDF Co-Belief/relative-calibration implementation.
"""
import torch
from torch import nn

class TCPPair(nn.Module):
    def __init__(self):
        super().__init__()
        # The checked author's confidence head composes affine layers without
        # intermediate activations. A single affine+sigmoid preserves that
        # function family, not its overparameterized optimization dynamics.
        with torch.random.fork_rng(devices=[]):
            self.cfp=nn.Linear(768,1)
            self.oct=nn.Linear(768,1)
            for p in self.parameters():nn.init.zeros_(p)

    def forward(self,cfp,oct):
        if cfp.ndim!=2 or cfp.shape!=oct.shape or cfp.shape[1]!=768:
            raise ValueError('Paired [B,768] CLS required')
        return torch.cat([torch.sigmoid(self.cfp(cfp)),torch.sigmoid(self.oct(oct))],1)

def modulate_route(original_route,reliability):
    """Exact identity at both reliabilities=.5; preserve original weight sum.

    Algebraically, g'_m=(sum g)*g_m*a_m/sum(g*a), a_m=2*r_m.
    The two-weight difference form avoids renormalizing baseline floats at init.
    This adapter is new interface glue, not a claimed component of original PDF.
    """
    if original_route.shape!=reliability.shape or original_route.shape[1]!=2:
        raise ValueError('Expected two paired modality weights')
    a=2*reliability;gf,go=original_route.unbind(1);af,ao=a.unbind(1)
    denom=gf*af+go*ao
    if not torch.isfinite(denom).all() or not (denom>0).all():
        raise ValueError('Non-positive or nonfinite reliability-weighted mass')
    shift=gf*go*(af-ao)/denom
    result=torch.stack([gf+shift,go-shift],1)
    if not torch.isfinite(result).all() or (result<0).any():
        raise ValueError('Invalid modulated weights')
    return result

def fuse(scores,route):
    if scores.ndim!=3 or scores.shape[1:]!=(2,4):
        raise ValueError('Expected frozen [B,2,4] branch logits')
    return (scores*route.unsqueeze(-1)).sum(1)
