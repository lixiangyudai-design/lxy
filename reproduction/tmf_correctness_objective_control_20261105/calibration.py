"""Low-dimensional TCP calibration, not an original-PDF replication."""
import torch
from torch import nn

def confidence_features(branch_scores):
    if branch_scores.ndim!=3 or branch_scores.shape[1:]!=(2,4):
        raise ValueError('Frozen [B,2,4] branch logits required')
    with torch.no_grad():
        p=torch.softmax(branch_scores.double(),dim=2)
        top=p.sort(dim=2,descending=True).values
        maximum=top[:,:,0].float()
        entropy=-(p*p.log()).sum(2)/torch.log(torch.tensor(4.,dtype=p.dtype))
        features=torch.stack([top[:,:,0],top[:,:,0]-top[:,:,1],entropy],2).float()
    if not torch.isfinite(features).all() or not ((maximum>0)&(maximum<1)).all():
        raise ValueError('Invalid probability features; do not silently clip')
    return features,maximum

class ConfidenceCalibration(nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.cfp=nn.Linear(3,1)
            self.oct=nn.Linear(3,1)
            for p in self.parameters():nn.init.zeros_(p)

    def forward(self,features,maximum):
        if features.shape!=(len(maximum),2,3) or maximum.shape!=(len(features),2):
            raise ValueError('Expected [B,2,3] and [B,2]')
        delta=torch.cat([self.cfp(features[:,0]),self.oct(features[:,1])],1)
        # sigmoid(logit(p)+delta), evaluated in difference form for exact delta0.
        e=torch.expm1(delta);denom=1+maximum*e
        if not torch.isfinite(denom).all() or not (denom>0).all():
            raise ValueError('Invalid calibration denominator')
        corrected=maximum+maximum*(1-maximum)*e/denom
        if not torch.isfinite(corrected).all() or not ((corrected>0)&(corrected<1)).all():
            raise ValueError('Invalid calibrated TCP')
        return corrected

def calibration_route(route,corrected,maximum):
    """Reweight only the learned correction; zero correction preserves old route."""
    factor=corrected/maximum
    gf,go=route.unbind(1);af,ao=factor.unbind(1)
    denominator=gf*af+go*ao
    if not torch.isfinite(denominator).all() or not (denominator>0).all():
        raise ValueError('Invalid route denominator')
    shift=gf*go*(af-ao)/denominator
    new=torch.stack([gf+shift,go-shift],1)
    if not torch.isfinite(new).all() or (new<0).any():raise ValueError('Invalid route')
    return new

def fuse(scores,route):return (scores*route[:,:,None]).sum(1)
