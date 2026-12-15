"""Isolated EI adaptation, not imported by a production entry or a trainer.

The author-style bilinear two-class trust head consumes EI branch Softmax,
not Dirichlet belief. Existing EI heads, median correction and router are external.
"""
import torch
from torch import nn
from torch.nn import functional as F


def modulate_route(original_route, trust):
    """Preserve S=sum(original_route), including native BF16 rounding in S.

    Equivalent in real arithmetic to S*g_m*r_m/sum(g*r); not forced unit sum.
    The difference form returns original values exactly for equal reliabilities.
    """
    if original_route.ndim!=2 or original_route.shape[1]!=2 or trust.shape!=original_route.shape:
        raise ValueError('Two paired [B,2] route and trust tensors required')
    if original_route.dtype not in (torch.float32,torch.bfloat16):
        raise ValueError('Audited route dtypes are FP32 and BF16 only')
    g=original_route.detach().float()
    if not torch.isfinite(g).all() or (g<0).any() or not (g.sum(1)>0).all():
        raise ValueError('Invalid original route')
    if trust.dtype!=torch.float32 or not torch.isfinite(trust).all() or not ((trust>0)&(trust<1)).all():
        raise ValueError('Finite FP32 trust strictly between zero and one required')
    gf,go=g.unbind(1);af,ao=(2*trust).unbind(1)
    denominator=gf*af+go*ao
    if not torch.isfinite(denominator).all() or not (denominator>0).all():
        raise ValueError('Invalid relative trust denominator')
    shift=gf*go*(af-ao)/denominator
    result=torch.stack((gf+shift,go-shift),1)
    if not torch.isfinite(result).all() or (result<0).any():
        raise ValueError('Invalid modulated route; no silent clipping')
    return result


class EIBilinearReferral(nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.cfp=nn.Bilinear(768,4,2,bias=True)
            self.oct=nn.Bilinear(768,4,2,bias=True)
            for p in self.parameters():nn.init.zeros_(p)

    def forward(self,cfp_cls,pooled_oct_cls,cfp_scores,corrected_oct_scores,original_route):
        batch=cfp_cls.shape[0]
        if batch==0 or cfp_cls.shape!=(batch,768) or pooled_oct_cls.shape!=(batch,768):
            raise ValueError('Paired nonempty [B,768] CLS required')
        if cfp_scores.shape!=(batch,4) or corrected_oct_scores.shape!=(batch,4):
            raise ValueError('CFP and SECOND-MODULE-CORRECTED OCT scores [B,4] required')
        tensors=[cfp_cls,pooled_oct_cls,cfp_scores,corrected_oct_scores,original_route]
        if any(x.device!=cfp_cls.device for x in tensors) or cfp_cls.device!=self.cfp.weight.device:
            raise ValueError('All input and module devices must agree')
        if any(not torch.isfinite(x).all() for x in tensors):raise ValueError('Nonfinite input')
        if self.cfp.weight.dtype!=torch.float32 or self.oct.weight.dtype!=torch.float32:
            raise ValueError('Keep referral parameters FP32')
        with torch.autocast(cfp_cls.device.type,enabled=False):
            hs=(cfp_cls.detach().float(),pooled_oct_cls.detach().float())
            scores=torch.stack((cfp_scores.detach().float(),corrected_oct_scores.detach().float()),1)
            probabilities=torch.softmax(scores,dim=-1)
            logits=torch.stack((self.cfp(hs[0],probabilities[:,0]),self.oct(hs[1],probabilities[:,1])),1)
            alpha=F.softplus(logits)+1
            trust=alpha[:,:,1]/alpha.sum(-1)
            route=modulate_route(original_route,trust)
            prediction=(scores*route[:,:,None]).sum(1)
        if not torch.isfinite(prediction).all():raise ValueError('Nonfinite output')
        return dict(trust=trust,route=route,prediction=prediction,
                    branch_probabilities=probabilities,referral_alpha=alpha)
