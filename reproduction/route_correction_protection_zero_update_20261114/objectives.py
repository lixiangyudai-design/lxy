"""Explicit loss components only; no weights, trainer, or hidden label input."""
import torch
from torch.nn import functional as F

def class_margins(logits,labels):
    if logits.ndim!=2 or logits.shape[1]!=4 or labels.shape!=(len(logits),):raise ValueError('Expected logits[N,4] and labels[N]')
    rival=torch.arange(4,device=logits.device)[None,:]!=labels[:,None]
    margins=logits.gather(1,labels[:,None])-logits
    return margins[rival].reshape(-1,3)

def correction_and_protection(logits,baseline,labels,correct_mask,protect_mask):
    if not correct_mask.any() or not protect_mask.any() or (correct_mask&protect_mask).any():raise ValueError('Nonempty disjoint masks required')
    correction=F.cross_entropy(logits[correct_mask],labels[correct_mask],reduction='mean')
    original=class_margins(baseline.detach()[protect_mask],labels[protect_mask])
    current=class_margins(logits[protect_mask],labels[protect_mask])
    protection=F.relu(original-current).square().mean()
    return correction,protection
