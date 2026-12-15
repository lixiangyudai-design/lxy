"""One non-gated ABMIL scorer, fixed 768->64->1, no other trainable module."""
import torch
from torch import nn

class OCTAttentionPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.V=nn.Linear(768,64,bias=True)
        self.w=nn.Linear(64,1,bias=False)
        nn.init.zeros_(self.w.weight)
        assert sum(p.numel() for p in self.parameters())==49280

    def forward(self,features):
        assert features.ndim==2 and features.shape[1]==768 and len(features)>0
        assert features.dtype==torch.float32 and not features.requires_grad
        # Score only instances of this one record; no padding/batch softmax.
        with torch.autocast(device_type=features.device.type,enabled=False):
            logits=self.w(torch.tanh(self.V(features))).squeeze(-1)
            weights=logits.softmax(dim=0)
            uniform=torch.full_like(weights,1./len(weights))
            # Algebraically sum_i a_i h_i. At a_i=1/K this evaluates the
            # exact original mean, avoiding rounding differences in sum(h/K).
            mean=features.mean(dim=0)
            correction=((weights-uniform)[:,None]*features).sum(dim=0)
            pooled=(mean+correction).unsqueeze(0)
        return pooled,weights
