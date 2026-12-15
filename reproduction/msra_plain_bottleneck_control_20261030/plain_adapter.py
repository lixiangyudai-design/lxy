"""Prepared plain bottleneck control. Not yet runtime-tested or trained.

Same non-affine LN, bias-free 768->64->768 projections, zero up initialization,
and initialization seed as the historical MSRA. GELU is token-wise and adds
no spatial attention or token mixing. Attachment and real-model equivalence
must be checked before any experiment is launched.
"""
import torch
from torch import nn
from torch.nn import functional as F


class PlainPatchAdapter(nn.Module):
    def __init__(self, dim=768, hidden=64):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(20261019)
            self.down = nn.Linear(dim, hidden, bias=False)
            self.act = nn.GELU()
            self.up = nn.Linear(hidden, dim, bias=False)
            nn.init.zeros_(self.up.weight)
        self.dim = dim
        assert sum(p.numel() for p in self.parameters()) == 2 * dim * hidden

    def forward(self, tokens):
        assert tokens.ndim == 3 and tokens.shape[-1] == self.dim
        z = F.layer_norm(tokens, (self.dim,), eps=1e-6)
        delta = self.up(self.act(self.down(z))).to(tokens.dtype)
        return tokens + delta
