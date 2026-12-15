"""CPU-reviewed candidate only; not attached to EI or used for a training run.

Adapted from the projection/cross-mask mechanism in CaMN (WACV 2025):
https://github.com/brillard1/CaMN/blob/main/mm_models.py

This is a two-modality residual rewrite. It does not reproduce the complete
CaMN architecture, its BatchNorm/GELU pipeline, alignment loss, AMR/text/MAE
components, or its batch-wise feature self-attention.
"""
import torch
from torch import nn


class CrossMaskResidual(nn.Module):
    def __init__(self, dim=768, hidden=64, classes=4, initialization_seed=20261021):
        super().__init__()
        self.dim = dim
        # Independent CPU initialization: leave the experiment's global RNG alone.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(initialization_seed)
            self.norm_o = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.norm_f = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.value_o = nn.Linear(dim, hidden, bias=False)
            self.value_f = nn.Linear(dim, hidden, bias=False)
            self.mask_o = nn.Linear(dim, hidden, bias=False)
            self.mask_f = nn.Linear(dim, hidden, bias=False)
            self.head = nn.Linear(2 * hidden, classes, bias=False)
            nn.init.zeros_(self.head.weight)

    def forward(self, h_o, h_f):
        if h_o.ndim != 2 or h_o.shape != h_f.shape or h_o.shape[-1] != self.dim:
            raise ValueError('Require two paired case-level CLS arrays B x dim.')
        # The selected EI+MSRA remains fixed in this candidate screening design.
        x_o, x_f = self.norm_o(h_o.detach()), self.norm_f(h_f.detach())
        v_o, v_f = self.value_o(x_o), self.value_f(x_f)
        a_o, a_f = self.mask_o(x_o).sigmoid(), self.mask_f(x_f).sigmoid()
        q = torch.cat((a_o * v_f, a_f * v_o), dim=-1)
        return self.head(q)
