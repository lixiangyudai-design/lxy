"""Isolated CDRA engineering probe; not imported by any production entry point."""
import torch
from torch import nn


class TemporaryCDRA(nn.Module):
    def __init__(self, dim=768, hidden=32, seed=0):
        super().__init__()
        self.dim = dim
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.shared = nn.Sequential(nn.Linear(4 * dim, hidden), nn.GELU())
            self.cfp_residual = nn.Linear(hidden, dim)
            self.oct_residual = nn.Linear(hidden, dim)
            for head in (self.cfp_residual, self.oct_residual):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

    def forward(self, cfp, oct_images, valid):
        if cfp.ndim != 2 or oct_images.ndim != 3:
            raise ValueError('Expected [B,D] and [B,N,D]')
        if cfp.shape != (oct_images.shape[0], self.dim) or oct_images.shape[2] != self.dim:
            raise ValueError('Feature dimensions differ')
        if valid.shape != oct_images.shape[:2] or valid.dtype != torch.bool:
            raise ValueError('Explicit boolean instance mask required')
        counts = valid.sum(1)
        if torch.any(counts == 0):
            raise ValueError('Empty OCT bag forbidden')
        record, instance = valid.nonzero(as_tuple=True)
        f = cfp[record]
        o = oct_images[record, instance]
        u = torch.cat((f, o, f - o, f * o), dim=-1)
        hidden = self.shared(u)
        df = self.cfp_residual(hidden)
        do = self.oct_residual(hidden)
        sum_df = torch.zeros_like(cfp).index_add(0, record, df)
        new_f = cfp + sum_df / counts[:, None]
        flat_index = record * oct_images.shape[1] + instance
        dense_do = torch.zeros_like(oct_images).flatten(0, 1).index_copy(0, flat_index, do)
        new_o = oct_images + dense_do.reshape_as(oct_images)
        return new_f, new_o

    def parameter_groups_for_audit(self):
        return {
            'CFP_residual': list(self.cfp_residual.named_parameters()),
            'OCT_residual': list(self.oct_residual.named_parameters()),
            'shared_bottleneck': list(self.shared.named_parameters()),
        }
