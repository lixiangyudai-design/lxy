"""Parameter-matched OCT mean control, with no query or key."""
import torch
from torch import nn


class PatchMeanMatched(nn.Module):
    def __init__(self, width=768, hidden=128):
        super().__init__()
        self.input = nn.Linear(width, hidden, bias=False)
        self.output = nn.Linear(hidden, width, bias=False)
        self.gamma = nn.Parameter(torch.ones(()))
        nn.init.zeros_(self.output.weight)

    def forward(self, cfp, patches, slice_valid, patch_valid=None):
        if cfp.ndim != 2 or patches.ndim != 4 or cfp.shape != (patches.shape[0], patches.shape[-1]):
            raise ValueError("Expected CFP [B,D] and OCT [B,K,P,D]")
        if patches.shape[-1] != self.input.in_features:
            raise ValueError("Feature width does not match the input projection")
        if slice_valid.shape != patches.shape[:2] or slice_valid.dtype != torch.bool:
            raise ValueError("Expected a boolean slice mask [B,K]")
        mask = slice_valid.unsqueeze(-1).expand(patches.shape[:-1])
        if patch_valid is not None:
            if patch_valid.shape != mask.shape or patch_valid.dtype != torch.bool:
                raise ValueError("Expected a boolean patch mask [B,K,P]")
            mask = mask & patch_valid
        mask = mask.flatten(1)
        with torch.autocast(device_type=cfp.device.type, enabled=False):
            valid = patches.flatten(1,2).float().masked_fill(~mask.unsqueeze(-1), 0)
            mean = valid.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
            delta = self.gamma * self.output(torch.nn.functional.gelu(self.input(mean)))
        return cfp + delta.to(cfp.dtype)
