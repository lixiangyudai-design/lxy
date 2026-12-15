"""Independent second-stage CFP readout over frozen auxiliary OCT patches."""
from typing import NamedTuple

import torch
from torch import nn


class OCTPatchRetrieval(nn.Module):
    """One query per record, one head, and masked mean as a matched input control."""

    def __init__(self, width=768, hidden=64):
        super().__init__()
        self.width = width
        self.hidden = hidden
        self.query = nn.Linear(width, hidden, bias=False)
        self.key = nn.Linear(width, hidden, bias=False)
        self.value = nn.Linear(width, hidden, bias=False)
        self.output = nn.Linear(hidden, width, bias=False)
        self.gamma = nn.Parameter(torch.ones(()))
        nn.init.zeros_(self.output.weight)

    def forward(self, cfp, patches, slice_valid, patch_valid=None, *, mode="attention",
                exclude_first=False):
        if cfp.ndim != 2 or cfp.shape[-1] != self.width:
            raise ValueError("CFP CLS must have shape [B,D]")
        if patches.ndim != 4 or patches.shape[0] != len(cfp) or patches.shape[-1] != self.width:
            raise ValueError("OCT patches must have shape [B,K,P,D]")
        if patches.shape[1] < 1 or patches.shape[2] < 1:
            raise ValueError("Use a padded [B,K,P,D] tensor and mark empty entries with the mask")
        if slice_valid.shape != patches.shape[:2] or slice_valid.dtype != torch.bool:
            raise ValueError("Slice mask must have shape [B,K] and dtype bool")
        valid = slice_valid.unsqueeze(-1).expand(patches.shape[:-1])
        if patch_valid is not None:
            if patch_valid.shape != valid.shape or patch_valid.dtype != torch.bool:
                raise ValueError("Patch mask must have shape [B,K,P] and dtype bool")
            valid = valid & patch_valid
        if exclude_first:
            first_slice = slice_valid & slice_valid.cumsum(1).eq(1)
            valid = valid & ~first_slice.unsqueeze(-1)
        mask = valid.flatten(1)
        # Padded content cannot leak into key/value computations or gradients.
        with torch.autocast(device_type=cfp.device.type, enabled=False):
            if mode == "mean":
                values = patches.flatten(1, 2).float().masked_fill(~mask.unsqueeze(-1), 0)
                pooled = values.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
                retrieved = self.value(pooled)
            elif mode == "attention":
                values = patches.flatten(1, 2).float().masked_fill(~mask.unsqueeze(-1), 0)
                q = self.query(cfp.float()).unsqueeze(1)
                k = self.key(values)
                v = self.value(values)
                score = (q @ k.transpose(1, 2)).squeeze(1) * (self.hidden ** -.5)
                score = score.masked_fill(~mask, torch.finfo(score.dtype).min)
                weight = score.softmax(1).masked_fill(~mask, 0)
                retrieved = (weight.unsqueeze(1) @ v).squeeze(1)
            else:
                raise ValueError(f"Unsupported readout {mode!r}")
            delta = self.gamma * self.output(retrieved)
        # With no selected patch, bias-free projections yield exact zero.
        return cfp + delta.to(cfp.dtype)


class Readout(NamedTuple):
    cfp_cls: torch.Tensor
    cfp_logits: torch.Tensor
    ei_logits: torch.Tensor
    probabilities: torch.Tensor


def module_one_probabilities(ei_logits, first_oct_logits):
    return (ei_logits.double().softmax(-1) + first_oct_logits.double().softmax(-1)) * .5


def frozen_cfp_readout(retrieval, cfp_head, cfp, patches, slice_valid, *,
                       native_cfp_logits, native_oct_logits, native_route, native_ei_logits,
                       first_oct_logits, patch_valid=None, enable_module2=False,
                       mode="attention", exclude_first=False):
    if not enable_module2:
        return Readout(cfp, native_cfp_logits, native_ei_logits,
                       module_one_probabilities(native_ei_logits, first_oct_logits))
    if cfp_head.training or any(p.requires_grad for p in cfp_head.parameters()):
        raise ValueError("Run the original CFP classification head frozen and in eval mode")
    updated = retrieval(cfp, patches, slice_valid, patch_valid, mode=mode, exclude_first=exclude_first)
    with torch.autocast(device_type=cfp.device.type, dtype=torch.bfloat16,
                        enabled=native_cfp_logits.dtype == torch.bfloat16):
        cfp_logits = cfp_head(updated)
        logits = torch.stack((cfp_logits, native_oct_logits), dim=1)
        ei_logits = (logits * native_route.unsqueeze(-1)).sum(1)
    return Readout(updated, cfp_logits, ei_logits, module_one_probabilities(ei_logits, first_oct_logits))


def n_macs(tokens, width=768, hidden=64, mode="attention"):
    """Dense projection and attention MACs per record, including padded slots."""
    if mode == "mean":
        return 2 * width * hidden
    return 2 * width * hidden + tokens * (2 * width * hidden + 2 * hidden)
