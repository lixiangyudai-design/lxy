"""Frozen Module 2 readout. Preserve the original fused row unless class changes."""
import numpy as np
import torch
from torch import nn

from median_readout import CenteredMedianEvidence

PCV, WET = 2, 3


def propose_scores(oct_scores, views, cfp, route):
    a, b = views[:, 0], views[:, 1]
    p, q = a.argmax(1), b.argmax(1)
    d0 = a[:, PCV].astype(float) - a[:, WET]
    d1 = b[:, PCV].astype(float) - b[:, WET]
    opposing = ((p == PCV) & (q == WET) & (d0 > 0) & (d1 < 0)) | (
        (p == WET) & (q == PCV) & (d0 < 0) & (d1 > 0)
    )
    initial = oct_scores[:, PCV].astype(float) - oct_scores[:, WET]
    ratio = np.ones(len(initial))
    ratio[opposing] = np.abs(d0[opposing] + d1[opposing]) / (
        np.abs(d0[opposing]) + np.abs(d1[opposing])
    )
    margin = d0 + ratio * (initial - d0)
    change = opposing & (margin != initial)
    idx = np.flatnonzero(change)
    oct_new = oct_scores[idx].astype(float)
    mass = np.logaddexp(oct_new[:, PCV], oct_new[:, WET])
    oct_new[:, PCV] = mass - np.logaddexp(0, -margin[idx])
    oct_new[:, WET] = mass - np.logaddexp(0, margin[idx])
    columns = [PCV, WET]
    scores = cfp[idx].astype(float) * route[idx, 0, None] + oct_new * route[idx, 1, None]
    return idx, scores[:, columns]


class Module2ConflictReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.median = CenteredMedianEvidence()

    @torch.inference_mode()
    def forward(self, cfp, native_oct_mean, per_record_oct_scores, route, *, enabled=True, diagnostics=False):
        oct_logits = self.median(native_oct_mean, per_record_oct_scores)
        return self.from_corrected(cfp, oct_logits, per_record_oct_scores, route, enabled=enabled, diagnostics=diagnostics)

    @torch.inference_mode()
    def from_corrected(self, cfp, oct_logits, per_record_oct_scores, route, *, enabled=True, diagnostics=False):
        original = (torch.stack((cfp.float(), oct_logits), dim=1) * route.unsqueeze(-1)).sum(1)
        if original.dtype != torch.float32 or original.shape != cfp.shape:
            raise ValueError("Expected native float32 fused scores shaped [B,4]")
        candidates = []
        if enabled:
            for index, bag in enumerate(per_record_oct_scores):
                if bag.shape[0] == 2:
                    candidates.append(index)
        output = original
        audit = dict(original=original, oct_logits=oct_logits, proposed_rows=None,
                     proposed_pair_f64=None, committed=torch.zeros(len(original),dtype=torch.bool,device=original.device))
        if candidates:
            positions = torch.as_tensor(candidates, dtype=torch.long, device=original.device)
            views = torch.stack([per_record_oct_scores[i] for i in candidates]).float().cpu().numpy()
            ids, pair = propose_scores(
                oct_logits[positions].float().cpu().numpy(), views,
                cfp[positions].float().cpu().numpy(), route[positions].float().cpu().numpy(),
            )
            if len(ids):
                proposed_rows = positions[torch.as_tensor(ids, device=positions.device)]
                proposed = original[proposed_rows].clone()
                proposed[:, [PCV, WET]] = torch.as_tensor(pair, device=original.device, dtype=original.dtype)
                change = proposed.argmax(1) != original[proposed_rows].argmax(1)
                if bool(change.any()):
                    output = original.clone()
                    output[proposed_rows[change]] = proposed[change]
                if diagnostics:
                    audit.update(proposed_rows=proposed_rows,
                                 proposed_pair_f64=torch.from_numpy(pair))
                    audit["committed"][proposed_rows[change]] = True
        return (output, audit) if diagnostics else output
