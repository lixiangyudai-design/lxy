"""Isolated score aggregation prototype. Never imported by production EI."""
import torch
from torch import nn


class ClassEvidenceResidualPool(nn.Module):
    def __init__(self, dim=768, hidden=16, classes=4):
        super().__init__()
        self.dim, self.classes = dim, classes
        self.hidden = nn.Linear(dim, hidden)
        self.activation = nn.GELU()
        # A per-class bias cancels over instances inside Softmax. Omit it.
        self.output = nn.Linear(hidden, classes, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, bags, per_image_scores, native_mean_scores):
        if native_mean_scores.shape != (len(bags), self.classes):
            raise ValueError('Expected native mean OCT logits [B,4]')
        if len(bags) != len(per_image_scores) or not bags:
            raise ValueError('Expected nonempty aligned ragged bags')
        weights, deltas = [], []
        with torch.autocast(native_mean_scores.device.type, enabled=False):
            for h, s in zip(bags, per_image_scores):
                if h.ndim != 2 or h.shape[1] != self.dim or h.shape[0] < 1:
                    raise ValueError('Expected a nonempty [K,768] feature bag')
                if s.shape != (len(h), self.classes):
                    raise ValueError('Score/feature instance mismatch')
                if h.device != native_mean_scores.device or s.device != h.device:
                    raise ValueError('Device mismatch')
                if not torch.isfinite(h).all() or not torch.isfinite(s).all():
                    raise ValueError('Nonfinite valid input')
                h, s = h.detach().float(), s.detach().float()
                a = self.output(self.activation(self.hidden(h))).softmax(dim=0)
                evidence = s - s.mean(dim=1, keepdim=True)
                uniform = torch.full_like(a, 1 / len(h))
                delta = ((a - uniform) * evidence).sum(dim=0)
                weights.append(a)
                deltas.append(delta)
            delta = torch.stack(deltas)
            base = native_mean_scores.detach().float()
            if not torch.isfinite(base).all() or not torch.isfinite(delta).all():
                raise ValueError('Nonfinite baseline or residual')
            return {'corrected': base + delta, 'delta': delta, 'weights': weights}

    def padded(self, features, scores, mask, native_mean_scores):
        if features.ndim != 3 or scores.shape[:2] != features.shape[:2]:
            raise ValueError('Expected aligned [B,K,D]/[B,K,4] inputs')
        if mask.dtype != torch.bool or mask.shape != features.shape[:2]:
            raise ValueError('Expected boolean valid-instance mask')
        if not mask.any(dim=1).all():
            raise ValueError('Empty records are forbidden')
        return self([h[m] for h, m in zip(features, mask)],
                    [s[m] for s, m in zip(scores, mask)], native_mean_scores)


def frozen_fusion(cfp_scores, oct_scores, route):
    """Same arithmetic for differentiable loss and detached prediction paths."""
    if cfp_scores.shape != oct_scores.shape or route.shape != (len(oct_scores), 2):
        raise ValueError('Expected CFP/OCT [B,4] and route [B,2]')
    branches = torch.stack([cfp_scores.detach().float(), oct_scores.float()], dim=1)
    g = route.detach().float()
    prediction = (branches.detach() * g.unsqueeze(-1)).sum(dim=1)
    fusion_for_loss = (branches * g.unsqueeze(-1)).sum(dim=1)
    if not torch.equal(prediction, fusion_for_loss):
        raise AssertionError('Training/inference value mismatch')
    return prediction, fusion_for_loss
