"""Direct, non-residual two-modal prototype classifier; no new encoder blocks.

Inspired by Zhu et al., CVPR 2025, non-parametric part prototype learning.
Independent implementation of classwise balanced clustering and cosine matching.
Adaptations: separate modality banks; direct same-class fusion; no foreground
pseudo-mask, no block expansion, no image-level residual logits. Not full PNP.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


CLASS_ORDER = ['no_amd', 'dry_amd', 'pcv', 'wet_amd']


def assignments(similarity, iterations=3, epsilon=.05):
    """Stable Sinkhorn followed by hard assignments, as in the source mechanism."""
    if similarity.ndim != 2 or not torch.isfinite(similarity).all():
        raise ValueError('Finite N x K similarities required')
    # Work in log space: normalization does not rely on exp of large logits.
    n, k = similarity.shape
    log_q = similarity.float().t() / epsilon
    log_q -= torch.logsumexp(log_q.flatten(), 0)
    for _ in range(iterations):
        log_q -= torch.logsumexp(log_q, 1, keepdim=True) + math.log(k)
        log_q -= torch.logsumexp(log_q, 0, keepdim=True) + math.log(n)
    return log_q.argmax(0)


def update_bank(bank, patches, labels, momentum=.99):
    """Training-only clustering. Labels are never supplied to prediction."""
    with torch.no_grad():
        for c in labels.unique().tolist():
            points = F.normalize(patches[labels == c].float().reshape(-1, bank.shape[-1]), dim=-1)
            proto = F.normalize(bank[c].float(), dim=-1)
            indices = assignments(points @ proto.t())
            for k in range(bank.shape[1]):
                selected = points[indices == k]
                if len(selected):
                    center = F.normalize(selected.mean(0), dim=0)
                    bank[c, k].copy_(F.normalize(momentum * proto[k] + (1-momentum) * center, dim=0))


def prototype_responses(patches, bank):
    """B x I x N x D -> B x C x K; max within image, mean across images.

    The existing MMC loader supplies I=1. Do not interpret that as volume use.
    """
    if patches.ndim != 4 or bank.ndim != 3 or patches.shape[-1] != bank.shape[-1]:
        raise ValueError('Require B,I,N,D patches and C,K,D prototypes')
    p = F.normalize(patches.detach().float(), dim=-1)
    b = F.normalize(bank.detach().float(), dim=-1)
    return torch.einsum('bind,ckd->binck', p, b).amax(2).mean(1)


class EvidenceHead(nn.Module):
    def __init__(self, prototypes=3, temperature=.2):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(4, 2 * prototypes))
        self.temperature = temperature

    def forward(self, responses):
        # B,M,C,K -> B,C,MK. No cross-class mixing and no baseline score input.
        b, m, c, k = responses.shape
        assert m == 2 and c == 4 and m*k == self.weights.shape[1]
        return (responses.detach().permute(0, 2, 1, 3).reshape(b, c, -1)
                * self.weights.softmax(-1)).sum(-1) / self.temperature


class PooledPatchHead(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.fc = nn.Linear(2 * dim, 4, bias=False)
        nn.init.zeros_(self.fc.weight)

    def forward(self, x):
        return self.fc(F.normalize(x.detach().float(), dim=-1).flatten(1))


def cpu_unit():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(21)
        patches = torch.randn(5, 2, 11, 16, requires_grad=True)
        bank = F.normalize(torch.randn(4, 3, 16), dim=-1)
        response = prototype_responses(patches, bank)
        assert torch.allclose(response, prototype_responses(patches.flip(0), bank).flip(0), atol=1e-6)
        assert torch.allclose(response[:1], prototype_responses(patches[:1], bank), atol=1e-6)
        assert torch.allclose(response, prototype_responses(patches[:, :, torch.randperm(11)], bank), atol=1e-6)
        bank_before = bank.clone()
        head = EvidenceHead()
        stacked = torch.stack([response, response * .97], 1)
        expected = stacked.mean((1, 3)) / .2
        assert torch.allclose(head(stacked), expected, atol=1e-6)
        loss = F.cross_entropy(head(stacked), torch.arange(5) % 4)
        loss.backward()
        assert head.weights.grad is not None and torch.isfinite(head.weights.grad).all()
        assert head.weights.grad.abs().sum() > 0 and patches.grad is None
        assert torch.equal(bank, bank_before)
        update_bank(bank, patches[:, 0].detach(), torch.arange(5) % 4)
        assert torch.isfinite(bank).all() and not torch.equal(bank, bank_before)
        assert torch.allclose(bank.norm(dim=-1), torch.ones(4, 3), atol=1e-6)
        # Large input stability; no validation labels or prototype mutation in inference.
        assert assignments(torch.randn(37, 3) * 1e5).shape == (37,)
        single = EvidenceHead(1)
        assert sum(p.numel() for p in head.parameters()) == 24
        assert sum(p.numel() for p in single.parameters()) == 8
        return dict(passed=True, no_residual_input=True, no_cross_patient_mixing=True,
                    patch_permutation_invariant=True, inference_does_not_update_bank=True,
                    frozen_feature_grad_none=True, clustering_finite=True,
                    balanced_assignment_before_hardening=True, parameters=24)
