"""Two-modality adaptation of DeMo HDM/ATMoE, isolated from existing EI code.

Source: 924973292/DeMo, commit b4f323a430b32e3a1637c3e7acb25868cb52e9cd.
Original modeling/moe/AttnMOE.py; original BN/classifier from make_model.py.
Three subset queries/experts replace seven. New modality projections make
768-dimensional EI tokens affordable at d=64. This is not full DeMo reproduction.
The output is a NEW classifier, not an identity-preserving residual branch.
"""
import math

import torch
from torch import nn


GROUPS = ('cfp', 'oct', 'joint')


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702*x)


class Expert(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim), QuickGELU(), nn.BatchNorm1d(dim))

    def forward(self, x):
        return self.net(x)


class BimodalDeMo(nn.Module):
    def __init__(self, input_dim=768, dim=64, heads=1, num_classes=4,
                 dropout=.1, project_inputs=True, seed=20261021):
        super().__init__()
        if dim < 64 or dim % 64 or heads <= 0 or dim % heads:
            raise ValueError('Use dim multiple of64 and a valid ATMoE head divisor')
        if not project_inputs and input_dim != dim:
            raise ValueError('Projection-free mode requires input_dim==dim')
        self.input_dim, self.dim, self.heads = input_dim, dim, heads
        self.project_inputs = project_inputs
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.projections = nn.ModuleDict({name: (
                nn.Sequential(nn.LayerNorm(input_dim, eps=1e-6, elementwise_affine=False),
                              nn.Linear(input_dim, dim)) if project_inputs else nn.Identity())
                for name in ('cfp', 'oct')})
            self.queries = nn.ParameterDict({name: nn.Parameter(torch.randn(1, 1, dim)*dim**-.5)
                                             for name in GROUPS})
            self.attentions = nn.ModuleDict({name: nn.MultiheadAttention(
                dim, num_heads=dim//64, dropout=dropout, batch_first=True) for name in GROUPS})
            self.reduce = nn.Sequential(nn.Linear(3*dim, dim), QuickGELU(), nn.BatchNorm1d(dim))
            self.gate_q = nn.Linear(dim, dim, bias=False)
            self.gate_k = nn.Linear(dim, dim, bias=False)
            self.experts = nn.ModuleList([nn.ModuleList([Expert(dim//heads) for _ in GROUPS])
                                          for _ in range(heads)])
            self.bottleneck = nn.BatchNorm1d(3*dim)
            self.bottleneck.bias.requires_grad_(False)
            self.classifier = nn.Linear(3*dim, num_classes, bias=False)
            nn.init.normal_(self.classifier.weight, std=.001)

    def _tokens(self, patches, cls, modality):
        if patches.ndim != 3 or patches.shape[-1] != self.input_dim or patches.shape[1] < 1:
            raise ValueError(f'{modality} patches must be B,N,{self.input_dim}; got{tuple(patches.shape)}')
        if cls.ndim == 3 and cls.shape[1] == 1:
            cls = cls[:, 0]
        if cls.shape != (patches.shape[0], self.input_dim):
            raise ValueError('CLS shape does not match batch/embedding dimensions')
        if cls.dtype != patches.dtype or cls.device != patches.device:
            raise ValueError('CLS and patches must have same dtype and device')
        return self.projections[modality](torch.cat([cls.unsqueeze(1), patches], dim=1))

    def hdm(self, cfp_patches, oct_patches, cfp_cls, oct_cls):
        if cfp_patches.shape[0] != oct_patches.shape[0]:
            raise ValueError('CFP/OCT batch sizes differ')
        cfp = self._tokens(cfp_patches, cfp_cls, 'cfp')
        oct = self._tokens(oct_patches, oct_cls, 'oct')
        sources = (cfp, oct, torch.cat([cfp, oct], dim=1))
        groups = []
        for name, source in zip(GROUPS, sources):
            q = self.queries[name].expand(source.shape[0], -1, -1)
            value, _ = self.attentions[name](q, source, source)
            groups.append(value.squeeze(1))  # Preserve B=1 dimension.
        return tuple(groups)

    def atmoe(self, groups):
        b = groups[0].shape[0]
        q = self.gate_q(self.reduce(torch.cat(groups, dim=-1)))
        q = q.reshape(b, 1, self.heads, self.dim//self.heads).permute(0, 2, 1, 3)
        k = self.gate_k(torch.stack(groups, dim=1))
        k = k.reshape(b, 3, self.heads, self.dim//self.heads).permute(0, 2, 1, 3)
        gates = ((q@k.transpose(-2, -1))*(self.dim//self.heads)**-.5).softmax(-1)
        chunks = [x.chunk(self.heads, dim=-1) for x in groups]
        per_head = []
        for h, experts in enumerate(self.experts):
            values = torch.stack([expert(chunks[i][h]) for i, expert in enumerate(experts)], dim=1)
            per_head.append(values*gates[:, h, 0, :].unsqueeze(-1))
        fused = torch.cat(per_head, dim=-1).flatten(1)
        return fused, gates[:, :, 0, :]

    def forward(self, cfp_patches, oct_patches, cfp_cls, oct_cls, return_details=False):
        groups = self.hdm(cfp_patches, oct_patches, cfp_cls, oct_cls)
        fused, gates = self.atmoe(groups)
        logits = self.classifier(self.bottleneck(fused))
        if return_details:
            return logits, {'groups': torch.stack(groups, 1), 'features': fused, 'gates': gates}
        return logits

    def parameter_breakdown(self):
        result = {}
        for name, module in self.named_children():
            result[name] = {'total': sum(p.numel() for p in module.parameters()),
                            'trainable': sum(p.numel() for p in module.parameters() if p.requires_grad)}
        result['total'] = {'total': sum(p.numel() for p in self.parameters()),
                           'trainable': sum(p.numel() for p in self.parameters() if p.requires_grad),
                           'buffer_elements': sum(b.numel() for b in self.buffers())}
        return result
