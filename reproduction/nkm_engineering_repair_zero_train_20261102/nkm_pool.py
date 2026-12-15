"""Isolated NKM engineering adaptation; not imported by the original EI code.

Based on MLP/RevNetBlock/RevNet/NKM in the author QUANNs repository,
commit 083871344ba9fadd4fdb2d73714ec70b63d65b04, utils/modelutils.py:6-101.
This is an attributed adaptation, not an exact reproduction or novel method.

Changes: persistent split masks; ignore padding before applying psi and average
only valid instances; exact singleton bypass; identity initialization of psi.
No attention, output residual branch, classifier, loss or optimizer is added.
"""
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, half_dim, hidden_dim):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(half_dim, hidden_dim), nn.ReLU(),
                                    nn.Linear(hidden_dim, half_dim))
        # Random first layer preserves nonlinear basis functions and allows
        # nonzero final-weight gradients at identity initialization for K>1.
        nn.init.zeros_(self.layers[2].weight)
        nn.init.zeros_(self.layers[2].bias)

    def forward(self, x):
        return self.layers(x)


class RevNetBlock(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        mask = torch.zeros(input_dim, dtype=torch.bool)
        mask[torch.randperm(input_dim)[:input_dim // 2]] = True
        self.register_buffer('mask', mask, persistent=True)
        self.F = MLP(input_dim // 2, hidden_dim)
        self.G = MLP(input_dim // 2, hidden_dim)

    def forward(self, x):
        x1, x2 = x[..., self.mask], x[..., ~self.mask]
        y1 = x1 + self.F(x2)
        y2 = x2 + self.G(y1)
        y = torch.empty_like(x)
        y[..., self.mask], y[..., ~self.mask] = y1, y2
        return y

    def inverse(self, y):
        y1, y2 = y[..., self.mask], y[..., ~self.mask]
        x2 = y2 - self.G(y1)
        x1 = y1 - self.F(x2)
        x = torch.empty_like(y)
        x[..., self.mask], x[..., ~self.mask] = x1, x2
        return x


class RevNet(nn.Module):
    def __init__(self, input_dim, num_blocks, hidden_dim):
        super().__init__()
        self.blocks = nn.ModuleList([RevNetBlock(input_dim, hidden_dim)
                                     for _ in range(num_blocks)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x

    def inverse(self, x):
        for block in reversed(self.blocks):
            x = block.inverse(x)
        return x


class RepairedNKM(nn.Module):
    def __init__(self, input_dim=768, num_blocks=2, hidden_dim=128, seed=0):
        super().__init__()
        if input_dim <= 0 or input_dim % 2:
            raise ValueError('input_dim must be positive and even')
        if num_blocks < 1 or hidden_dim < 1:
            raise ValueError('num_blocks and hidden_dim must be positive')
        self.input_dim = input_dim
        # Construct on CPU without altering an enclosing EI initialization RNG.
        # Seed only the CPU generator; do not touch CUDA generators.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.psi = RevNet(input_dim, num_blocks, hidden_dim)

    def forward(self, x, mask=None):
        if x.ndim != 3 or x.shape[-1] != self.input_dim:
            raise ValueError('expected [B,K,input_dim]')
        if not x.is_floating_point() or x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError('expected nonempty floating point instances')
        if mask is None:
            mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        if mask.shape != x.shape[:2] or mask.dtype != torch.bool or mask.device != x.device:
            raise ValueError('mask must be bool [B,K] on the input device')
        if not torch.all(mask.any(dim=1)):
            raise ValueError('empty instance bag is not allowed')
        outputs = []
        for record, valid in zip(x, mask):
            h = record[valid]
            if h.shape[0] == 1:
                outputs.append(h[0])  # Strict identity even after psi changes.
            else:
                outputs.append(self.psi.inverse(self.psi(h).mean(dim=0)))
        return torch.stack(outputs)
