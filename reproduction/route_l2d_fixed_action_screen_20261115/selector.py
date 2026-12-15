"""Adapted fixed-action selector, not original K+J L2D or an EI route module."""
import torch
from torch import nn

class FixedActionSelector(nn.Module):
    def __init__(self):
        super().__init__()
        self.decision = nn.Linear(8, 1)
        nn.init.zeros_(self.decision.weight)
        nn.init.zeros_(self.decision.bias)

    def forward(self, x):
        return self.decision(x).squeeze(-1)

    @staticmethod
    def choose(scores, keep_logits, adopt_logits):
        # Fixed zero boundary, ties retain. No probability interpolation.
        action = scores > 0
        return torch.where(action[:, None], adopt_logits, keep_logits), action
