"""Independent CWA-style OCT patch adapter with exact identity initialization."""
import torch
from torch import nn
from torch.nn import functional as F


def structural_guide(images):
    if images.ndim != 4 or images.shape[1:] != (3, 448, 448):
        raise ValueError(f'Unexpected preprocessed OCT shape {tuple(images.shape)}')
    gray = images.float().mean(dim=1, keepdim=True)
    horizontal = F.pad(gray.diff(dim=-1).abs(), (0, 1, 0, 0))
    vertical = F.pad(gray.diff(dim=-2).abs(), (0, 0, 0, 1))
    return F.avg_pool2d(torch.cat((horizontal, vertical), dim=1), 14, 14)


class GuidedGate(nn.Module):
    def __init__(self, shifted):
        super().__init__()
        self.shifted = shifted
        self.depthwise = nn.Conv2d(2, 2, 7, padding=3, groups=2, bias=False)
        self.project = nn.Conv2d(2, 768, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, tokens, guide):
        assert tokens.shape[1:] == (1030, 768) and guide.shape == (len(tokens), 2, 32, 32)
        with torch.autocast(tokens.device.type, enabled=False):
            if self.shifted:
                guide = guide.roll((16, 16), dims=(-2, -1))
            gain = (2.0 * self.project(self.depthwise(guide)).sigmoid()).flatten(2).transpose(1, 2)
            patch = (tokens[:, 5:1029].float() * gain).to(tokens.dtype)
        return torch.cat((tokens[:, :5], patch, tokens[:, 1029:]), dim=1)
