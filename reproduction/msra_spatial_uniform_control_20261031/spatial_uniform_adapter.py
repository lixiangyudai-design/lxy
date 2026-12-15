"""Spatial-uniform MSRA control: identical parameter objects/initialization.

Compute the original separable H/W sigmoid attention, average each per-channel
axis map, and broadcast the product. Keeps input-dependent channel gain and all
convolution/GroupNorm parameters, removes position-specific modulation only.
"""
from reproduction.smsa_patch_adapter import SMSA

class SpatialUniformSMSA(SMSA):
    def forward(self, x):
        h = self.axis_weights(x.mean(dim=3), self.norm_h).unsqueeze(-1)
        w = self.axis_weights(x.mean(dim=2), self.norm_w).unsqueeze(-2)
        return x * h.mean(dim=2, keepdim=True) * w.mean(dim=3, keepdim=True)
