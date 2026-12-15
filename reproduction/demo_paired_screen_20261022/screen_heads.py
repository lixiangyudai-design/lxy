"""Capacity-matched control for audited DeMo adaptation; no residual classifier."""
import torch
from torch import nn
from reproduction.demo_bimodal_interface_20261021.bimodal_demo import BimodalDeMo, QuickGELU


class PlainFusionHead(nn.Module):
    def __init__(self, seed=20261021):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.projections = nn.ModuleDict({m: nn.Sequential(
                nn.LayerNorm(768, eps=1e-6, elementwise_affine=False), nn.Linear(768, 64)) for m in ['cfp', 'oct']})
            self.mlp = nn.Sequential(nn.Linear(256, 184), QuickGELU(), nn.BatchNorm1d(184),
                                     nn.Dropout(.1), nn.Linear(184, 192), QuickGELU(), nn.BatchNorm1d(192))
            self.bottleneck = nn.BatchNorm1d(192)
            self.bottleneck.bias.requires_grad_(False)
            self.classifier = nn.Linear(192, 4, bias=False)
            nn.init.normal_(self.classifier.weight, std=.001)

    def forward(self, cfp_patches, oct_patches, cfp_cls, oct_cls):
        values = []
        for modality, patch, cls in [('cfp', cfp_patches, cfp_cls), ('oct', oct_patches, oct_cls)]:
            z = self.projections[modality](torch.cat([cls.unsqueeze(1), patch], 1))
            values += [z[:, 0], z[:, 1:].mean(1)]
        return self.classifier(self.bottleneck(self.mlp(torch.cat(values, -1))))


def heads(initial_path):
    payload = torch.load(initial_path, map_location='cpu', weights_only=True)
    assert payload['trained'] is False
    demo = BimodalDeMo(); demo.load_state_dict(payload['state_dict'], strict=True)
    plain = PlainFusionHead()
    for name in ['projections', 'bottleneck', 'classifier']:
        getattr(plain, name).load_state_dict(getattr(demo, name).state_dict(), strict=True)
    assert sum(p.numel() for p in plain.parameters()) == 183144
    assert sum(p.numel() for p in plain.parameters() if p.requires_grad) == 182952
    assert sum(p.numel() for p in demo.parameters()) == 183232
    assert sum(p.numel() for p in demo.parameters() if p.requires_grad) == 183040
    return {'plain': plain, 'demo': demo}


def arguments(tokens):
    assert tokens.ndim == 4 and tokens.shape[1:] == (2, 1025, 768), tokens.shape
    return tokens[:, 0, 1:], tokens[:, 1, 1:], tokens[:, 0, 0], tokens[:, 1, 0]
