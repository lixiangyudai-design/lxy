"""Frozen EI+MSRA readout plus a small nonzero DeMo logit correction."""
import math
import torch
from torch import nn
from reproduction.demo_bimodal_interface_20261021.bimodal_demo import BimodalDeMo

CLASS_ORDER = ('no_amd', 'dry_amd', 'pcv', 'wet_amd')

class ResidualDeMo(nn.Module):
    def __init__(self, alpha=0.1):
        super().__init__()
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError('Use a fixed positive finite alpha; zero blocks initial branch gradients')
        self.demo = BimodalDeMo()
        self.register_buffer('alpha', torch.tensor(float(alpha), dtype=torch.float32))

    def forward(self, tokens, ei_logits):
        if tokens.ndim != 4 or tokens.shape[1:] != (2, 1025, 768):
            raise ValueError('Expected paired CFP/OCT tokens B,2,1025,768')
        if ei_logits.shape != (len(tokens), 4):
            raise ValueError('EI logits must have shape B,4')
        if tokens.is_inference() or ei_logits.is_inference():
            raise ValueError('Materialize/clone cached tensors outside inference_mode before training')
        x = tokens.detach()
        delta_logits = self.demo(x[:,0,1:], x[:,1,1:], x[:,0,0], x[:,1,0])
        # FP32 addition preserves tiny corrections instead of rounding them away in BF16.
        final_logits = ei_logits.detach().float() + self.alpha * delta_logits.float()
        return {'ei_logits': ei_logits.detach(), 'delta_logits': delta_logits,
                'final_logits': final_logits}

class FrozenEIReadout(nn.Module):
    """Exact existing two-linear-head/router arithmetic on cached final CLS tokens.

    No MSRA is attached here: cached CLS already includes its contribution.
    Load only these small tensors from the accepted full checkpoint on the server.
    """
    def __init__(self, full_state):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.fc = nn.ModuleList([nn.Linear(768,4), nn.Linear(768,4)])
            self.route = nn.Linear(1536,2)
        for i in range(2):
            self.fc[i].load_state_dict({k:full_state[f'second_backbones.{i}.fc.{k}'] for k in ['weight','bias']})
        self.route.load_state_dict({k:full_state[f'route.{k}'] for k in ['weight','bias']})
        self.requires_grad_(False); self.eval()

    def forward(self, tokens):
        cls = tokens[:,:,0,:]
        scores = torch.stack([self.fc[i](cls[:,i]) for i in range(2)], dim=1)
        weights = self.route(torch.cat([cls[:,0],cls[:,1]],dim=1).detach()).softmax(dim=1)
        return (scores.detach()*weights.unsqueeze(-1)).sum(dim=1)

class LiveFrozenEIResidualDeMo(nn.Module):
    """Optional live integration; base already loaded with MSRA exactly once."""
    def __init__(self, base, residual):
        super().__init__()
        if not hasattr(base,'smsa_adapters'):
            raise ValueError('Load the accepted EI+MSRA before wrapping; do not attach twice')
        self.base = base.requires_grad_(False).eval()
        self.residual = residual

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, images):
        from reproduction.demo_bimodal_interface_20261021.ei_feature_tap import EIFeatureTap
        self.base.eval()
        batch = next(iter(images.values())).shape[0]
        with EIFeatureTap(self.base,batch) as tap:
            with torch.no_grad():
                original = self.base(images)
            f = tap.materialize()
        tokens = torch.stack([torch.cat([f[k]['cls'].unsqueeze(1),f[k]['patches']],dim=1) for k in ['0','1']],dim=1)
        return self.residual(tokens, original[0])
