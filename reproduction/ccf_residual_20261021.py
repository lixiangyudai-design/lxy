"""Two-modal cross-mask residual, adapted from CaMN (WACV 2025).

Reference: https://github.com/brillard1/CaMN (projection/cross-mask idea only).
No batch-wise patient attention, alignment loss, AMR, text or MAE component.
The selected EI+MSRA checkpoint is immutable; only this new branch is trained.
"""
import types
from pathlib import Path
import torch
from torch import nn


class CrossMaskResidual(nn.Module):
    def __init__(self, dim=768, hidden=64, classes=4, initialization_seed=20261021):
        super().__init__()
        self.dim = dim
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(initialization_seed)
            self.norm_o = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.norm_f = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.value_o = nn.Linear(dim, hidden, bias=False)
            self.value_f = nn.Linear(dim, hidden, bias=False)
            self.mask_o = nn.Linear(dim, hidden, bias=False)
            self.mask_f = nn.Linear(dim, hidden, bias=False)
            self.head = nn.Linear(2 * hidden, classes, bias=False)
            nn.init.zeros_(self.head.weight)

    def forward(self, h_o, h_f):
        if h_o.ndim != 2 or h_o.shape != h_f.shape or h_o.shape[-1] != self.dim:
            raise ValueError('Require paired case-level CLS arrays B x dim')
        x_o, x_f = self.norm_o(h_o.detach()), self.norm_f(h_f.detach())
        v_o, v_f = self.value_o(x_o), self.value_f(x_f)
        a_o, a_f = self.mask_o(x_o).sigmoid(), self.mask_f(x_f).sigmoid()
        return self.head(torch.cat((a_o * v_f, a_f * v_o), dim=-1))


def attach_ccf(model):
    assert not hasattr(model, 'ccf')
    assert all(not p.requires_grad for p in model.parameters())
    model.ccf = CrossMaskResidual()
    model._ccf_enabled = True
    model._ccf_features = {}
    model._ccf_original_forward = model.forward
    def capture(key):
        def hook(module, args):
            feature = args[0]
            assert feature.ndim == 2 and feature.shape[1] == 768
            model._ccf_features[key] = feature.detach()
        return hook
    model._ccf_hook_handles = [model.second_backbones[k].fc.register_forward_pre_hook(capture(k))
                               for k in ['0', '1']]
    def forward(self, xs):
        self._ccf_features.clear()
        # Trainer.train() recursively sets children to train. Keep the entire fixed
        # encoder/INT/MSRA/router in eval, independently of the new branch mode.
        for name, child in self.named_children():
            if name != 'ccf':
                child.eval()
        with torch.no_grad():
            result = self._ccf_original_forward(xs)
        assert len(result) == 4 and set(self._ccf_features) == {'0', '1'}
        if not self._ccf_enabled:
            return result
        delta = self.ccf(self._ccf_features['1'], self._ccf_features['0'])
        assert delta.shape == result[0].shape
        return (result[0] + delta.to(result[0].dtype), *result[1:])
    model.forward = types.MethodType(forward, model)
    assert sum(p.numel() for p in model.ccf.parameters()) == 197120
    assert all(p.requires_grad == n.startswith('ccf.') for n, p in model.named_parameters())
    return model


def load_msra_baseline(model, reference):
    from reproduction.branch_diagnostic_20261019 import sha
    from reproduction.smsa_patch_adapter import attach_smsa_adapters
    assert sha(reference['checkpoint']) == reference['checkpoint_sha256']
    attach_smsa_adapters(model)
    state = torch.load(reference['checkpoint'], map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    model.eval()
    return model


def ccf_build_model(reference, **kw):
    from nets import build_model
    from nets.processor import ProcessorEI
    params = dict(kw, training=False)
    proc = build_model(**params)
    model = attach_ccf(load_msra_baseline(proc.model, reference))
    result = ProcessorEI(model, kw['training_params'], kw['training'])
    if kw['training']:
        for group in result.opt.optim.param_groups:
            group['params'] = [p for p in group['params'] if p.requires_grad]
        assert {id(p) for g in result.opt.optim.param_groups for p in g['params']} == {id(p) for p in model.ccf.parameters()}
    return result


def write_delta(path, model, reference, iteration):
    """Small standalone delta plus immutable base reference; never a full copy."""
    payload = {'format': 'EI_MSRA_CCF_delta_v1', 'iteration': int(iteration),
               'base_checkpoint': reference['checkpoint'],
               'base_checkpoint_sha256': reference['checkpoint_sha256'],
               'class_order': ['no_amd', 'dry_amd', 'pcv', 'wet_amd'],
               'ccf_state_dict': {k: v.detach().cpu().clone() for k, v in model.ccf.state_dict().items()}}
    torch.save(payload, Path(path))


def cpu_unit():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(113)
        rng = torch.get_rng_state().clone()
        module = CrossMaskResidual()
        assert torch.equal(rng, torch.get_rng_state())
        o, f = [torch.randn(8, 768, requires_grad=True) for _ in range(2)]
        assert torch.count_nonzero(module(o, f)) == 0
        opt = torch.optim.SGD(module.parameters(), lr=.001, momentum=.95)
        norms = []
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(module(o, f), torch.arange(8) % 4).backward()
            probe = {n: float(p.grad.norm()) for n, p in module.named_parameters()}
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
            assert probe['head.weight'] > 0
            if step:
                assert all(v > 0 for v in probe.values())
            assert o.grad is None and f.grad is None
            norms.append(probe)
            opt.step()
        with torch.no_grad():
            joined = module(o, f)
            alone = torch.cat([module(o[i:i+1], f[i:i+1]) for i in range(8)])
            assert torch.allclose(joined, alone, atol=1e-7, rtol=1e-5)
            assert torch.allclose(module(o.flip(0), f.flip(0)), joined.flip(0), atol=1e-7, rtol=1e-5)
        return {'passed': True, 'parameters': 197120, 'rng_preserved': True,
                'initial_delta_zero': True, 'no_cross_patient_mixing': True,
                'input_grad_none': True, 'gradient_norms': norms}
