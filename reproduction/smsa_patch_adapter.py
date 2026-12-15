"""Single SMSA patch residual adapter for EI; no INT scaling or backbone replacement.

SMSA follows SCSA (Neurocomputing 2025), HZAI-ZJNU/SCSA.
Archive source: module_zip_audit_20261019/sources/other/193__144*.py.
Only reviewed SMSA arithmetic is used; this is not the full SCSA module.
"""
import math
import types
import torch
from torch import nn
from torch.nn import functional as F


class SMSA(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        assert dim % 4 == 0
        self.group_chans = dim // 4
        self.local_dwc = nn.Conv1d(self.group_chans, self.group_chans, 3, padding=1, groups=self.group_chans)
        self.global_dwc_s = nn.Conv1d(self.group_chans, self.group_chans, 5, padding=2, groups=self.group_chans)
        self.global_dwc_m = nn.Conv1d(self.group_chans, self.group_chans, 7, padding=3, groups=self.group_chans)
        self.global_dwc_l = nn.Conv1d(self.group_chans, self.group_chans, 9, padding=4, groups=self.group_chans)
        self.norm_h = nn.GroupNorm(4, dim)
        self.norm_w = nn.GroupNorm(4, dim)

    def axis_weights(self, z, norm):
        a, b, c, d = z.split(self.group_chans, dim=1)
        return norm(torch.cat([self.local_dwc(a), self.global_dwc_s(b),
                               self.global_dwc_m(c), self.global_dwc_l(d)], dim=1)).sigmoid()

    def forward(self, x):
        h = self.axis_weights(x.mean(dim=3), self.norm_h).unsqueeze(-1)
        w = self.axis_weights(x.mean(dim=2), self.norm_w).unsqueeze(-2)
        return x * h * w


class PatchSMSAAdapter(nn.Module):
    def __init__(self, dim=768, hidden=64):
        super().__init__()
        # Independent reproducible initialization without shifting EI/global RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(20261019)
            self.down = nn.Linear(dim, hidden, bias=False)
            self.smsa = SMSA(hidden)
            self.up = nn.Linear(hidden, dim, bias=False)
            nn.init.zeros_(self.up.weight)
        self.dim = dim

    def forward(self, tokens):
        b, n, c = tokens.shape
        side = math.isqrt(n)
        assert c == self.dim and side * side == n, (tokens.shape, self.dim)
        z = self.down(F.layer_norm(tokens, (self.dim,), eps=1e-6))
        z = z.transpose(1, 2).reshape(b, -1, side, side)
        z = self.smsa(z).flatten(2).transpose(1, 2)
        delta = self.up(z).to(tokens.dtype)
        return tokens + delta


def attach_smsa_adapters(model):
    assert not hasattr(model, 'smsa_adapters')
    model.smsa_adapters = nn.ModuleDict({str(k): PatchSMSAAdapter(model.proj_dim)
                                       for k in model.second_backbones})
    model._smsa_enabled = True
    model._smsa_capture = False
    model._smsa_layout = {}

    def forward_blocks(self, x, backbone, backbone_name, prompt):
        assert backbone_name in ['dinov2_s', 'dinov2_b', 'dinov2_l', 'dinov2_g']
        keys = [k for k in self.second_backbones if self.second_backbones[k].backbone is backbone]
        assert len(keys) == 1, keys
        key = keys[0]
        prefix = 1 + int(getattr(backbone, 'num_register_tokens', 0))
        original_length = x.shape[2]
        patch_count = original_length - prefix
        assert patch_count == 1024, (original_length, prefix, patch_count)
        x = torch.cat([x, prompt], dim=2)
        b, images, length, dim = x.shape
        x = x.reshape(b * images, length, dim)
        for i, block in enumerate(backbone.blocks):
            if i == len(backbone.blocks) - 1 and self._smsa_enabled:
                patch = self.smsa_adapters[key](x[:, prefix:original_length])
                x = torch.cat([x[:, :prefix], patch, x[:, original_length:]], dim=1)
                if self._smsa_capture:
                    self._smsa_layout[key] = {'prefix_tokens': prefix, 'patch_tokens': patch_count,
                                              'prompt_tokens': prompt.shape[2], 'before_block': i,
                                              'num_blocks': len(backbone.blocks)}
            x = block(x)
        return x.reshape(b, images, length, dim)

    model.forward_blocks = types.MethodType(forward_blocks, model)
    return model


def adapter_build_model(model_name, training_params, training, dataset_type, run_num):
    from nets import build_model
    from nets.processor import ProcessorEI
    proc = build_model(model_name, training_params, False, dataset_type, run_num)
    return ProcessorEI(attach_smsa_adapters(proc.model), training_params, training)


def unit():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        rng = torch.get_rng_state().clone()
        model = PatchSMSAAdapter()
        assert torch.equal(rng, torch.get_rng_state())
        x = torch.randn(2, 1024, 768, requires_grad=True)
        target = torch.randn_like(x)
        opt = torch.optim.SGD(model.parameters(), lr=.01)
        assert torch.equal(model(x), x)
        norms = []
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            loss = (model(x) - target).square().mean()
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            grads = {k: float(p.grad.norm()) for k, p in model.named_parameters()}
            assert grads['up.weight'] > 0
            if step == 1:
                assert grads['down.weight'] > 0
                assert sum(v for k, v in grads.items() if k.startswith('smsa.')) > 0
            norms.append(grads)
            opt.step()
        return {'passed': True, 'identity_exact': True, 'rng_preserved': True,
                'first_step_zero_inner_grad_expected_due_to_zero_up': True,
                'second_step_inner_grad_connected': True, 'gradient_norms': norms,
                'parameters_per_modality': sum(p.numel() for p in model.parameters()),
                'parameters_both_modalities': 2 * sum(p.numel() for p in model.parameters())}
