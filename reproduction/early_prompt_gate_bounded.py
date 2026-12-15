"""Bounded residual INT gate candidate, preserving original EI prompt amplitude.

This fixes the ability to suppress the INT to zero. Performance is unvalidated.
The fixed +/-20% range is an engineering choice, not fitted on validation data.
"""
import math
import torch
from torch.nn import functional as F

from reproduction.early_prompt_gate import PairPromptGate, attach_prompt_gates as legacy_attach


class BoundedPairPromptGate(PairPromptGate):
    residual_scale = 0.2

    def gain(self, target, source):
        assert target.shape == source.shape and source.shape[-2:] == (1, self.dim)
        a = F.layer_norm(target.float(), (self.dim,))
        b = F.layer_norm(source.float(), (self.dim,))
        # Prevent feature length (~sqrt(1536)) from multiplying the logit scale.
        features = torch.cat([a, b], dim=-1) / math.sqrt(2 * self.dim)
        with torch.autocast(target.device.type, enabled=False):
            return 1. + self.residual_scale * torch.tanh(self.linear(features))


def attach_prompt_gates(model):
    # Legacy hooks look gates up by ModuleDict key at runtime. Replace the
    # zero-initialized modules before an optimizer is constructed; preserve
    # parameter names, count and global RNG state. No legacy source is edited.
    legacy_attach(model)
    for key in list(model.int_gates.keys()):
        model.int_gates[key] = BoundedPairPromptGate(model.proj_dim)
    return model


def gated_build_model(model_name, training_params, training, dataset_type, run_num):
    from nets import build_model
    from nets.processor import ProcessorEI
    proc = build_model(model_name, training_params, False, dataset_type, run_num)
    return ProcessorEI(attach_prompt_gates(proc.model), training_params, training)


def unit():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        rng = torch.get_rng_state().clone()
        gate = BoundedPairPromptGate(8)
        assert torch.equal(rng, torch.get_rng_state())
        source = torch.randn(4, 1, 8, requires_grad=True)
        target = torch.randn(4, 1, 8, requires_grad=True)
        prompt = torch.randn(4, 1, 8, requires_grad=True)
        out = gate(prompt, target, source)
        assert torch.equal(out, prompt)
        out.square().sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in gate.parameters())
        with torch.no_grad():
            gate.linear.weight.copy_(torch.linspace(-.2, .3, 16).reshape(1, 16))
        source.grad = target.grad = prompt.grad = None
        gate(prompt, target, source).square().sum().backward()
        assert source.grad is not None and target.grad is not None
        assert source.grad.norm() > 0 and target.grad.norm() > 0
        assert torch.isfinite(source.grad).all() and torch.isfinite(target.grad).all()
        with torch.no_grad():
            for bias in [-100., -20., 0., 20., 100.]:
                gate.linear.bias.fill_(bias)
                g = gate.gain(target, source)
                assert torch.isfinite(g).all() and (g >= .8 - 1e-7).all() and (g <= 1.2 + 1e-7).all()
        return {'passed': True, 'identity_exact': True, 'rng_preserved': True,
                'gate_gradients_finite_nonzero_at_identity': True,
                'source_target_graph_connected_away_from_identity': True,
                'all_tested_extreme_biases_bounded_0_8_to_1_2': True,
                'saturated_tanh_gradient_not_claimed_nonzero': True,
                'fixed_residual_scale_not_validation_tuned': .2,
                'new_parameters_dim768_both_directions': 3074}
