"""Identity-initialized, pair-conditioned INT amplitude gate for EI.

No upstream source edits. The two modalities remain present at train and eval.
Gates are installed before the optimizer is constructed.
"""
import torch
from torch import nn
from torch.nn import functional as F


class PairPromptGate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        # Module creation must not change the original seed's RNG trajectory.
        with torch.random.fork_rng(devices=[]):
            self.linear = nn.Linear(2 * dim, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def gain(self, target, source):
        assert target.shape == source.shape and source.shape[-2:] == (1, self.dim)
        a = F.layer_norm(target.float(), (self.dim,))
        b = F.layer_norm(source.float(), (self.dim,))
        # Keep tiny gate arithmetic FP32 even when encoders use BF16.
        with torch.autocast(target.device.type, enabled=False):
            return 2 * torch.sigmoid(self.linear(torch.cat([a, b], dim=-1)))

    def forward(self, prompt, target, source):
        assert prompt.shape == target.shape
        # Original DINO image tokens are FP32 at concatenation. Retain FP32 gain
        # here so small updates around one are not rounded away in BF16.
        return prompt.float() * self.gain(target, source)


def attach_prompt_gates(model):
    assert not hasattr(model, 'int_gates')
    dim = model.proj_dim
    keys = list(model.projs_cls.keys())
    assert set(keys) == {'0_1', '1_0'}
    model.int_gates = nn.ModuleDict({key: PairPromptGate(dim) for key in keys})
    model._int_gate_enabled = True
    model._int_gate_features = {}
    handles = []

    def clear_before(module, args):
        module._int_gate_features.clear()

    def clear_after(module, args, output):
        module._int_gate_features.clear()

    handles.append(model.register_forward_pre_hook(clear_before))
    for modality, backbone in model.first_backbones.items():
        def capture(module, args, output, modality=modality):
            assert isinstance(output, tuple) and len(output) == 2
            # Do not detach: prompt gates receive the same auxiliary-feature graph.
            model._int_gate_features[modality] = output[1][:, :1]
        handles.append(backbone.register_forward_hook(capture))
    for key, projector in model.projs_cls.items():
        target, source = key.split('_')
        def apply_gate(module, args, output, key=key, target=target, source=source):
            if not model._int_gate_enabled:
                return output
            return model.int_gates[key](output, model._int_gate_features[target],
                                       model._int_gate_features[source])
        handles.append(projector.register_forward_hook(apply_gate))
    handles.append(model.register_forward_hook(clear_after))
    model._int_gate_handles = handles
    return model


def gated_build_model(model_name, training_params, training, dataset_type, run_num):
    from nets import build_model
    from nets.processor import ProcessorEI
    original = build_model(model_name, training_params, False, dataset_type, run_num)
    model = attach_prompt_gates(original.model)
    return ProcessorEI(model, training_params, training)


def unit():
    torch.manual_seed(13)
    old_rng = torch.get_rng_state().clone()
    gate = PairPromptGate(8)
    assert torch.equal(torch.get_rng_state(), old_rng)
    source = torch.randn(4, 1, 8, requires_grad=True)
    target = torch.randn(4, 1, 8, requires_grad=True)
    prompt = torch.randn(4, 1, 8, requires_grad=True)
    out = gate(prompt, target, source)
    assert torch.equal(prompt, out) and torch.equal(gate.gain(target, source), torch.ones(4, 1, 1))
    out.square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in gate.parameters())
    # Zero feature gradients at identity are mathematically expected, not detach.
    assert source.grad is not None and target.grad is not None
    with torch.no_grad():
        gate.linear.weight.copy_(torch.linspace(-.2, .3, 16).reshape(1, 16))
    source.grad = target.grad = prompt.grad = None
    gate(prompt, target, source).sum().backward()
    assert source.grad is not None and target.grad is not None
    assert torch.isfinite(source.grad).all() and torch.isfinite(target.grad).all()
    assert source.grad.norm() > 0 and target.grad.norm() > 0
    return {'passed': True, 'shapes': {'source': list(source.shape), 'prompt': list(out.shape),
                                     'gain': [4, 1, 1]}, 'identity_exact': True,
            'gate_gradients_finite_nonzero': True, 'feature_graph_connected': True,
            'rng_preserved': True, 'new_parameters_dim768_both_directions': 3074}
