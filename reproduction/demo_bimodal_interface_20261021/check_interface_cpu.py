"""Synthetic CPU audit. Does NOT load medical data or any model checkpoint."""
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import time
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from bimodal_demo import BimodalDeMo
from ei_feature_tap import EIFeatureTap

P = Path(__file__).resolve().parent
PROJECT = P.parents[1]
torch.set_num_threads(2)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def hash_state(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def freeze_snapshot(value):
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, dict):
        return {k: freeze_snapshot(v) for k, v in value.items()}
    return tuple(freeze_snapshot(v) for v in value)


def exact(a, b):
    if torch.is_tensor(a):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(exact(a[k], b[k]) for k in a)
    return len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b))


class MockBlock(nn.Module):
    """Cheap token mixer to audit wiring, explicitly NOT DINO attention."""
    def __init__(self, dim):
        super().__init__()
        self.scale = nn.Parameter(torch.full((dim,), .01))

    def forward(self, x):
        return x+self.scale*x.mean(1, keepdim=True).tanh()


class MockBackbone(nn.Module):
    def __init__(self, dim=768, registers=4):
        super().__init__()
        self.num_register_tokens = registers
        self.proj = nn.Linear(3, dim)
        self.register = nn.Parameter(torch.zeros(1, registers, dim))
        self.blocks = nn.ModuleList([MockBlock(dim), MockBlock(dim)])
        self.norm = nn.LayerNorm(dim)

    def prepare_tokens_with_masks(self, x):
        patches = F.avg_pool2d(x, 14, 14).flatten(2).transpose(1, 2)
        patches = self.proj(patches)
        return torch.cat([patches.mean(1, keepdim=True), self.register.expand(x.shape[0], -1, -1), patches], dim=1)

    def forward_features(self, x):
        x = self.prepare_tokens_with_masks(x)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return {'x_norm_clstoken': x[:, 0],
                'x_norm_regtokens': x[:, 1:1+self.num_register_tokens],
                'x_norm_patchtokens': x[:, 1+self.num_register_tokens:]}


class MockWithFC(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = MockBackbone()
        self.fc = nn.Linear(768, 4)


def sentinel_layout_probe(registers, images):
    b, n, d = 2, 1024, 768
    mods = nn.ModuleDict()
    for k in ['0', '1']:
        wrapper = nn.Module()
        backbone = nn.Module(); backbone.num_register_tokens = registers; backbone.norm = nn.Identity()
        wrapper.backbone = backbone; mods[k] = wrapper
    mock = SimpleNamespace(second_backbones=mods)
    length = 1+registers+n+1
    with EIFeatureTap(mock, b, images) as tap:
        with torch.inference_mode():
            for k in ['0', '1']:
                raw = torch.zeros(b*images, length, d)
                raw[:, 0] = 11
                raw[:, 1:1+registers] = -999
                for im in range(images):
                    raw[im::images, 1+registers:1+registers+n] = 2+im
                raw[:, -1] = 777
                mods[k].backbone.norm(raw)
        features = tap.materialize()
        for k in ['0', '1']:
            assert torch.all(features[k]['cls'] == 11)
            assert torch.all(features[k]['patches'] == 2+(images-1)/2)
            assert not features[k]['patches'].is_inference()
    assert all(not v.backbone.norm._forward_hooks for v in mods.values())
    return {'registers': registers, 'images': images, 'patches': 1024,
            'sentinels_excluded': True, 'image_mean_matches_EI': True, 'normal_training_inputs': True}


def main():
    if (P/'cpu_interface_checks.json').exists():
        raise RuntimeError('Keep completed receipt instead of silently rerunning')
    started = time.perf_counter()
    rng = torch.get_rng_state().clone()
    model = BimodalDeMo()
    assert torch.equal(rng, torch.get_rng_state())
    initial_hash = hash_state(model)
    twin = BimodalDeMo()
    assert hash_state(twin) == initial_hash and torch.equal(rng, torch.get_rng_state())
    different = BimodalDeMo(seed=20261022)
    assert hash_state(different) != initial_hash
    sizes = {}
    for dim in [64, 128, 768]:
        candidate = BimodalDeMo(dim=dim, heads=dim//64)
        sizes[str(dim)] = candidate.parameter_breakdown()
    assert sizes['64']['total']['total'] == sum(p.numel() for p in model.parameters())
    initialization = {'caller_CPU_RNG_preserved': True, 'same_seed_state_hash_equal': True,
                      'different_seed_state_hash_differs': True, 'initial_state_sha256': initial_hash,
                      'classifier_weight_std': float(model.classifier.weight.detach().std()),
                      'classifier_nonzero': bool(model.classifier.weight.detach().count_nonzero()),
                      'head_is_identity_to_EI': False, 'queries_std': {
                          k: float(v.detach().std()) for k, v in model.queries.items()}}
    # Check correspondence to the original HDM subset outputs without EI adaptation projections.
    original_path = PROJECT/'reproduction/cross_domain_module_search_20261021/DeMo/modeling/moe/AttnMOE.py'
    original = load(original_path, 'original_demo_cpu_check')
    original_core = original.GeneralFusion(64, 7, 1, dropout=0., cfg=SimpleNamespace(MODEL=SimpleNamespace(HDM=True, ATM=False)))
    two = BimodalDeMo(input_dim=64, project_inputs=False, dropout=0.).eval()
    with torch.no_grad():
        for dst, src in [('cfp', 'r'), ('oct', 'n'), ('joint', 'rn')]:
            two.queries[dst].copy_(getattr(original_core, src+'_token'))
            two.attentions[dst].load_state_dict(getattr(original_core, src).state_dict())
        p = [torch.randn(2, 7, 64) for _ in range(3)]; c = [torch.randn(2, 64) for _ in range(3)]
        orig = original_core.forward_HDM(*p, *c)
        adapted = two.hdm(p[0], p[1], c[0], c[1])
        equivalence = {}
        for name, a, b in zip(['CFP', 'OCT', 'joint'], adapted, [orig[0], orig[1], orig[3]]):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
            equivalence[name] = float((a-b).abs().max())
        perm = torch.randperm(7)
        reordered = two.hdm(p[0][:, perm], p[1][:, perm.flip(0)], c[0], c[1])
        for a, b in zip(adapted, reordered):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    model.eval()
    forward_checks = []
    for batch in [1, 2, 8]:
        patches = [torch.randn(batch, 1024, 768) for _ in range(2)]
        cls = [torch.randn(batch, 768) for _ in range(2)]
        t0 = time.perf_counter()
        with torch.no_grad():
            logits, info = model(*patches, *cls, return_details=True)
        assert logits.shape == (batch, 4) and torch.isfinite(logits).all()
        torch.testing.assert_close(info['gates'].sum(-1), torch.ones(batch, 1), atol=1e-6, rtol=1e-6)
        forward_checks.append({'batch': batch, 'patch_shape_each': list(patches[0].shape),
                               'group_shape': list(info['groups'].shape), 'gate_shape': list(info['gates'].shape),
                               'feature_shape': list(info['features'].shape), 'logits_shape': list(logits.shape),
                               'finite': True, 'seconds_CPU': time.perf_counter()-t0})
    model.train()
    try:
        model(torch.randn(1, 1024, 768), torch.randn(1, 1024, 768), torch.randn(1, 768), torch.randn(1, 768))
    except ValueError as exc:
        bn1 = str(exc)
    else:
        raise AssertionError('Original BN train B1 limitation unexpectedly absent')
    assert 'more than 1' in bn1
    # One synthetic optimizer update is a connectivity check, not a training run.
    model = BimodalDeMo().train()
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.001, momentum=.9)
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert trainable == {id(p) for g in optimizer.param_groups for p in g['params']}
    before = hash_state(model)
    x = [torch.randn(8, 1024, 768, requires_grad=True) for _ in range(2)]
    cls = [torch.randn(8, 768, requires_grad=True) for _ in range(2)]
    logits = model(*x, *cls)
    loss = F.cross_entropy(logits, torch.arange(8)%4)
    loss.backward()
    norms = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
            norms[name] = float(parameter.grad.norm())
    assert all(v > 0 for v in norms.values()), [k for k, v in norms.items() if v == 0]
    assert all(t.grad is not None and torch.isfinite(t.grad).all() and t.grad.norm() > 0 for t in x+cls)
    optimizer.step()
    assert hash_state(model) != before
    gradient = {'synthetic_batch': 8, 'synthetic_CE': float(loss.detach()),
                'new_trainable_tensors': len(norms), 'all_gradients_present_finite_nonzero': True,
                'patch_and_CLS_input_gradients_nonzero': True, 'optimizer_coverage_exact': True,
                'single_synthetic_update_changes_new_state': True, 'gradient_norms': norms}
    # Use the real project EIFusion.forward and attach_smsa_adapters, with mock encoders.
    ei = load(PROJECT/'nets/ei_fusion.py', 'ei_real_forward_for_mock')
    base = load(PROJECT/'nets/base_net.py', 'ei_real_base_for_mock')
    smsa = load(PROJECT/'reproduction/smsa_patch_adapter.py', 'smsa_real_attach_for_mock')
    first = {k: base.BaseNetWithFC(MockBackbone(), 768, 4, 'dinov2_b') for k in ['0', '1']}
    second = {k: MockWithFC() for k in ['0', '1']}
    mock_ei = ei.EIFusion(4, 768, {'0': 'dinov2_b', '1': 'dinov2_b'}, first, second, route_sup='ce')
    smsa.attach_smsa_adapters(mock_ei)
    mock_ei._smsa_capture = True
    mock_ei.requires_grad_(False).eval()
    base_hash = hash_state(mock_ei)
    xs = {m: torch.randn(2, 1, 3, 448, 448) for m in [0, 1]}
    with torch.inference_mode():
        original_outputs = freeze_snapshot(mock_ei(xs))
    hooks_before = {k: len(mock_ei.second_backbones[k].backbone.norm._forward_hooks) for k in ['0', '1']}
    head = BimodalDeMo().train()
    with EIFeatureTap(mock_ei, batch_size=2) as tap:
        with torch.inference_mode():
            tapped_outputs = freeze_snapshot(mock_ei(xs))
        features = tap.materialize()
        for k in ['0', '1']:
            assert features[k]['patches'].shape == (2, 1024, 768)
            assert not features[k]['patches'].is_inference() and not features[k]['patches'].requires_grad
        predicted = head(features['0']['patches'], features['1']['patches'], features['0']['cls'], features['1']['cls'])
        F.cross_entropy(predicted, torch.tensor([0, 2])).backward()
        assert all(p.grad is None for p in mock_ei.parameters())
    assert exact(original_outputs, tapped_outputs)
    assert base_hash == hash_state(mock_ei)
    assert hooks_before == {k: len(mock_ei.second_backbones[k].backbone.norm._forward_hooks) for k in ['0', '1']}
    assert mock_ei._smsa_layout['0']['prefix_tokens'] == 5 and mock_ei._smsa_layout['0']['patch_tokens'] == 1024
    integration = {'scope': 'Real EI.forward and MSRA hook; synthetic mock encoders, NOT real DINO/checkpoint',
                   'original_outputs_exact_with_tap': True, 'original_parameters_and_buffers_unchanged': True,
                   'base_gradients_None': True, 'normal_tensor_conversion_from_inference_mode': True,
                   'tap_hooks_removed': True, 'layout': mock_ei._smsa_layout,
                   'candidate_vs_mock_EI_max_logit_difference': float((predicted.detach()-original_outputs[0]).abs().max()),
                   'candidate_is_not_initially_identity': not torch.equal(predicted.detach(), original_outputs[0])}
    layouts = [sentinel_layout_probe(registers, images) for registers, images in [(0, 1), (4, 1), (4, 2)]]
    # BF16 is checked on CPU autocast only; no GPU memory/speed claim.
    bf_head = BimodalDeMo().train()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        bf_logits = bf_head(torch.randn(2, 1024, 768), torch.randn(2, 1024, 768), torch.randn(2, 768), torch.randn(2, 768))
        bf_loss = F.cross_entropy(bf_logits, torch.tensor([0, 2]))
    bf_loss.backward()
    assert torch.isfinite(bf_logits).all() and all(p.grad is not None and torch.isfinite(p.grad).all() for p in bf_head.parameters() if p.requires_grad)
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in [
        original_path, PROJECT/'nets/ei_fusion.py', PROJECT/'nets/base_net.py', PROJECT/'reproduction/smsa_patch_adapter.py',
        P/'protocol.json', P/'bimodal_demo.py', P/'ei_feature_tap.py', P/'check_interface_cpu.py']}
    result = {'state': 'passed_synthetic_CPU_engineering_checks',
              'finished_at': datetime.datetime.now().astimezone().isoformat(),
              'seconds': time.perf_counter()-started, 'no_training_run': True,
              'no_real_image_or_checkpoint_inference': True, 'no_GPU_or_Test': True,
              'initialization': initialization, 'parameter_breakdown': sizes,
              'HDM_source_subset_max_error': equivalence, 'shared_pool_patch_order_invariance': True,
              'forward_shapes': forward_checks, 'B1_training_error_expected': bn1,
              'gradients': gradient, 'EI_MSRA_mock_integration': integration,
              'sentinel_layout_checks': layouts, 'CPU_BF16_forward_backward_finite': True,
              'sha256': hashes,
              'not_verified': ['Real accepted EI+MSRA checkpoint compatibility', 'Real four-case gradients',
                               'GPU activation memory/throughput', 'Training efficacy or generalization',
                               'Identity initialization, which this new-head architecture does not provide']}
    with (P/'cpu_interface_checks.json').open('x', encoding='utf8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: result[k] for k in ['state', 'finished_at', 'seconds', 'initialization',
                     'parameter_breakdown', 'HDM_source_subset_max_error', 'EI_MSRA_mock_integration', 'CPU_BF16_forward_backward_finite']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
