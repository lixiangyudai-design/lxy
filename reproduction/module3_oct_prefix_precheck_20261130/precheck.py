"""Only synthetic data and frozen randomly initialized blocks are used here."""
import hashlib
import json
import os
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from prefix import OCTPrefix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.environ['XFORMERS_DISABLED'] = '1'
os.environ['EI_USE_SDPA'] = '1'
sys.path.insert(0, str(ROOT / 'nets'))
from dinov2.layers.attention import MemEffAttention
from dinov2.layers.block import Block


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state(modules):
    h = hashlib.sha256()
    for module in modules:
        for key, value in module.state_dict().items():
            h.update(key.encode())
            h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def run():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    blocks = nn.ModuleList([Block(dim=768, num_heads=12, qkv_bias=True, init_values=1.0,
                                  attn_class=MemEffAttention) for _ in range(3)]).eval().requires_grad_(False)
    head = nn.Sequential(nn.LayerNorm(768, eps=1e-6), nn.Linear(768, 4)).eval().requires_grad_(False)
    modules = [blocks, head]
    frozen = state(modules)
    x = torch.randn(2, 1030, 768)
    y = torch.tensor([1, 3])

    def forward():
        features = x
        for block in blocks:
            features = block(features)
        return features, head(features[:, 0])

    with torch.no_grad():
        old_features, old_logits = forward()
    previous = OCTPrefix()
    rows = {}
    for position, index in [('earlier', 0), ('last', 2)]:
        prefix = OCTPrefix()
        prefix.load_state_dict(previous.state_dict())
        hook = blocks[index].attn.register_forward_hook(prefix.hook)
        try:
            features, logits = forward()
            assert torch.equal(features, old_features) and torch.equal(logits, old_logits)
            initial_grads = torch.autograd.grad(F.cross_entropy(logits, y), tuple(prefix.parameters()))
            assert initial_grads[0].norm() == 0 and initial_grads[1].norm() > 0
            with torch.no_grad():
                prefix.gate.fill_(0.05)  # Synthetic path probe, never a training initialization.
            features, logits = forward()
            opened_grads = torch.autograd.grad(F.cross_entropy(logits, y), tuple(prefix.parameters()))
            assert opened_grads[0].norm() > 0 and all(torch.isfinite(g).all() for g in opened_grads)
            changes = (features.detach() - old_features).abs().amax(dim=(0, 2))
            rows[position] = dict(parameters=sum(p.numel() for p in prefix.parameters()),
                                  zero_logits_exact=True, zero_tokens_exact=True,
                                  initial_prefix_gradient=float(initial_grads[0].norm()),
                                  initial_gate_gradient=float(initial_grads[1].norm()),
                                  diagnostic_prefix_gradient=float(opened_grads[0].norm()),
                                  diagnostic_cls_change=float(changes[0]),
                                  diagnostic_spatial_patch_change=float(changes[5:1029].max()))
        finally:
            hook.remove()
    assert all(r['parameters'] == 1548 for r in rows.values())
    assert rows['earlier']['diagnostic_spatial_patch_change'] > 0
    assert rows['last']['diagnostic_spatial_patch_change'] == 0
    assert state(modules) == frozen
    assert all(v.grad is None for m in modules for v in m.parameters())
    files = (ROOT / 'nets/dinov2/layers/attention.py', ROOT / 'nets/dinov2/layers/block.py', ROOT / 'nets/ei_fusion.py', Path(__file__), HERE / 'prefix.py')
    return dict(data='synthetic', device='CPU', dtype='FP32', source_SHA256={str(p): digest(p) for p in files},
                token_shape=list(x.shape), optimizer_updates=0, frozen_state_unchanged=True,
                actual_EI_checkpoint_loaded=False, dev_or_test_read=False, arms=rows)


if __name__ == '__main__':
    result = run()
    with (HERE / 'receipt.json').open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result['arms'], indent=2))
