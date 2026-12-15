"""CPU synthetic regression tests for padding, identity and gradient routing."""
import copy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from module2 import OCTPatchRetrieval, frozen_cfp_readout, n_macs


def example():
    torch.manual_seed(0)
    cfp = torch.randn(4, 8)
    patches = torch.randn(4, 3, 7, 8)
    slices = torch.tensor([[True, False, False], [True, True, True],
                           [False, True, True], [False, False, False]])
    patch_mask = torch.ones(patches.shape[:-1], dtype=torch.bool)
    patch_mask[:, :, -2:] = False
    return cfp, patches, slices, patch_mask


def reference_readout(layer, cfp, patches, slice_mask, patch_mask, mode, exclude):
    """Packed FP64 reference, so shape and reduction-order rounding are independent."""
    entries = []
    with torch.no_grad():
        for query, image, good_slices, good_patches in zip(cfp, patches, slice_mask, patch_mask):
            selections = good_slices.nonzero(as_tuple=True)[0][int(exclude):]
            selected = image[selections][good_patches[selections]].double()
            query = query.double()
            if len(selected):
                value = selected @ layer.value.weight.double().T
                if mode == "attention":
                    q = query @ layer.query.weight.double().T
                    k = selected @ layer.key.weight.double().T
                    value = ((k @ q) * layer.hidden ** -.5).softmax(0) @ value
                else:
                    value = value.mean(0)
                query = query + layer.gamma.double() * (value @ layer.output.weight.double().T)
            entries.append(query)
    return torch.stack(entries).float()


def assert_fp32_roundoff(reference, actual):
    eps = torch.finfo(torch.float32).eps
    torch.testing.assert_close(actual, reference, atol=eps, rtol=eps)


@pytest.mark.parametrize("mode,exclude", [("attention", False), ("attention", True), ("mean", False)])
def test_zero_and_valid_masks(mode, exclude):
    cfp, patches, slices, mask = example()
    layer = OCTPatchRetrieval(width=8, hidden=4)
    assert torch.equal(layer(cfp, patches, slices, mask, mode=mode, exclude_first=exclude), cfp)
    with torch.no_grad():
        layer.output.weight.fill_(.125)
    modified = layer(cfp, patches, slices, mask, mode=mode, exclude_first=exclude)
    invalid = ~(slices.unsqueeze(-1) & mask)
    corrupted_padding = patches.masked_fill(invalid.unsqueeze(-1), float("nan"))
    assert torch.equal(modified, layer(cfp, corrupted_padding, slices, mask, mode=mode, exclude_first=exclude))
    assert modified.shape == cfp.shape and torch.isfinite(modified).all()
    assert torch.equal(modified[-1], cfp[-1])
    assert_fp32_roundoff(reference_readout(layer, cfp, patches, slices, mask, mode, exclude), modified)
    if exclude:
        assert torch.equal(modified[0], cfp[0])
        permute = slice(2, 3)
        assert_fp32_roundoff(modified[permute],
                             layer(cfp[permute], patches[permute, 2:], slices[permute, 2:],
                                   mask[permute, 2:], mode=mode))
    else:
        order = torch.tensor([1, 2, 0])
        assert_fp32_roundoff(modified, layer(cfp, patches[:, order], slices[:, order], mask[:, order],
                                             mode=mode))


def test_variable_patch_count_and_shape_guards():
    cfp, patches, slices, _ = example()
    unit = OCTPatchRetrieval(width=8, hidden=4)
    for count in (1, 4, 7):
        assert unit(cfp, patches[:, :1, :count], slices[:, :1]).shape == cfp.shape
    with pytest.raises(ValueError, match="CFP CLS"):
        unit(cfp[:, :4], patches, slices)
    with pytest.raises(ValueError, match="Patch mask"):
        unit(cfp, patches, slices, patches)
    with pytest.raises(ValueError, match="Slice mask"):
        unit(cfp, patches, slices.int())


def test_original_loss_and_input_immutability():
    cfp, patches, slices, mask = example()
    layer = OCTPatchRetrieval(width=8, hidden=4)
    head = nn.Linear(8, 4).eval().requires_grad_(False)
    native_cfp_logits = head(cfp)
    oct = torch.randn_like(native_cfp_logits)
    weight = torch.randn((len(cfp), 2)).softmax(1)
    fusion = (torch.stack((native_cfp_logits, oct), dim=1) * weight.unsqueeze(-1)).sum(1)
    kwargs = dict(native_cfp_logits=native_cfp_logits, native_oct_logits=oct, native_route=weight,
                  native_ei_logits=fusion, first_oct_logits=oct, patch_valid=mask)
    snapshots = [x.clone() for x in (cfp, patches, slices, oct, weight, fusion)]
    disabled = frozen_cfp_readout(layer, head, cfp, patches, slices, **kwargs)
    initial = frozen_cfp_readout(layer, head, cfp, patches, slices, **kwargs, enable_module2=True)
    assert all(torch.equal(a, b) for a, b in zip(disabled, initial))
    F.cross_entropy(initial.cfp_logits, torch.arange(len(cfp))).backward()
    grad = {n: p.grad.norm().item() for n, p in layer.named_parameters()}
    assert grad["output.weight"] > 0 and all(v == 0 for n, v in grad.items() if n != "output.weight")
    # In a diagnostic copy only, expose later-step pathways without optimizer.step.
    diagnostic = copy.deepcopy(layer)
    diagnostic.zero_grad(set_to_none=True)
    with torch.no_grad():
        torch.nn.init.normal_(diagnostic.output.weight, std=.015)
    out = frozen_cfp_readout(diagnostic, head, cfp, patches, slices, **kwargs, enable_module2=True)
    F.cross_entropy(out.cfp_logits, torch.arange(len(cfp))).backward()
    assert all(torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in diagnostic.parameters())
    assert all(p.grad is None and not p.requires_grad for p in head.parameters())
    assert all(torch.equal(a, b) for a, b in zip((cfp, patches, slices, oct, weight, fusion), snapshots))
    assert sum(p.numel() for p in OCTPatchRetrieval().parameters()) == 196609
    assert n_macs(1024) == 100892672 and n_macs(5120) == 504070144
