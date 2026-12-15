import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ei_module2_oct_patch_retrieval_20261119"))
from module2 import OCTPatchRetrieval
from b1_pm import PatchMeanMatched


def test_equal_parameter_budget_and_zero_output():
    model = PatchMeanMatched()
    expected = sum(p.numel() for p in OCTPatchRetrieval().parameters())
    assert expected == sum(p.numel() for p in model.parameters()) == 196609
    assert set(dict(model.named_parameters())) == {"gamma", "input.weight", "output.weight"}
    torch.manual_seed(1)
    cfp = torch.randn(3,768)
    patches = torch.randn(3,3,11,768)
    mask = torch.tensor([[True,False,False],[True,True,True],[False,False,False]])
    patches = patches.masked_fill(~mask[:,:,None,None], float("nan"))
    initial = model(cfp,patches,mask)
    assert torch.equal(initial,cfp)
    initial.square().sum().backward()
    assert model.output.weight.grad.norm() > 0
    assert model.input.weight.grad.count_nonzero() == 0
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.output.weight.normal_(0,.01)
    modified = model(cfp,patches,mask)
    assert torch.equal(modified[2],cfp[2]) and torch.isfinite(modified).all()
    modified.square().sum().backward()
    assert all(p.grad is not None and p.grad.norm() > 0 for p in model.parameters())
