"""Ordinary bottleneck at the exact historical MSRA insertion point.

The legacy smsa_adapters field and original patched forward_blocks are reused
only as an attachment interface. Actual members are PlainPatchAdapter objects;
there are no SMSA/Conv/GroupNorm parameters in this control.
"""
import torch
from torch import nn
from reproduction.smsa_patch_adapter import attach_smsa_adapters
from reproduction.smsa_frozen_repair import load_frozen_baseline
from reproduction.msra_plain_bottleneck_control_20261030.plain_adapter import PlainPatchAdapter


def attach_frozen_adapters(model):
    assert all(not p.requires_grad for p in model.parameters())
    cpu = torch.get_rng_state().clone()
    attach_smsa_adapters(model)
    # Both constructors preserve RNG. Replacing these task-owned new modules
    # leaves all original EI parameter and buffer objects intact.
    model.smsa_adapters = nn.ModuleDict({str(k): PlainPatchAdapter(model.proj_dim)
                                       for k in model.second_backbones})
    assert torch.equal(cpu, torch.get_rng_state())
    assert sum(p.numel() for p in model.smsa_adapters.parameters()) == 196608
    assert all(p.requires_grad == n.startswith('smsa_adapters.') for n,p in model.named_parameters())
    assert all(isinstance(a, PlainPatchAdapter) for a in model.smsa_adapters.values())
    assert not any(isinstance(m,(nn.Conv1d,nn.Conv2d,nn.GroupNorm)) for m in model.smsa_adapters.modules())
    return model


def repair_build_model(model_name, training_params, training, dataset_type, run_num):
    from nets import build_model
    from nets.processor import ProcessorEI
    proc=build_model(model_name,training_params,False,dataset_type,run_num)
    model=attach_frozen_adapters(load_frozen_baseline(proc.model))
    # Assert eval vs train equivalence for frozen stochastic layers, rather than
    # silently changing historical behavior when stochastic layers are active.
    for name,m in model.named_modules():
        if name.startswith('smsa_adapters.'):continue
        if isinstance(m,nn.Dropout):assert m.p==0,(name,m.p)
        if hasattr(m,'drop_prob'):assert float(m.drop_prob or 0)==0,(name,m.drop_prob)
        assert not isinstance(m,nn.modules.batchnorm._BatchNorm),name
    class FrozenProcessor(ProcessorEI):
        def set_mode(self,mode):
            assert mode in ('train','eval')
            self.model.eval()
            raw=self.model.module if hasattr(self.model,'module') else self.model
            raw.smsa_adapters.train(mode=='train')
    result=FrozenProcessor(model,training_params,training)
    if training:
        for group in result.opt.optim.param_groups:
            group['params']=[p for p in group['params'] if p.requires_grad]
        assert {id(p) for g in result.opt.optim.param_groups for p in g['params']} == {id(p) for p in model.smsa_adapters.parameters()}
    return result


def unit():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        rng=torch.get_rng_state().clone()
        a=PlainPatchAdapter()
        assert torch.equal(rng,torch.get_rng_state())
        x=torch.randn(2,1024,768);target=torch.randn_like(x)
        assert torch.equal(a(x),x)
        opt=torch.optim.SGD(a.parameters(),lr=.01)
        rows=[]
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            loss=(a(x)-target).square().mean();loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in a.parameters())
            norms={n:float(p.grad.norm()) for n,p in a.named_parameters()}
            assert norms['up.weight']>0
            if step==0:assert norms['down.weight']==0
            else:assert norms['down.weight']>0
            rows.append(norms);opt.step()
        return dict(passed=True,identity_exact=True,rng_preserved=True,
                    first_step_zero_inner_grad_expected_due_to_zero_up=True,
                    second_step_inner_grad_connected=True,gradient_norms=rows,
                    parameters_per_modality=98304,parameters_both_modalities=196608)
