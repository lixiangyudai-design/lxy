"""Same MSRA parameters; only spatial weighting forward is changed."""
import torch
from torch import nn
from reproduction.smsa_patch_adapter import attach_smsa_adapters
from reproduction.smsa_frozen_repair import load_frozen_baseline
from reproduction.msra_spatial_uniform_control_20261031.spatial_uniform_adapter import SpatialUniformSMSA
from reproduction.smsa_patch_adapter import PatchSMSAAdapter, SMSA


def attach_frozen_adapters(model):
    assert all(not p.requires_grad for p in model.parameters())
    cpu = torch.get_rng_state().clone()
    attach_smsa_adapters(model)
    # Change only Python forward dispatch; do not reconstruct or reinitialize parameters.
    initial = {n: p.detach().clone() for n,p in model.smsa_adapters.state_dict().items()}
    for adapter in model.smsa_adapters.values():
        assert type(adapter.smsa) is SMSA
        adapter.smsa.__class__ = SpatialUniformSMSA
    assert torch.equal(cpu, torch.get_rng_state())
    assert all(torch.equal(v,model.smsa_adapters.state_dict()[n]) for n,v in initial.items())
    assert sum(p.numel() for p in model.smsa_adapters.parameters()) == 198016
    assert all(p.requires_grad == n.startswith('smsa_adapters.') for n,p in model.named_parameters())
    assert len(model.smsa_adapters.state_dict()) == 28
    assert all(type(a.smsa) is SpatialUniformSMSA for a in model.smsa_adapters.values())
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
        a=PatchSMSAAdapter()
        original={n:v.clone() for n,v in a.state_dict().items()}
        assert torch.equal(rng,torch.get_rng_state())
        a.smsa.__class__=SpatialUniformSMSA
        assert all(torch.equal(v,a.state_dict()[n]) for n,v in original.items())
        x=torch.randn(2,1024,768);target=torch.randn_like(x)
        probe=torch.randn(2,64,32,32)
        h=a.smsa.axis_weights(probe.mean(3),a.smsa.norm_h).unsqueeze(-1)
        w=a.smsa.axis_weights(probe.mean(2),a.smsa.norm_w).unsqueeze(-2)
        gain=h.mean(2,keepdim=True)*w.mean(3,keepdim=True)
        full_average=(h*w).mean((2,3),keepdim=True)
        assert torch.allclose(gain,full_average,atol=1e-7,rtol=1e-6)
        broadcast=gain.expand_as(probe)
        assert torch.equal(broadcast,broadcast[:,:,:1,:1].expand_as(probe))
        assert torch.equal(a.smsa(probe),probe*h.mean(2,keepdim=True)*w.mean(3,keepdim=True))
        assert torch.equal(a(x),x)
        opt=torch.optim.SGD(a.parameters(),lr=.01)
        rows=[]
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            loss=(a(x)-target).square().mean();loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in a.parameters())
            norms={n:float(p.grad.norm()) for n,p in a.named_parameters()}
            assert norms['up.weight']>0
            if step==0:assert all(v==0 for n,v in norms.items() if n!='up.weight')
            else:assert all(v>0 for v in norms.values()),norms
            rows.append(norms);opt.step()
        return dict(passed=True,identity_exact=True,rng_preserved=True,
                    initial_parameter_values_exact_to_full_MSRA=True,
                    all28_parameter_keys_and_shapes_unchanged=True,
                    spatial_gain_constant_per_channel=True,
                    separable_mean_equals_2d_mean_max_error=float((gain-full_average).abs().max()),
                    first_step_zero_inner_grad_expected_due_to_zero_up=True,
                    second_step_all_parameter_gradients_nonzero=True,gradient_norms=rows,
                    parameters_per_modality=99008,parameters_both_modalities=198016)
