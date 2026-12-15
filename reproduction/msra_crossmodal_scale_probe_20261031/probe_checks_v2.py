"""Zero-update functional fixtures. No optimizer, no fitted parameters."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from .crossmodal_scale_adapter import CrossModalScaleAdapter,attach_candidate


def fixture(adapter, stage):
    """Fixed artificial nonzero values on a disposable copy, NOT training."""
    result=copy.deepcopy(adapter).cpu().float()
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        torch.manual_seed(31)
        if stage>=1:result.up.weight.normal_(0,.001)
        if stage>=2:result.gate[-1].weight.normal_(0,.01)
    return result


def inspect_stages(adapter,tokens,context):
    tokens=tokens.detach().cpu().float();context=context.detach().cpu().float()
    rows=[];summaries=[]
    for stage in (0,1,2):
        a=fixture(adapter,stage)
        q=context.clone().requires_grad_(True)
        value=a(tokens,q)
        # Linear diagnostic objective guarantees a nontrivial probe without labels.
        loss=value.mean()+value.square().mean()
        loss.backward()
        norms={n:float(p.grad.norm()) for n,p in a.named_parameters()}
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in a.parameters())
        assert norms['up.weight']>0
        if stage==0:assert all(v==0 for n,v in norms.items() if n!='up.weight')
        if stage==1:
            assert norms['gate.0.weight']==norms['gate.0.bias']==0
            assert all(v>0 for n,v in norms.items() if not n.startswith('gate.0.'))
        if stage==2:assert all(v>0 for v in norms.values()),norms
        rows.extend(dict(fixture_stage=stage,parameter=n,gradient_norm=v) for n,v in norms.items())
        summaries.append(dict(stage=stage,context_gradient_norm=float(q.grad.norm()),
                              all_parameter_gradients_present_finite=True,
                              nonzero_parameters=sum(v>0 for v in norms.values()),
                              artificial_fixture_not_optimizer_update=True))
    a=fixture(adapter,2)
    perm=torch.arange(len(tokens)).roll(1)
    with torch.inference_mode():
        original=a(tokens,context);changed=a(tokens,context[perm])
        _,h,w,pi=a.components(tokens,context)
        _,_,_,pi_changed=a.components(tokens,context[perm])
        joint=a(tokens[perm],context[perm])
    pi_diff=float((pi-pi_changed).abs().max())
    out_diff=float((original-changed).abs().max())
    equiv_error=float((joint-original[perm]).abs().max())
    assert pi_diff>0 and out_diff>0
    assert torch.allclose(joint,original[perm],atol=1e-6,rtol=1e-6)
    assert torch.isfinite(pi).all() and bool((pi>=0).all())
    assert torch.allclose(pi.sum(1),torch.ones(len(tokens)),atol=1e-7,rtol=1e-6)
    return dict(stages=summaries,context_permutation_max_scale_weight_difference=pi_diff,
                context_permutation_max_adapter_output_difference=out_diff,
                jointly_permuted_records_max_error=equiv_error,
                scale_weight_shape=list(pi.shape),h_gain_shape=list(h.shape),
                w_gain_shape=list(w.shape),fixture_based_only=True),rows


def synthetic():
    torch.set_num_threads(4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        rng=torch.get_rng_state().clone()
        a=CrossModalScaleAdapter()
        assert torch.equal(rng,torch.get_rng_state())
        assert sum(p.numel() for p in a.parameters())==102484
        tokens=torch.randn(4,1024,768);context=torch.randn(4,768)
        initial={n:v.clone() for n,v in a.state_dict().items()}
        with torch.inference_mode():
            output=a(tokens,context);_,_,_,pi=a.components(tokens,context)
        assert torch.equal(output,tokens)
        assert torch.equal(pi,torch.full_like(pi,.25))
        checks,rows=inspect_stages(a,tokens,context)
        assert all(torch.equal(v,a.state_dict()[n]) for n,v in initial.items())
        # Confirm the scale-bank mixture is not canceled by GN as a common gain.
        image,_,_,_=a.components(tokens,context)
        vh=image.mean(3)
        with torch.inference_mode():
            scale0=a.norm_h(a.kernels[0](vh)).sigmoid()
            scale1=a.norm_h(a.kernels[1](vh)).sigmoid()
        scale_difference=float((scale0-scale1).abs().max())
        assert scale_difference>0
        # B/I flatten order and special-token bypass, independent of a real backbone.
        class Backbone(nn.Module):
            def __init__(self):
                super().__init__();self.num_register_tokens=4
                self.blocks=nn.ModuleList([nn.Identity(),nn.Identity()])
        class Toy(nn.Module):
            def __init__(self):
                super().__init__();self.proj_dim=768
                self.second_backbones=nn.ModuleDict({'0':nn.Module(),'1':nn.Module()})
                for key in self.second_backbones:
                    self.second_backbones[key].backbone=Backbone()
        toy=attach_candidate(Toy())
        toy.smsa_adapters['0']=fixture(toy.smsa_adapters['0'],2)
        toy._candidate_capture=True
        x=torch.randn(2,3,1029,768);prompt=torch.randn(2,3,1,768)
        with torch.inference_mode():
            out=toy.forward_blocks(x,toy.second_backbones['0'].backbone,'dinov2_b',prompt)
        assert torch.equal(out[:,:,:5],x[:,:,:5])
        assert torch.equal(out[:,:,1029:],prompt)
        assert torch.equal(toy._candidate_inputs['0'][1],prompt.reshape(6,768))
        assert not torch.equal(out[:,:,5:1029],x[:,:,5:])
        return dict(state='PASS',parameters_per_modality=102484,parameters_two_modalities=204968,
                    initialization_identity_exact=True,initial_scale_weights_exact_uniform=True,
                    constructor_preserves_cpu_rng=True,input_shape=list(tokens.shape),
                    full_channel_scale_mixture_survives_GN_max_difference=scale_difference,
                    synthetic_B2_I3_special_token_bypass_exact=True,
                    synthetic_B2_I3_context_order_exact=True,checks=checks,
                    no_optimizer=True,optimizer_updates=0,original_adapter_state_unchanged=True),rows
