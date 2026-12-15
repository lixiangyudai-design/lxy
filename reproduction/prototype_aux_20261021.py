"""Training-only shared class prototypes, original EI/MSRA prediction unchanged.

No new residual, no new encoder blocks or classifier replacement. Prototype
parameters and projections are absent from the predictive expression at inference.
This is an experimental adaptation, not the original PNP architecture.
"""
from pathlib import Path
import types
import torch
from torch import nn
from torch.nn import functional as F


class PrototypeAux(nn.Module):
    def __init__(self, dim=768, hidden=64, temperature=.1):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(20261021)
            self.projections=nn.ModuleDict({m:nn.Linear(dim,hidden,bias=False) for m in ['0','1']})
            self.prototypes=nn.Parameter(F.normalize(torch.randn(4,hidden),dim=-1))
        self.temperature=temperature

    def embeddings(self, features):
        return {m:F.normalize(self.projections[m](F.layer_norm(features[m].float(),(768,),eps=1e-6)),dim=-1)
                for m in ['0','1']}

    def forward(self, features, labels):
        z=self.embeddings(features)
        p=F.normalize(self.prototypes.float(),dim=-1)
        logits={m:z[m]@p.t()/self.temperature for m in ['0','1']}
        loss=sum(F.cross_entropy(logits[m],labels) for m in ['0','1'])/2
        return loss, {'alignment_cosine':float((z['0']*z['1']).sum(-1).mean().detach()),
                      'modality_proto_CE':{m:float(F.cross_entropy(logits[m],labels).detach()) for m in ['0','1']}}


def attach_aux(model, init, arm):
    assert arm in ['control','prototype'] and not hasattr(model,'prototype_aux')
    model.requires_grad_(False)
    model.smsa_adapters.requires_grad_(True)
    model.prototype_aux=PrototypeAux()
    model.prototype_aux.load_state_dict(init['auxiliary_state_dict'],strict=True)
    model.prototype_aux.requires_grad_(arm=='prototype')
    model._prototype_arm=arm
    model._prototype_lambda=float(init.get('prototype_lambda',.05))
    model._prototype_features={}
    def capture(m):
        def hook(module,args):
            assert args[0].ndim==2 and args[0].shape[-1]==768
            model._prototype_features[m]=args[0]  # Deliberately keep MSRA gradient.
        return hook
    model._prototype_handles=[model.second_backbones[m].fc.register_forward_pre_hook(capture(m)) for m in ['0','1']]
    old_forward=model.forward
    def forward(self,xs):
        self._prototype_features.clear()
        for name,child in self.named_children():
            if name=='smsa_adapters':child.train(self.training)
            else:child.eval()
        return old_forward(xs)
    model.forward=types.MethodType(forward,model)
    assert sum(p.numel() for p in model.prototype_aux.parameters())==98560
    return model


def processor_class():
    from nets.processor import ProcessorEI
    class PrototypeProcessor(ProcessorEI):
        def _backward(self, original_loss):
            raw=self.accelerator.unwrap_model(self.model) if self.accelerator else self.model
            step=raw._prototype_step
            lam=raw._prototype_lambda*min(step/147.,1.) if raw._prototype_arm=='prototype' else 0.
            assert all(v.requires_grad for v in raw._prototype_features.values())
            if lam:
                proto,other=raw.prototype_aux(raw._prototype_features,self._prototype_labels)
            else:
                with torch.no_grad():proto,other=raw.prototype_aux(raw._prototype_features,self._prototype_labels)
            assert torch.isfinite(proto) and proto>=0
            probes=None
            if lam and (step==1 or step%147==0):
                selected=[raw.smsa_adapters[m].up.weight for m in ['0','1']]
                g0=torch.autograd.grad(original_loss,selected,retain_graph=True)
                gp=torch.autograd.grad(proto,selected,retain_graph=True)
                probes=[]
                for a,b in zip(g0,gp):
                    assert torch.isfinite(a).all() and torch.isfinite(b).all()
                    probes.append({'original_norm':float(a.norm()),'prototype_norm':float(b.norm()),
                        'weighted_prototype_to_original_norm':float(lam*b.norm()/(a.norm()+1e-30)),
                        'cosine':float((a*b).sum()/(a.norm()*b.norm()+1e-30))})
            total=original_loss+lam*proto
            self.last_components={'step':step,'original_loss':float(original_loss.detach()),
                'prototype_loss':float(proto.detach()),'lambda':lam,'total_loss':float(total.detach()),
                'gradient_probes':probes,**other}
            self._weighted_proto_detached=(lam*proto).detach()
            super()._backward(total)

        def fit(self,xs,ys,device,**kw):
            self._prototype_labels=ys.type(torch.LongTensor).to(self._get_device(device))
            result,original=super().fit(xs,ys,device,**kw)
            raw=self.accelerator.unwrap_model(self.model) if self.accelerator else self.model
            allowed=lambda n:n.startswith('smsa_adapters.') or (raw._prototype_arm=='prototype' and n.startswith('prototype_aux.'))
            assert all(p.grad is None for n,p in raw.named_parameters() if not allowed(n))
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for n,p in raw.named_parameters() if allowed(n))
            self.last_components['MSRA_up_gradient_norms']={m:float(raw.smsa_adapters[m].up.weight.grad.norm()) for m in ['0','1']}
            if raw._prototype_arm=='prototype':
                self.last_components['projection_gradient_norms']={m:float(raw.prototype_aux.projections[m].weight.grad.norm()) for m in ['0','1']}
            raw._prototype_features.clear()
            self._prototype_labels=None
            return result,original+self._weighted_proto_detached
    return PrototypeProcessor


def build_processor(reference,init,arm,**kw):
    from nets import build_model
    from reproduction.ccf_residual_20261021 import load_msra_baseline
    original=build_model(**dict(kw,training=False))
    model=attach_aux(load_msra_baseline(original.model,reference),init,arm)
    proc=processor_class()(model,kw['training_params'],kw['training'])
    if kw['training']:
        for group in proc.opt.optim.param_groups:group['params']=[p for p in group['params'] if p.requires_grad]
        assert {id(p) for group in proc.opt.optim.param_groups for p in group['params']}=={id(p) for p in model.parameters() if p.requires_grad}
    return proc


def write_delta(path,raw,reference,iteration):
    from reproduction.shared_gate_control_20261019 import tensor_hash
    torch.save({'format':'EI_MSRA_prototype_training_delta_v1','iteration':iteration,'arm':raw._prototype_arm,
        'base_checkpoint':reference['checkpoint'],'base_checkpoint_sha256':reference['checkpoint_sha256'],
        'MSRA_state_dict':{n:v.detach().cpu().clone() for n,v in raw.smsa_adapters.state_dict().items()},
        'auxiliary_state_dict':{n:v.detach().cpu().clone() for n,v in raw.prototype_aux.state_dict().items()},
        'full_model_state_sha256':tensor_hash(raw.state_dict().items()),
        'prediction':'original EI classifiers and route, only restored MSRA affects inference'},Path(path))


def cpu_unit():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        rng=torch.get_rng_state().clone();module=PrototypeAux()
        assert torch.equal(rng,torch.get_rng_state())
        h={m:torch.randn(8,768,requires_grad=True) for m in ['0','1']}
        labels=torch.arange(8)%4
        loss,_=module(h,labels);loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in module.parameters())
        assert all(v.grad is not None and v.grad.norm()>0 for v in h.values())
        return {'state':'passed','parameters':98560,'RNG_preserved':True,
                'feature_gradients_present':True,'prototype_and_projection_gradients_finite_nonzero':True,
                'does_not_produce_predictive_output':True}
