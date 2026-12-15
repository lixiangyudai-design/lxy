"""Single-factor fusion-CE gradient repair; no predictive or parameter addition."""
from pathlib import Path
import types
import torch
from torch.nn import functional as F

def attach(model,arm):
    assert arm in ['control','repair'] and not hasattr(model,'_fusion_gradient_arm')
    model.requires_grad_(False);model.smsa_adapters.requires_grad_(True)
    model._fusion_gradient_arm=arm;model._fusion_components={}
    old=model.forward
    def forward(self,xs):
        self._fusion_components.clear()
        for name,child in self.named_children():child.train(self.training if name=='smsa_adapters' else False)
        result=old(xs)
        if not self.training:return result
        scores,first,second,route=result
        assert not scores.requires_grad and not route.requires_grad
        live=(torch.stack([second[int(m)] for m in self.modality_names],dim=1)*route.detach().unsqueeze(-1)).sum(1)
        assert torch.equal(live.detach(),scores) and live.requires_grad
        chosen=live if self._fusion_gradient_arm=='repair' else scores
        assert chosen.requires_grad==(self._fusion_gradient_arm=='repair')
        self._fusion_components={'live':live,'original':scores,'second':second,'actual_score_requires_grad':chosen.requires_grad}
        return chosen,first,second,route
    model.forward=types.MethodType(forward,model)
    return model

def processor_class():
    from nets.processor import ProcessorEI
    class FusionGradientProcessor(ProcessorEI):
        def _backward(self,loss):
            raw=self.accelerator.unwrap_model(self.model) if self.accelerator else self.model
            comp=raw._fusion_components;step=raw._fusion_gradient_step
            ce=self.crit(comp['live'],self._fusion_labels)*self.mm_loss_weight
            branch=sum(self.crit(comp['second'][int(m)],self._fusion_labels)*self.second_single_loss_weight for m in self.modality_names)
            probes=None
            if step==1 or step%147==0:
                selected=[raw.smsa_adapters[m].up.weight for m in ['0','1']]
                gb=torch.autograd.grad(branch,selected,retain_graph=True)
                gf=torch.autograd.grad(ce,selected,retain_graph=True)
                gt=torch.autograd.grad(loss,selected,retain_graph=True)
                probes=[]
                for b,f,t in zip(gb,gf,gt):
                    assert all(torch.isfinite(z).all() for z in [b,f,t])
                    probes.append({'branch_norm':float(b.norm()),'fusion_norm':float(f.norm()),'actual_total_norm':float(t.norm()),
                        'fusion_to_branch_norm':float(f.norm()/(b.norm()+1e-30)),
                        'cosine':float((b*f).sum()/(b.norm()*f.norm()+1e-30))})
            self.last_components={'step':step,'total_loss':float(loss.detach()),'fused_CE':float(ce.detach()),'second_branch_CE':float(branch.detach()),
                'fused_CE_connected':comp['actual_score_requires_grad'],'gradient_probes':probes}
            super()._backward(loss)
        def fit(self,xs,ys,device,**kw):
            self._fusion_labels=ys.type(torch.LongTensor).to(self._get_device(device))
            result=super().fit(xs,ys,device,**kw)
            raw=self.accelerator.unwrap_model(self.model) if self.accelerator else self.model
            assert all(p.grad is None for n,p in raw.named_parameters() if not n.startswith('smsa_adapters.'))
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in raw.smsa_adapters.parameters())
            raw._fusion_components.clear();self._fusion_labels=None
            return result
    return FusionGradientProcessor

def build_processor(reference,arm,**kw):
    from nets import build_model
    from reproduction.ccf_residual_20261021 import load_msra_baseline
    original=build_model(**dict(kw,training=False));raw=load_msra_baseline(original.model,reference)
    cpu=torch.get_rng_state().clone();cuda=torch.cuda.get_rng_state().clone() if torch.cuda.is_initialized() else None
    model=attach(raw,arm)
    assert torch.equal(cpu,torch.get_rng_state())
    if cuda is not None:assert torch.equal(cuda,torch.cuda.get_rng_state())
    proc=processor_class()(model,kw['training_params'],kw['training'])
    if kw['training']:
        for g in proc.opt.optim.param_groups:g['params']=[p for p in g['params'] if p.requires_grad]
        assert {id(p) for g in proc.opt.optim.param_groups for p in g['params']}=={id(p) for p in model.parameters() if p.requires_grad}
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==198016
    return proc

def write_delta(path,raw,reference,iteration):
    from reproduction.shared_gate_control_20261019 import tensor_hash
    torch.save({'format':'EI_MSRA_fusion_gradient_delta_v1','arm':raw._fusion_gradient_arm,'iteration':iteration,
        'base_checkpoint':reference['checkpoint'],'base_checkpoint_sha256':reference['checkpoint_sha256'],
        'MSRA_state_dict':{n:v.detach().cpu().clone() for n,v in raw.smsa_adapters.state_dict().items()},
        'full_model_state_sha256':tensor_hash(raw.state_dict().items()),'prediction':'unchanged original EI forward; gradient intervention only during training'},Path(path))

def unit():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        s=[torch.randn(8,4,dtype=torch.float64,requires_grad=True) for _ in range(2)]
        w=torch.randn(8,2,dtype=torch.float64).softmax(1);y=torch.arange(8)%4
        old=(torch.stack([v.detach() for v in s],1)*w.unsqueeze(-1)).sum(1)
        new=(torch.stack(s,1)*w.detach().unsqueeze(-1)).sum(1)
        assert torch.equal(old,new) and not old.requires_grad and new.requires_grad
        g=torch.autograd.grad(F.cross_entropy(new,y),s)
        assert all(v.norm()>0 and torch.isfinite(v).all() for v in g)
        return {'state':'passed','predictive_values_exact':True,'fusion_gradients_nonzero':True,'no_new_parameters':True}
