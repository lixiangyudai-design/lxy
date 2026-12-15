"""Matched new-structure controls; original files remain unchanged."""
import types
import torch
from torch import nn
from torch.nn import functional as F
from reproduction.smsa_patch_adapter import attach_smsa_adapters
from reproduction.smsa_frozen_repair import load_frozen_baseline
from reproduction.msra_crossmodal_scale_probe_20261031.crossmodal_scale_adapter import (
    CrossModalScaleAdapter,attach_candidate)


class StableScaleAdapter(CrossModalScaleAdapter):
    def components(self,tokens,context):
        b,n,d=tokens.shape;side=int(n**.5)
        assert n==1024 and side==32 and d==self.dim and context.shape==(b,d)
        z=self.down(F.layer_norm(tokens.float(),(d,),eps=1e-6))
        q=self.down(F.layer_norm(context.float(),(d,),eps=1e-6))
        # Both SELF and INT use the same precision; no BF16 probability rounding.
        with torch.autocast(device_type=tokens.device.type,enabled=False):
            pi=self.gate(torch.cat([z.float().mean(1),q.float()],1)).softmax(1)
        image=z.transpose(1,2).reshape(b,self.hidden,side,side)
        vh,vw=image.mean(3),image.mean(2)
        hb=torch.stack([op(vh) for op in self.kernels],1)
        wb=torch.stack([op(vw) for op in self.kernels],1)
        with torch.autocast(device_type=tokens.device.type,enabled=False):
            h=self.norm_h((hb.float()*pi[:,:,None,None]).sum(1)).sigmoid().unsqueeze(-1)
            w=self.norm_w((wb.float()*pi[:,:,None,None]).sum(1)).sigmoid().unsqueeze(-2)
        self._last_pi=pi.detach().float().cpu()
        return image,h,w,pi


def attach_control(model,arm):
    assert arm in ['A_MSRA','B_SELF','C_INT']
    if arm=='A_MSRA':return attach_smsa_adapters(model)
    attach_candidate(model)
    for a in model.smsa_adapters.values():a.__class__=StableScaleAdapter
    model._scale_condition=arm
    def forward_blocks(self,x,backbone,backbone_name,prompt):
        assert backbone_name.startswith('dinov2_')
        keys=[k for k in self.second_backbones if self.second_backbones[k].backbone is backbone]
        assert len(keys)==1;key=keys[0]
        prefix=1+int(backbone.num_register_tokens);original_length=x.shape[2]
        assert original_length-prefix==1024 and prompt.shape[2]==1
        x=torch.cat([x,prompt],2);b,images,length,dim=x.shape
        x=x.reshape(b*images,length,dim)
        cross=prompt.reshape(b*images,1,dim)[:,0]
        for i,block in enumerate(backbone.blocks):
            if i==len(backbone.blocks)-1 and self._candidate_enabled:
                context=x[:,0] if self._scale_condition=='B_SELF' else cross
                if getattr(self,'_context_roll',False):context=context.roll(1,0)
                patch=self.smsa_adapters[key](x[:,prefix:original_length],context)
                x=torch.cat([x[:,:prefix],patch,x[:,original_length:]],1)
            x=block(x)
        return x.reshape(b,images,length,dim)
    model.forward_blocks=types.MethodType(forward_blocks,model)
    return model


def build_control(arm,model_name,training_params,training,dataset_type,run_num):
    from nets import build_model
    from nets.processor import ProcessorEI
    proc=build_model(model_name,training_params,False,dataset_type,run_num)
    model=attach_control(load_frozen_baseline(proc.model),arm)
    for n,m in model.named_modules():
        if n.startswith('smsa_adapters.'):continue
        if isinstance(m,nn.Dropout):assert m.p==0
        if hasattr(m,'drop_prob'):assert float(m.drop_prob or 0)==0
        assert not isinstance(m,nn.modules.batchnorm._BatchNorm)
    class FrozenProcessor(ProcessorEI):
        def set_mode(self,mode):
            self.model.eval()
            raw=self.model.module if hasattr(self.model,'module') else self.model
            raw.smsa_adapters.train(mode=='train')
    result=FrozenProcessor(model,training_params,training)
    if training:
        for g in result.opt.optim.param_groups:g['params']=[p for p in g['params'] if p.requires_grad]
        assert {id(p) for g in result.opt.optim.param_groups for p in g['params']}=={id(p) for p in model.smsa_adapters.parameters()}
    assert sum(p.numel() for p in model.smsa_adapters.parameters())==(198016 if arm=='A_MSRA' else 204968)
    return result
