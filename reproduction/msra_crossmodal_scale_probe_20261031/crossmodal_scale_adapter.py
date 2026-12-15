"""Isolated cross-modal scale-conditioned patch adapter, not trained.

All four depthwise kernels see the same64 channels; each kernel is shared
between H/W axes. This is an architectural feasibility candidate, not an
originality or efficacy claim. No optimizer is constructed here.
"""
import math
import types
import torch
from torch import nn
from torch.nn import functional as F


class CrossModalScaleAdapter(nn.Module):
    def __init__(self, dim=768, hidden=64, gate_hidden=16):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(20261019)
            self.down = nn.Linear(dim, hidden, bias=False)
            self.kernels = nn.ModuleList([
                nn.Conv1d(hidden, hidden, k, padding=k//2, groups=hidden)
                for k in (3, 5, 7, 9)])
            self.norm_h = nn.GroupNorm(4, hidden)
            self.norm_w = nn.GroupNorm(4, hidden)
            self.gate = nn.Sequential(nn.Linear(2*hidden, gate_hidden),
                                      nn.GELU(), nn.Linear(gate_hidden, 4))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)
            self.up = nn.Linear(hidden, dim, bias=False)
            nn.init.zeros_(self.up.weight)
        self.dim = dim
        self.hidden = hidden

    def components(self, tokens, context):
        assert tokens.ndim == 3 and context.ndim == 2
        b,n,d = tokens.shape
        side = math.isqrt(n)
        assert d == self.dim and side*side == n
        assert context.shape == (b,d) and context.device == tokens.device
        z = self.down(F.layer_norm(tokens, (d,), eps=1e-6))
        q = self.down(F.layer_norm(context, (d,), eps=1e-6))
        pi = self.gate(torch.cat([z.mean(1), q], 1)).softmax(1)
        image = z.transpose(1,2).reshape(b,self.hidden,side,side)
        vh,vw = image.mean(3),image.mean(2)
        h_bank = torch.stack([op(vh) for op in self.kernels], 1)
        w_bank = torch.stack([op(vw) for op in self.kernels], 1)
        # Mixing full-channel banks before GN is not a per-group scalar gain.
        h = self.norm_h((h_bank*pi[:,:,None,None]).sum(1)).sigmoid().unsqueeze(-1)
        w = self.norm_w((w_bank*pi[:,:,None,None]).sum(1)).sigmoid().unsqueeze(-2)
        return image,h,w,pi

    def forward(self, tokens, context):
        image,h,w,_ = self.components(tokens,context)
        residual = self.up((image*h*w).flatten(2).transpose(1,2)).to(tokens.dtype)
        return tokens+residual


def attach_candidate(model):
    assert not hasattr(model,'smsa_adapters')
    assert all(not p.requires_grad for p in model.parameters())
    cpu = torch.get_rng_state().clone()
    model.smsa_adapters = nn.ModuleDict({str(k):CrossModalScaleAdapter(model.proj_dim)
                                        for k in model.second_backbones})
    assert torch.equal(cpu,torch.get_rng_state())
    assert sum(p.numel() for p in model.smsa_adapters.parameters()) == 204968
    model._candidate_enabled = True
    model._candidate_capture = False
    model._candidate_inputs = {}
    model._candidate_layout = {}

    def forward_blocks(self,x,backbone,backbone_name,prompt):
        assert backbone_name.startswith('dinov2_')
        keys = [k for k in self.second_backbones
                if self.second_backbones[k].backbone is backbone]
        assert len(keys) == 1
        key = keys[0]
        prefix = 1+int(backbone.num_register_tokens)
        original_length = x.shape[2]
        assert original_length-prefix == 1024 and prompt.shape[2] == 1
        x = torch.cat([x,prompt],2)
        b,images,length,dim = x.shape
        x = x.reshape(b*images,length,dim)
        # Reuse the original projected stage1 cross-modal prompt, not the
        # subsequently updated INT token and not another record's CLS.
        context = prompt.reshape(b*images,1,dim)[:,0]
        for i,block in enumerate(backbone.blocks):
            if i == len(backbone.blocks)-1 and self._candidate_enabled:
                patch = x[:,prefix:original_length]
                if self._candidate_capture:
                    self._candidate_inputs[key] = (patch.detach().float().cpu(),
                                                    context.detach().float().cpu())
                    self._candidate_layout[key] = dict(
                        patch_shape=list(patch.shape),context_shape=list(context.shape),
                        context_dtype=str(context.dtype),patch_dtype=str(patch.dtype),
                        prefix_tokens=prefix,prompt_tokens=1,before_block=i,
                        context_source='original projected stage1 other-modality prompt',
                        image_count=images,batch=b)
                patch = self.smsa_adapters[key](patch,context)
                x = torch.cat([x[:,:prefix],patch,x[:,original_length:]],1)
            x = block(x)
        return x.reshape(b,images,length,dim)
    model.forward_blocks = types.MethodType(forward_blocks,model)
    assert all(p.requires_grad == n.startswith('smsa_adapters.')
               for n,p in model.named_parameters())
    return model
