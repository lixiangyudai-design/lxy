"""Standalone two-vector adaptation of the author LMF factor-fusion core.

Source: ACL2018, Justin1904/Low-rank-Multimodal-Fusion,
commit ea4755124d19bddf7941695215e98f16fbb1fff9, model.py.
This is not the author's full audio/video/text model or a trained EI module.
"""
import torch
from torch import nn


class BimodalLMF(nn.Module):
    def __init__(self,dim_f=768,dim_o=768,num_classes=4,rank=4,seed=0):
        super().__init__()
        if min(dim_f,dim_o,num_classes,rank)<1:raise ValueError('All dimensions must be positive')
        self.dim_f=dim_f;self.dim_o=dim_o;self.num_classes=num_classes;self.rank=rank
        self.factor_f=nn.Parameter(torch.empty(rank,dim_f+1,num_classes))
        self.factor_o=nn.Parameter(torch.empty(rank,dim_o+1,num_classes))
        self.rank_weights=nn.Parameter(torch.empty(1,rank))
        self.bias=nn.Parameter(torch.zeros(1,num_classes))
        # A dedicated CPU generator avoids perturbing an upstream model's RNG.
        generator=torch.Generator(device='cpu').manual_seed(seed)
        nn.init.xavier_normal_(self.factor_f,generator=generator)
        nn.init.xavier_normal_(self.factor_o,generator=generator)
        nn.init.xavier_normal_(self.rank_weights,generator=generator)

    def forward(self,cfp,oct_mean):
        if cfp.ndim!=2 or oct_mean.ndim!=2:raise ValueError('Expected two rank2 [B,D] inputs')
        if cfp.shape[0]!=oct_mean.shape[0] or cfp.shape[0]<1:raise ValueError('Nonempty aligned batches required')
        if cfp.shape[1]!=self.dim_f or oct_mean.shape[1]!=self.dim_o:raise ValueError('Wrong feature dimensions')
        if cfp.device!=oct_mean.device or cfp.device!=self.factor_f.device:raise ValueError('Device mismatch')
        if cfp.dtype!=oct_mean.dtype or cfp.dtype!=self.factor_f.dtype:raise ValueError('Dtype mismatch')
        if not cfp.is_floating_point():raise ValueError('Floating point features required')
        u=torch.cat([cfp.new_ones((cfp.shape[0],1)),cfp],1)
        v=torch.cat([oct_mean.new_ones((oct_mean.shape[0],1)),oct_mean],1)
        projected_f=torch.einsum('bd,rdc->brc',u,self.factor_f)
        projected_o=torch.einsum('bd,rdc->brc',v,self.factor_o)
        return (projected_f*projected_o*self.rank_weights.unsqueeze(-1)).sum(1)+self.bias


def comparison_mlp(dim_f=768,dim_o=768,hidden=16,num_classes=4):
    """Count-only matched-readout comparator; no experiment configuration chosen."""
    return nn.Sequential(nn.Linear(dim_f+dim_o,hidden),nn.GELU(),nn.Linear(hidden,num_classes))
