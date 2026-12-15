"""Recompute the original gate on cached HDM groups, before expert weighting."""
import torch
from torch import nn
from reproduction.demo_bimodal_interface_20261021.bimodal_demo import BimodalDeMo
D1=('bottleneck.weight','classifier.weight')
D2=('reduce.0.weight','reduce.0.bias','gate_q.weight','gate_k.weight')
ALLOWED={'D0':(),'D1':D1,'D2':D2,'D3':D1+D2}
class Adaptation(nn.Module):
    def __init__(self,state,arm):
        super().__init__();self.demo=BimodalDeMo();self.demo.load_state_dict(state,strict=True)
        self.arm=arm;self.demo.requires_grad_(False)
        for n,p in self.demo.named_parameters():p.requires_grad_(n in ALLOWED[arm])
        self.train()
    def train(self,mode=True):
        super().train(mode);self.demo.eval();return self
    def forward(self,groups,experts):
        groups=groups.detach();experts=experts.detach();b=len(groups);d=self.demo
        # Exact heads=1 path from original atmoe(), without rerunning frozen experts.
        parts=tuple(groups.unbind(1))
        q=d.gate_q(d.reduce(torch.cat(parts,dim=-1))).reshape(b,1,1,64).permute(0,2,1,3)
        k=d.gate_k(torch.stack(parts,dim=1)).reshape(b,3,1,64).permute(0,2,1,3)
        g=((q@k.transpose(-2,-1))*64**-.5).softmax(-1)[:,:,0,:]
        fused=torch.cat([experts*g[:,0,:,None]],dim=-1).flatten(1)
        return d.classifier(d.bottleneck(fused)),g[:,0],fused
