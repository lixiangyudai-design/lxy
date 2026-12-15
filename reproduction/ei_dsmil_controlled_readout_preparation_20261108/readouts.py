"""Diagnostic-only increments; original EI mean+median logits stay frozen.

DSMIL parts derive from the pinned MIT-licensed author implementation.
No optimizer, EI integration or training loop is defined in this file.
"""
import torch
from torch import nn
from precision_safe_dsmil import precision_safe_class
import pinned_dsmil as author

FixedBag=precision_safe_class(author.BClassifier)

class MeanQueryBag(FixedBag):
    """Same parameters; class queries share q(mean(H)), no critical selection."""
    def forward(self,feats,c):
        assert feats.dtype==torch.float32
        V=self.v(feats);Q=self.q(feats).view(len(feats),-1)
        anchor=self.q(feats.mean(0,keepdim=True)).expand(c.shape[1],-1)
        scores=(Q@anchor.T)/torch.sqrt(torch.tensor(Q.shape[1],dtype=torch.float32,device=feats.device))
        A=torch.softmax(scores,dim=0,dtype=torch.float64).to(scores.dtype)
        B=(A.T@V).view(1,c.shape[1],V.shape[1]);z=self.fcc(B).view(1,-1)
        return z,A,B

class PatchDualReadout(nn.Module):
    def __init__(self,mode):
        super().__init__();assert mode in ['FULL','MEAN_QUERY']
        self.instance=author.FCLayer(768,4)
        self.bag=(FixedBag if mode=='FULL' else MeanQueryBag)(768,4)
        nn.init.zeros_(self.instance.fc[0].weight);nn.init.zeros_(self.instance.fc[0].bias)
        nn.init.zeros_(self.bag.fcc.weight);nn.init.zeros_(self.bag.fcc.bias)
    def forward(self,H):
        H=H.detach();_,scores=self.instance(H)
        z,A,B=self.bag(H,scores)
        return z[0],scores.max(0).values

class CLSDualReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden=nn.Sequential(nn.Linear(768,168),nn.GELU())
        self.bag=nn.Linear(168,4);self.aux=nn.Linear(168,4)
        for h in [self.bag,self.aux]:nn.init.zeros_(h.weight);nn.init.zeros_(h.bias)
    def forward(self,h):
        x=self.hidden(h.detach());return self.bag(x),self.aux(x)

class DiagnosticReadout(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        assert mode in ['CLS','FULL','MEAN_QUERY']
        self.branches=nn.ModuleList([CLSDualReadout() if mode=='CLS' else PatchDualReadout(mode) for _ in range(2)])
    def forward(self,batch):
        db=[];dm=[]
        # Each image has its own bag. No attention crosses record/modal boundaries.
        for i,(cfp,octs) in enumerate(zip(batch['CFP_patch'],batch['OCT_patches'])):
            if self.mode=='CLS':
                f=self.branches[0](batch['CFP_CLS'][i]);o=self.branches[1](batch['OCT_mean_CLS'][i])
            else:
                f=self.branches[0](cfp)
                each=[self.branches[1](x) for x in octs]
                o=tuple(torch.stack([v[k] for v in each]).mean(0) for k in [0,1])
            route=batch['route'][i].detach()
            db.append(route[0]*f[0]+route[1]*o[0]);dm.append(route[0]*f[1]+route[1]*o[1])
        db=torch.stack(db);dm=torch.stack(dm);base=batch['baseline_logits'].detach()
        return dict(bag=base+db,aux=base+dm,evaluation=base+(db+dm)*0.5,bag_increment=db,aux_increment=dm)

def dual_loss(outputs,labels,class_weights):
    from torch.nn import functional as F
    return 0.5*F.cross_entropy(outputs['bag'],labels,weight=class_weights)+0.5*F.cross_entropy(outputs['aux'],labels,weight=class_weights)
