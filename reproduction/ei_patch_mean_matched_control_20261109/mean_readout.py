"""Matched mean readout; only two image-level max reductions replaced by mean. Ranking helpers retained but never used."""
import torch
from torch import nn
from torch.nn import functional as F
class MeanReadout(nn.Module):
 def __init__(self):
  super().__init__();self.branches=nn.ModuleList([nn.Linear(768,4),nn.Linear(768,4)])
  for b in self.branches:nn.init.zeros_(b.weight);nn.init.zeros_(b.bias)
 def forward(self,batch):
  increments=[]
  for i,(cfp,octs) in enumerate(zip(batch['CFP_patch'],batch['OCT_patches'])):
   f=self.branches[0](cfp.detach()).mean(0)
   o=torch.stack([self.branches[1](x.detach()).mean(0) for x in octs]).mean(0)
   r=batch['route'][i].detach();increments.append(r[0]*f+r[1]*o)
  return batch['baseline_logits'].detach()+torch.stack(increments)
def ranking_loss(logits,labels):
 lp=F.log_softmax(logits,dim=1);terms=[];counts=[]
 for c in range(4):
  pos=lp[labels==c,c];neg=lp[labels!=c,c]
  if len(pos) and len(neg):
   terms.append(F.softplus(neg[None,:]-pos[:,None]).mean());counts.append(int(len(pos)*len(neg)))
 return (torch.stack(terms).mean() if terms else logits.sum()*0),counts
def objectives(logits,labels,weights):
 ce=.5*F.cross_entropy(logits,labels,weight=weights);rank,counts=ranking_loss(logits,labels)
 return ce,.5*rank,counts
