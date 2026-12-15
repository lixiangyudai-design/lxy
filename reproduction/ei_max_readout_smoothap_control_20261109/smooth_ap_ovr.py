"""Independent OVR adaptation of Brown et al. ECCV2020 ranking equations.

Not author retrieval code: inputs are class Softmax scores, masks allow unequal
class counts and arbitrary label order. No learned parameter or new dependency.
"""
import torch
from torch.nn import functional as F
def smooth_ap_scores(scores,labels,tau=.01):
 assert scores.ndim==2 and scores.shape[1]==4 and labels.shape==(len(scores),) and tau>0
 aps=[];counts=[]
 for c in range(4):
  pos=torch.where(labels==c)[0]
  if len(pos)==0 or len(pos)==len(scores):continue
  s=scores[:,c];diff=s[None,:]-s[pos,None];mask=torch.ones_like(diff);mask[torch.arange(len(pos),device=s.device),pos]=0
  greater=torch.sigmoid(diff/tau)*mask
  rank_all=1+greater.sum(1);rank_pos=1+(greater*(labels==c).to(s.dtype)[None,:]).sum(1)
  aps.append((rank_pos/rank_all).mean());counts.append(int(len(pos)))
 return (torch.stack(aps) if aps else scores.sum().reshape(1)*0+1),counts
def smooth_ap_loss(logits,labels,tau=.01):
 aps,counts=smooth_ap_scores(F.softmax(logits,dim=1),labels,tau)
 return (1-aps).mean(),counts
