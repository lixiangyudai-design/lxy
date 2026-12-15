"""Isolated PCT-style loss for audit. No optimizer or training entry point.

Independent implementation: old-correct focal weights multiply one-dimensional
per-sample KL, not a [B,1] by [B] broadcast. Training hyperparameters are unset.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class CorrectSampleProtection(nn.Module):
    def __init__(self, *, alpha, beta, temperature):
        super().__init__()
        if not all(math.isfinite(float(x)) for x in [alpha,beta,temperature]):
            raise ValueError('Non-finite coefficient')
        if alpha < 0 or beta < 0 or alpha+beta <= 0 or temperature <= 0:
            raise ValueError('Invalid focal weights or temperature')
        self.alpha=float(alpha);self.beta=float(beta);self.temperature=float(temperature)

    def forward(self, student, teacher, labels):
        if student.ndim!=2 or student.shape[1]!=4 or teacher.shape!=student.shape or len(student)==0:
            raise ValueError('Student and teacher must both be nonempty [B,4]')
        if labels.shape!=(len(student),) or labels.dtype!=torch.long:
            raise ValueError('Labels must be Long[B]')
        if not (student.device==teacher.device==labels.device):
            raise ValueError('Device mismatch')
        if not torch.isfinite(student).all() or not torch.isfinite(teacher).all():
            raise ValueError('Non-finite logits')
        if not ((labels>=0)&(labels<4)).all():
            raise ValueError('Invalid label')
        dtype=torch.float64 if student.dtype==torch.float64 else torch.float32
        with torch.autocast(student.device.type,enabled=False):
            old=teacher.detach().to(dtype)
            new=student.to(dtype)
            correct=(old.argmax(1)==labels).detach()
            weights=self.alpha+self.beta*correct.to(dtype)
            t=self.temperature
            lp_old=F.log_softmax(old/t,dim=1)
            lp_new=F.log_softmax(new/t,dim=1)
            per_sample=F.kl_div(lp_new,lp_old,reduction='none',log_target=True).sum(1)*(t*t)
            assert per_sample.shape==weights.shape==(len(student),)
            loss=(per_sample*weights).mean()
        if not torch.isfinite(loss):raise FloatingPointError('Non-finite protection loss')
        return loss,dict(per_sample_kl=per_sample,weights=weights.detach(),old_correct=correct)

class FitTeacherRegistry:
    """Allow only exact, label-consistent records in the locked fit pool."""
    def __init__(self,ids,labels,logits,allowed_fit_ids):
        ids=np.asarray(ids);labels=np.asarray(labels);logits=np.asarray(logits)
        if len(ids)==0 or len(set(ids))!=len(ids) or set(ids)!=set(allowed_fit_ids):
            raise ValueError('Teacher cache must exactly match locked fit IDs')
        if labels.shape!=(len(ids),) or logits.shape!=(len(ids),4) or not np.isfinite(logits).all():
            raise ValueError('Invalid teacher cache')
        self._index={str(r):i for i,r in enumerate(ids)}
        self._labels=labels.copy();self._logits=logits.copy()
        self._labels.setflags(write=False);self._logits.setflags(write=False)

    def batch(self,ids,labels,device='cpu'):
        if len(ids)!=len(labels):raise ValueError('Batch length mismatch')
        if any(str(r) not in self._index for r in ids):raise ValueError('Record outside locked fit pool')
        idx=[self._index[str(r)] for r in ids]
        target=np.asarray(labels,dtype=np.int64)
        if not np.array_equal(self._labels[idx],target):raise ValueError('Teacher/label order mismatch')
        return torch.from_numpy(self._logits[idx].copy()).to(device).detach()
