"""Parameter-free OCT score aggregation; no label or reliability input."""
import torch
from torch import nn

class CenteredMedianEvidence(nn.Module):
    def forward(self, native_mean_scores, per_record_scores):
        if native_mean_scores.ndim != 2 or native_mean_scores.shape[1] != 4:
            raise ValueError('Expected native mean OCT scores [B,4]')
        if len(per_record_scores) != len(native_mean_scores):
            raise ValueError('Each record must have its own nonempty [K,4] bag')
        output=[]
        with torch.autocast(native_mean_scores.device.type,enabled=False):
            for base,bag in zip(native_mean_scores,per_record_scores):
                if bag.ndim!=2 or bag.shape[1]!=4 or bag.shape[0]<1 or bag.device!=base.device:
                    raise ValueError('Invalid per-record score bag')
                if not torch.isfinite(bag).all() or not torch.isfinite(base).all():
                    raise ValueError('Non-finite scores')
                # FP64 matches the precommitted offline arithmetic; even median
                # averages both middle values rather than taking lower median.
                o=bag.double();e=o-o.mean(dim=1,keepdim=True);ordered=e.sort(dim=0).values;k=len(e)
                median=ordered[k//2] if k%2 else (ordered[k//2-1]+ordered[k//2])/2
                adjustment=median-e.mean(dim=0)
                if k<=2 and torch.count_nonzero(adjustment).item()!=0:
                    raise RuntimeError('K1/K2 identity violation')
                # Original head remains BF16 under autocast; keep correction FP32
                # to reproduce the audited offline fusion without re-quantizing it.
                output.append(base.float()+adjustment.float())
        result=torch.stack(output)
        if result.shape!=native_mean_scores.shape or not torch.isfinite(result).all():
            raise RuntimeError('Invalid corrected OCT score output')
        return result
