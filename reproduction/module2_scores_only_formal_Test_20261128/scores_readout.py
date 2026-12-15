"""Frozen score-only extension to Module 2. No fit or new feature extraction."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from median_readout import CenteredMedianEvidence

PCV,WET=2,3


class Module2ScoreReadout(nn.Module):
    def __init__(self, trained_path):
        super().__init__()
        self.median = CenteredMedianEvidence()
        weights=json.loads(Path(trained_path).read_text(encoding="utf-8-sig"))
        assert weights["train_n"]==103
        self.mean,self.scale = self._normalizer(weights["scalers"]["common"])
        self.square_mean,self.square_scale = self._normalizer(weights["scalers"]["square"])
        head=weights["heads"]["scores_only"]
        self.coef=np.asarray(head["coef"],dtype=np.float64)
        self.intercept=float(head["intercept"])
        assert self.coef.shape==(32,) and np.isfinite(self.coef).all() and np.isfinite(self.intercept)

    @staticmethod
    def _normalizer(value):
        mean=np.asarray(value["mean"],dtype=np.float64)
        scale=np.asarray(value["scale"],dtype=np.float64)
        assert mean.shape==scale.shape==(16,) and np.isfinite(mean).all() and np.isfinite(scale).all() and (scale>0).all()
        return mean,scale

    @torch.inference_mode()
    def forward(self, cfp, mean_oct, per_view, route, *, enabled=True, diagnostics=False):
        corrected=self.median(mean_oct,per_view)
        return self.from_corrected(cfp,corrected,per_view,route,enabled=enabled,diagnostics=diagnostics)

    @torch.inference_mode()
    def from_corrected(self, cfp, corrected, per_view, route, *, enabled=True, diagnostics=False):
        baseline=(torch.stack((cfp.float(),corrected),dim=1)*route.unsqueeze(-1)).sum(1)
        assert baseline.dtype==torch.float32 and baseline.shape==(len(per_view),4)
        committed=torch.zeros(len(baseline),dtype=torch.bool,device=baseline.device)
        eligible=torch.zeros_like(committed)
        result=baseline
        dual=[i for i,bag in enumerate(per_view) if bag.shape[0]==2] if enabled else []
        if dual:
            ix=torch.as_tensor(dual,device=baseline.device)
            x=torch.cat((cfp[ix].float(),corrected[ix],torch.stack([per_view[i][0] for i in dual]).float(),
                         torch.stack([per_view[i][1] for i in dual]).float()),dim=1).cpu().numpy().astype(np.float64)
            x=(x-self.mean)/self.scale
            z=np.concatenate((x,(x**2-self.square_mean)/self.square_scale),axis=1)
            delta=z@self.coef + self.intercept
            raw=baseline[ix].cpu().numpy().astype(np.float64)
            order=np.argsort(-raw,axis=1,kind="stable")
            ordered=np.take_along_axis(raw,order,axis=1)
            entry=((np.sort(order[:,:2],axis=1)==[PCV,WET]).all(1)
                & (ordered[:,0]>ordered[:,1]) & (ordered[:,1]>ordered[:,2]))
            margin=raw[:,PCV]-raw[:,WET]+delta
            mass=np.logaddexp(raw[:,PCV],raw[:,WET])
            scores=raw.copy()
            scores[:,PCV]=mass-np.logaddexp(0,-margin)
            scores[:,WET]=mass-np.logaddexp(0,margin)
            candidate=scores.argmax(1)
            stored=scores.astype(np.float32)
            accepted=entry & (candidate!=order[:,0]) & (np.abs(margin)>1e-12) & np.isin(candidate,(PCV,WET))
            accepted &= stored.argmax(1)==candidate
            eligible[ix]=torch.from_numpy(entry).to(baseline.device)
            committed[ix]=torch.from_numpy(accepted).to(baseline.device)
            if accepted.any():
                result=baseline.clone()
                result[committed]=torch.from_numpy(stored[accepted]).to(baseline.device)
        return (result,dict(original=baseline,oct_logits=corrected,proposed=eligible,committed=committed)) if diagnostics else result
