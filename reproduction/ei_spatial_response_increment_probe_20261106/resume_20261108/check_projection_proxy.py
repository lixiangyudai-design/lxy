"""Descriptive proxy check only; no fitted rules, thresholds or new model."""
from pathlib import Path
import json,numpy as np
H=Path(__file__).resolve().parent.parent;D=H/'failure_analysis_20261108'
with np.load(H/'verified_download/train_spatial_maps.npz',allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
with np.load(H/'train_source_outputs.npz',allow_pickle=False) as z:split={k:z[k].copy() for k in ['fit_indices','holdout_indices']}
f=a['CFP_maps'].astype(np.float64).mean((2,3));o=a['OCT_maps'].astype(np.float64).mean((2,3));ob=np.stack([o[int(lo):int(hi)].mean(0) for lo,hi in zip(a['offsets'][:-1],a['offsets'][1:])])
rows=[]
for name,ix in [('fit488',split['fit_indices']),('internal122',split['holdout_indices'])]:
 for branch,proxy,real in [('CFP',f,a['CFP_logits']),('OCT',ob,a['OCT_mean_logits'])]:
  y=a['labels'][ix];p=proxy[ix].argmax(1);q=real[ix].argmax(1)
  rows.append(dict(split=name,branch=branch,N=len(ix),mean_patch_projection_argmax_correct=int((p==y).sum()),native_CLS_argmax_correct=int((q==y).sum()),proxy_class_counts=np.bincount(p,minlength=4).tolist(),class_recall=[float((p[y==c]==c).mean()) for c in range(4)]))
out=dict(rows=rows,interpretation='Untrained mean-patch class-direction projection is only a diagnostic proxy;not a new classifier candidate,not calibrated disease evidence. No inference about all local feature information.',updates=0,model_forwards=0,Test_access=False)
with (D/'projection_proxy_check.json').open('x',encoding='utf-8') as file:json.dump(out,file,ensure_ascii=False,indent=2)
print(json.dumps(out))
