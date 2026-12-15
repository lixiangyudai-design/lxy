"""Compare only the required fixed-old-head margins; no model execution."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def cs(n,rows):
    with (HERE/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

done=json.loads((HERE/'verified_download/completed.json').read_text(encoding='utf-8'))
assert done['status']=='PASS_FIT488_FROZEN_ONLY' and done['updates']==0
fit=[load(HERE/'verified_download'/f'{k}.npz') for k in ['S_SINGLE','M_MEAN']]
for proof in done['proofs']:assert hashlib.sha256((HERE/'verified_download'/(proof['arm']+'.npz')).read_bytes()).hexdigest()==proof['output_SHA256']
dev=load(ROOT/'reproduction/ei_oct_cls_head_cross_readout_20261117/verified_download/four_oct_readouts.npz')
datasets=[('fit488',fit[0]['ids'],fit[0]['labels'],fit[0]['fixed_head_OCT'],fit[1]['fixed_head_OCT']),
          ('dev122',dev['ids'],dev['labels'],dev['HA_WA'],dev['HB_WA'])]
assert np.array_equal(fit[0]['ids'],fit[1]['ids']) and np.array_equal(fit[0]['labels'],fit[1]['labels'])
assert not(set(fit[0]['ids'])&set(dev['ids']))
summary=[];detail=[];names=['no_amd','dry_amd','pcv','wet_amd']
for split,ids,y,a,b in datasets:
    for c in range(4):
        ix=np.flatnonzero(y==c);other=2 if c==3 else 3 if c in (1,2) else None
        for axis in ['true_minus_strongest_other']+(['wet_minus_pcv' if c==3 else 'dry_minus_wet' if c==1 else 'pcv_minus_wet'] if other is not None else []):
            if axis=='true_minus_strongest_other':
                aa=a[ix].astype(float).copy();bb=b[ix].astype(float).copy();aa[:,c]=-np.inf;bb[:,c]=-np.inf
                ma=a[ix,c].astype(float)-aa.max(1);mb=b[ix,c].astype(float)-bb.max(1)
            else:ma=a[ix,c].astype(float)-a[ix,other].astype(float);mb=b[ix,c].astype(float)-b[ix,other].astype(float)
            delta=mb-ma;pa=a[ix].argmax(1);pb=b[ix].argmax(1)
            summary.append(dict(split=split,class_name=names[c],axis=axis,N=len(ix),old_correct=int((pa==c).sum()),new_correct=int((pb==c).sum()),old_margin_mean=float(ma.mean()),new_margin_mean=float(mb.mean()),delta_mean=float(delta.mean()),delta_median=float(np.median(delta)),decreased=int((delta<0).sum()),increased=int((delta>0).sum()),unchanged=int((delta==0).sum()),corrected=int(((pa!=c)&(pb==c)).sum()),new_errors=int(((pa==c)&(pb!=c)).sum())))
            for k,i in enumerate(ix):detail.append(dict(split=split,record_id=str(ids[i]),true_class=names[c],axis=axis,old_margin=float(ma[k]),new_margin=float(mb[k]),delta=float(delta[k]),old_prediction=names[pa[k]],new_prediction=names[pb[k]]))
cs('固定旧头逐类边际对比.csv',summary);cs('逐记录边际变化.csv',detail)
wet=[r for r in summary if r['class_name']=='wet_amd' and r['axis']=='wet_minus_pcv']
interpretation='BOTH_FIT_AND_DEV_MEAN_MARGIN_DECREASE' if all(r['delta_mean']<0 for r in wet) else 'FIT_IMPROVES_DEV_DECLINES' if wet[0]['delta_mean']>=0 and wet[1]['delta_mean']<0 else 'MIXED_OR_NO_COMMON_DECLINE'
with (HERE/'conclusion.json').open('x',encoding='utf-8') as f:json.dump(dict(status='COMPLETE_FIXED_HEAD_TRAIN_DEV_MARGIN_CHECK',wet=wet,interpretation=interpretation,updates=0,Test=False,no_new_training=True,limits='resize-only inference on fitted records, not training-time augmentation gradients; dev reused; patient mapping unknown'),f,indent=2)
print(json.dumps(dict(wet=wet,interpretation=interpretation)))
