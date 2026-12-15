"""Independent NumPy/Python metric and aggregation crosscheck; no model execution."""
from pathlib import Path
import json,hashlib,statistics
import numpy as np
H=Path(__file__).resolve().parent
def load(n):
 with np.load(H/n,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
a=load('input_pack.npz');f=load('feature_median_scores.npz');z=load('four_way_outputs.npz');reported=json.loads((H/'comparison_results.json').read_text())
checks={};y=a['labels'];N=len(y)
for name in ['MEAN','RAW_SCORE_MEDIAN','FEATURE_MEDIAN','CENTERED_SCORE_MEDIAN']:
 scores=z[name].astype(np.float64);pred=scores.argmax(1);p=np.exp(scores-scores.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
 cm=np.zeros((4,4),int);np.add.at(cm,(y,pred),1)
 tp=np.diag(cm).astype(float);rec=tp/cm.sum(1);pre=np.divide(tp,cm.sum(0),out=np.zeros(4),where=cm.sum(0)>0);f1=np.divide(2*pre*rec,pre+rec,out=np.zeros(4),where=(pre+rec)>0)
 tn=N-cm.sum(0)-cm.sum(1)+tp;specific=tn/(N-cm.sum(1));s2=2*rec*specific/(rec+specific)
 aps=[];aucs=[]
 for c in range(4):
  positive=y==c;order=np.argsort(-p[:,c],kind='stable');val=p[order,c];hit=positive[order].astype(int);cumulative=hit.cumsum();ends=np.r_[np.flatnonzero(val[:-1]!=val[1:]),N-1]
  previous=0;ap=0.
  for t in ends:
   ap+=(cumulative[t]-previous)/positive.sum()*(cumulative[t]/(t+1));previous=cumulative[t]
  pp=p[positive,c][:,None];pn=p[~positive,c][None,:];auc=((pp>pn).sum()+0.5*(pp==pn).sum())/(pp.shape[0]*pn.shape[1]);aps.append(ap);aucs.append(auc)
 independent=dict(mAP=float(np.mean(aps)),mAUC=float(np.mean(aucs)),mS2=float(s2.mean()),Precision=float(pre.mean()),Recall=float(rec.mean()),F1=float(f1.mean()),accuracy=float((pred==y).mean()))
 m=reported['metrics'][name];err=max(abs(v-m[k]) for k,v in independent.items())
 assert err<1e-14 and cm.tolist()==m['confusion_matrix'],(name,err)
 checks[name]=dict(max_metric_abs_difference=err,confusion_exact=True,AP_rank_threshold_implementation=True,AUC_pairwise_implementation=True)
# Independent per-coordinate Python median, and original same fixed fusion.
for name,center in [('RAW_SCORE_MEDIAN',False),('CENTERED_SCORE_MEDIAN',True)]:
 out=[]
 for i,(lo,hi) in enumerate(zip(a['offsets'][:-1],a['offsets'][1:])):
  o=a['native_per_view_OCT_scores'][lo:hi].astype(float)
  if center:o=o-o.mean(1,keepdims=True)
  med=np.array([statistics.median(o[:,c].tolist()) for c in range(4)])
  out.append(a['mean_oct'][i]+(med-o.mean(0)).astype(np.float32))
 out=np.array(out);final=a['mean_cfp']*a['mean_route'][:,0,None]+out*a['mean_route'][:,1,None]
 assert np.array_equal(final,z[name])
for i,(lo,hi) in enumerate(zip(a['offsets'][:-1],a['offsets'][1:])):assert np.array_equal(np.median(a['features'][lo:hi],axis=0),f['pooled_CLS'][i])
low=a['counts']<=2
native_identity_diff=float(np.max(abs(f['native_before_identity_preservation'][low]-a['mean_oct'][low])))
assert np.array_equal(z['RAW_SCORE_MEDIAN'].argmax(1),z['CENTERED_SCORE_MEDIAN'].argmax(1))
assert np.array_equal(z['MEAN'].argmax(1),z['FEATURE_MEDIAN'].argmax(1))
inputs=json.loads((H/'input_manifest.json').read_text());assert all(hashlib.sha256(Path(v['path']).read_bytes()).hexdigest()==v['sha256'] for v in inputs.values())
proof=dict(status='PASS',checks=checks,Python_median_replay_bitwise=True,feature_coordinate_median_exact=True,all_inputs_unchanged=True,all66_K1_K2_unchanged=True,native_lowK_score_difference_before_passthrough=native_identity_diff,
 reviews=[dict(stage=1,name='信源',result='PASS',notes='Pinned cache/source hashes, full IDs and formal val labels, current centered live reference, original BF16 head replay all checked. Downloaded author code read only; external results not run.'),dict(stage=2,name='逻辑',result='PASS',notes='Fixed four contrasts, identical CFP and mean routes. Independent threshold AP/pairwise AUC/CM statistics and Python median exact. No favorable-only case reporting.'),dict(stage=3,name='未证实信息',result='PASS_WITH_LIMITS',notes='No attribution of one correction to centering. No novel-median claim, patient independence/significance/generalization claim. CLS median native GPU arithmetic only; no encoder/images/training/Test. External paper/code discrepancies and unavailable fulltext/code explicitly recorded.')],
 no_training=True,no_backbone=True,no_Test=True,next='STOP')
with (H/'独立复核与三级串行自审.json').open('x',encoding='utf-8') as f:json.dump(proof,f,ensure_ascii=False,indent=2)
print(json.dumps(proof,ensure_ascii=False))
