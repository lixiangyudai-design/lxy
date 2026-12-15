"""One fixed four-way offline comparison. No model forward or fitted choices."""
from pathlib import Path
import csv,json,hashlib,importlib.util,time,datetime
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent.parent;start=time.monotonic()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
 assert rows
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
a=load(H/'input_pack.npz');f=load(H/'feature_median_scores.npz');receipt=json.loads((H/'head_arithmetic_receipt.json').read_text())
assert sha(H/'feature_median_scores.npz')==receipt['result_sha256'] and sha(H/'input_pack.npz')==receipt['input_pack_sha256']
assert all(all(x.values()) for x in receipt['native_single_and_mean_checks'].values())
assert np.array_equal(f['ids'],a['ids']) and np.array_equal(f['labels'],a['labels'])
manifest=json.loads((H/'input_manifest.json').read_text());assert all(sha(v['path'])==v['sha256'] for v in manifest.values())
spec=importlib.util.spec_from_file_location('metrics',manifest['metrics']['path']);mm=importlib.util.module_from_spec(spec);spec.loader.exec_module(mm)
classes=list(mm.CLASS_NAMES);assert classes==['no_amd','dry_amd','pcv','wet_amd']
def median(x):
 s=np.sort(x,axis=0);k=len(x);return s[k//2] if k%2 else (s[k//2-1]+s[k//2])/2
def fuse(o):return a['mean_cfp']*a['mean_route'][:,0,None]+o*a['mean_route'][:,1,None]
assert np.array_equal(fuse(a['mean_oct']),a['mean_final'])
raw=[];center=[];drows=[];views=[]
for i,(lo,hi) in enumerate(zip(a['offsets'][:-1],a['offsets'][1:])):
 o=a['native_per_view_OCT_scores'][lo:hi].astype(np.float64);e=o-o.mean(1,keepdims=True)
 dr=median(o)-o.mean(0);dc=median(e)-e.mean(0)
 assert np.array_equal(median(o),np.median(o,axis=0)) and np.array_equal(median(e),np.median(e,axis=0))
 if hi-lo<=2:assert np.array_equal(dr,np.zeros(4)) and np.array_equal(dc,np.zeros(4))
 raw.append(a['mean_oct'][i]+dr.astype(np.float32));center.append(a['mean_oct'][i]+dc.astype(np.float32))
 r=dict(record_id=str(a['ids'][i]),K=int(hi-lo),true_class=classes[a['labels'][i]])
 for c in range(4):r[f'raw_delta_{c}']=float(dr[c]);r[f'centered_delta_{c}']=float(dc[c]);r[f'feature_median_OCT_{c}']=float(f['OCT_scores'][i,c])
 drows.append(r)
 for j in range(len(o)):
  r=dict(record_id=str(a['ids'][i]),sorted_index=j,K=len(o))
  r.update({f'logit_{c}':float(o[j,c]) for c in range(4)});r.update({f'centered_logit_{c}':float(e[j,c]) for c in range(4)});views.append(r)
raw=np.array(raw,dtype=np.float32);center=np.array(center,dtype=np.float32)
models=dict(MEAN=a['mean_final'],RAW_SCORE_MEDIAN=fuse(raw),FEATURE_MEDIAN=fuse(f['OCT_scores']),CENTERED_SCORE_MEDIAN=fuse(center))
assert np.array_equal(models['CENTERED_SCORE_MEDIAN'],a['centered_reference'])
for name,z in models.items():assert np.array_equal(z[a['counts']<=2],a['mean_final'][a['counts']<=2]),name
metrics={name:mm.evaluate(z,a['labels'])['metrics']['softmax'] for name,z in models.items()}
pred={name:z.argmax(1) for name,z in models.items()};probs={}
for name,z in models.items():
 x=z.astype(np.float64);p=np.exp(x-x.max(1,keepdims=True));probs[name]=p/p.sum(1,keepdims=True)
y=a['labels'];bp=pred['MEAN'];single=a['single_final'].argmax(1);rows=[];classrows=[];groups=[];samples=[];pairs=[]
for name,m in metrics.items():
 p=pred[name];fix=(bp!=y)&(p==y);harm=(bp==y)&(p!=y)
 rows.append(dict(condition=name,**{k:m[k]*100 for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},correct=int((p==y).sum()),corrected_vs_mean=int(fix.sum()),new_errors_vs_mean=int(harm.sum()),corrected_vs_single=int(((single!=y)&(p==y)).sum()),new_errors_vs_single=int(((single==y)&(p!=y)).sum()),dry_to_wet=int(((y==1)&(p==3)).sum()),pcv_to_wet=int(((y==2)&(p==3)).sum())))
 for c,cl in enumerate(classes):classrows.append(dict(condition=name,class_name=cl,support=m['class_support'][c],AP=m['class_AP'][c]*100,AUC=m['class_AUC'][c]*100,Precision=m['class_precision'][c]*100,Recall=m['recall'][c]*100,F1=m['class_F1'][c]*100,confusion_row=json.dumps(m['confusion_matrix'][c])))
 for group,mask in [('K1',a['counts']==1),('K2',a['counts']==2),('Kge3',a['counts']>=3),('all_multi',a['counts']>1)]:
  groups.append(dict(condition=name,group=group,n=int(mask.sum()),correct=int((p[mask]==y[mask]).sum()),accuracy=float((p[mask]==y[mask]).mean()*100),prediction_changes_vs_mean=int(((p!=bp)&mask).sum()),corrected_vs_mean=int((fix&mask).sum()),new_errors_vs_mean=int((harm&mask).sum())))
for i,rid in enumerate(a['ids']):
 r=dict(record_id=str(rid),true_class=classes[y[i]],K=int(a['counts'][i]),EI_MSRA_single_prediction=classes[single[i]])
 for name in models:
  p=pred[name][i];r[name+'_prediction']=classes[p];r[name+'_correct']=bool(p==y[i]);r[name+'_corrected_vs_mean']=bool(bp[i]!=y[i] and p==y[i]);r[name+'_new_error_vs_mean']=bool(bp[i]==y[i] and p!=y[i]);r[name+'_true_minus_other_prob']=float(probs[name][i,y[i]]-np.delete(probs[name][i],y[i]).max())
  for c in range(4):r[name+f'_logit_{c}']=float(models[name][i,c]);r[name+f'_prob_{c}']=float(probs[name][i,c])
 samples.append(r)
names=list(models)
for i,A in enumerate(names):
 for B in names[i+1:]:
  pairs.append(dict(A=A,B=B,logits_bitwise_equal=bool(np.array_equal(models[A],models[B])),max_abs_logit_diff=float(np.max(np.abs(models[A]-models[B]))),max_abs_probability_diff=float(np.max(np.abs(probs[A]-probs[B]))),prediction_differences=int((pred[A]!=pred[B]).sum()),B_corrects_A=int(((pred[A]!=y)&(pred[B]==y)).sum()),B_harms_A=int(((pred[A]==y)&(pred[B]!=y)).sum()),mAP_B_minus_A_pp=(metrics[B]['mAP']-metrics[A]['mAP'])*100,mAUC_B_minus_A_pp=(metrics[B]['mAUC']-metrics[A]['mAUC'])*100))
table('四组固定离线完整指标.csv',rows);table('四类指标与混淆矩阵.csv',classrows);table('全部79例逐样本对照.csv',samples);table('候选数量分组.csv',groups);table('两两方法差异.csv',pairs);table('逐记录修正量.csv',drows);table('逐图原始与中心化分数.csv',views)
changed=[r for i,r in enumerate(samples) if any(pred[n][i]!=bp[i] for n in names)];
if changed:table('全部预测变化明细.csv',changed)
with (H/'four_way_outputs.npz').open('xb') as f:np.savez_compressed(f,ids=a['ids'],labels=y,counts=a['counts'],**models)
# A deterministic algebra sanity check: per-image common class offsets do not alter centered evidence.
synthetic=np.array([[9.,2.,1.,0.],[0.,4.,3.,2.],[1.,0.,8.,2.]])
shift=np.array([[100.],[-20.],[6.]])
ec=synthetic-synthetic.mean(1,keepdims=True);es=(synthetic+shift)-(synthetic+shift).mean(1,keepdims=True)
sanity=dict(centered_median_shift_error=float(np.max(abs(median(ec)-median(es)))),raw_median_shift_is_common_class_constant=bool(np.allclose(median(synthetic+shift)-median(synthetic),(median(synthetic+shift)-median(synthetic))[0])))
assert sanity['centered_median_shift_error']<1e-12
assert all(sha(v['path'])==v['sha256'] for v in manifest.values())
save('comparison_results.json',dict(state='completed',time=datetime.datetime.now().astimezone().isoformat(),seconds=time.monotonic()-start,metrics=metrics,summary=rows,pairwise=pairs,checks=dict(native_replay_exact=True,centered_live_reference_exact=True,all66_lowK_exact=True,input_sources_unchanged=True,classes_and_ids_aligned=True,fixed_mean_routes_and_CFP=True),synthetic_algebra_only=sanity,no_training=True,no_backbone=True,no_Test=True,next='STOP; no selection/search or automatic followup'))
print(json.dumps(rows,ensure_ascii=False))
