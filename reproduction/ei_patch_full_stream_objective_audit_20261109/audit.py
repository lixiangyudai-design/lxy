from pathlib import Path
import numpy as np,json,hashlib,csv,importlib.util,time
H=Path(__file__).resolve().parent;OLD=H.parent/'ei_patch_dual_stream_ablation_20261109';V=OLD/'verified_download';START=time.monotonic();INPUTS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p,w=None):
 h=sha(p)
 if w is not None:assert h==w,str(p)
 INPUTS[str(p)]=h;return p
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ce(z,y,w=None):
 z=z.astype(float);a=z-z.max(1,keepdims=True);l=np.log(np.exp(a).sum(1))-a[np.arange(len(y)),y]
 return float(l.mean() if w is None else np.sum(w[y]*l)/w[y].sum())
def main():
 track(H/'protocol.json');track(H/'audit.py');master=track(OLD/'RESULT_SHA256SUMS.txt');pins={}
 for line in master.read_text(encoding='utf-8').splitlines():
  h,p=line.split('  ',1);pins[str(Path(p))]=h
 for p in [V/'branch_increments.npz',OLD/'single_label_metrics.py',OLD/'split_locked.json',OLD/'readouts.py',V/'completed.json']:
  track(p,pins[str(p)])
 receipt=json.loads((V/'completed.json').read_text());assert receipt['state']=='completed' and receipt['original115_logits_exact']
 spec=importlib.util.spec_from_file_location('unified',OLD/'single_label_metrics.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 split=json.loads((OLD/'split_locked.json').read_text());w=1/np.array(split['fit_class_counts'],dtype=float)
 with np.load(V/'branch_increments.npz',allow_pickle=False) as z:ids=z['ids'];y=z['labels'];base=z['baseline_logits'];db=z['delta_mean'];dm=z['delta_max']
 assert len(ids)==122 and ids.tolist()==split['holdout_ids'] and base.shape==db.shape==dm.shape==(122,4)
 Z=dict(BASE=base,MEAN_HALF=base+.5*db,MAX_HALF=base+.5*dm,MEAN_FULL=base+db,MAX_FULL=base+dm,DUAL=base+.5*(db+dm))
 for n,old in [('BASE','BASE'),('MEAN_HALF','MEAN_ONLY_HALF'),('MAX_HALF','MAX_ONLY_HALF'),('DUAL','DUAL_HALF')]:
  p=V/(old+'.npz');track(p,pins[str(p)])
  with np.load(p,allow_pickle=False) as z:assert np.array_equal(ids,z['ids']) and np.array_equal(y,z['labels']) and np.array_equal(Z[n],z['logits'])
 means=(Z['MEAN_FULL'].astype(float)+Z['MAX_FULL'].astype(float))*.5
 avg_error=float(np.abs(means-Z['DUAL']).max());assert avg_error<5e-6 and np.array_equal(means.argmax(1),Z['DUAL'].argmax(1))
 metrics={};rows=[];classrows=[];pred={n:z.argmax(1) for n,z in Z.items()};bok=pred['BASE']==y
 for n,z in Z.items():
  r=m.evaluate(z,y)['metrics']['softmax'];metrics[n]=r;ok=pred[n]==y
  correction=(z.astype(float)-base);centered=correction-correction.mean(1,keepdims=True)
  rows.append(dict(condition=n,correct=int(ok.sum()),N=122,**{k:100*r[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},fixed_vs_base=int((~bok&ok).sum()),new_vs_base=int((bok&~ok).sum()),CE=ce(z,y),classweighted_CE=ce(z,y,w),centered_increment_L2_mean=float(np.linalg.norm(centered,axis=1).mean()),centered_increment_L2_max=float(np.linalg.norm(centered,axis=1).max())))
  for c,name in enumerate(m.CLASS_NAMES):classrows.append(dict(condition=n,Class=name,N=int((y==c).sum()),correct=int(((y==c)&ok).sum()),AP=100*r['class_AP'][c],AUC=100*r['class_AUC'][c],Precision=100*r['class_precision'][c],Recall=100*r['recall'][c],F1=100*r['class_F1'][c],confusion_row=json.dumps(r['confusion_matrix'][c])))
  with (H/(n+'.npz')).open('xb') as f:np.savez_compressed(f,ids=ids,labels=y,logits=z)
 table('comparison_metrics.csv',rows);table('per_class_metrics.csv',classrows);save('metrics.json',metrics)
 cases=[]
 for i,rid in enumerate(ids):
  a=dict(id=str(rid),label=int(y[i]),class_name=m.CLASS_NAMES[y[i]])
  for n,z in Z.items():
   other=z[i].copy();other[y[i]]=-np.inf;a[n+'_prediction']=int(pred[n][i]);a[n+'_true_vs_other_margin']=float(z[i,y[i]]-other.max());a[n+'_correct']=bool(pred[n][i]==y[i])
   for c in range(4):a[n+'_logit_'+str(c)]=float(z[i,c])
  cases.append(a)
 table('per_sample_changes.csv',cases)
 fullmean=pred['MEAN_FULL']==y;fullmax=pred['MAX_FULL']==y;dual=pred['DUAL']==y
 contrasts=[]
 for a,b in [('MEAN_FULL','MEAN_HALF'),('MAX_FULL','MAX_HALF'),('DUAL','MEAN_FULL'),('DUAL','MAX_FULL')]:
  ao=pred[a]==y;bo=pred[b]==y
  contrasts.append(dict(condition=a,reference=b,predictions_changed=int((pred[a]!=pred[b]).sum()),fixes=int((~bo&ao).sum()),new_errors=int((bo&~ao).sum())))
 table('paired_contrasts.csv',contrasts)
 summary=dict(full_mean_correct=int(fullmean.sum()),full_max_correct=int(fullmax.sum()),both_full_correct=int((fullmean&fullmax).sum()),mean_full_unique=int((fullmean&~fullmax).sum()),max_full_unique=int((fullmax&~fullmean).sum()),both_full_wrong=int((~fullmean&~fullmax).sum()),dual_loses_full_mean_correct=int((fullmean&~dual).sum()),dual_loses_full_max_correct=int((fullmax&~dual).sum()),DUAL_vs_average_of_FULL_max_abs_error=avg_error)
 assert not np.any(fullmean&fullmax&~dual),'Convex average changed a common correct decision'
 save('summary.json',summary);save('completion.json',dict(state='completed',input_hashes=INPUTS,inputs_unchanged=all(sha(p)==v for p,v in INPUTS.items()),full_streams_are_actual_training_outputs=True,new_lambda_search=False,updates=0,forward_model=0,no_Test=True,no79=True,elapsed_seconds=time.monotonic()-START))
 print(json.dumps(dict(metrics=rows,summary=summary,paired=contrasts),ensure_ascii=False))
if __name__=='__main__':main()
