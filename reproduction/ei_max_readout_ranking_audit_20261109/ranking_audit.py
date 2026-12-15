"""Fixed existing probabilities, all pair transitions and exact AP decomposition."""
from pathlib import Path
import json,hashlib,csv,time,importlib.util
import numpy as np
H=Path(__file__).resolve().parent;OLD=H.parent/'ei_patch_full_stream_objective_audit_20261109';T=time.monotonic();READ={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p,w=None):
 v=sha(p)
 if w is not None:assert v==w,str(p)
 READ[str(p)]=v;return p
def js(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def tab(n,rows):
 assert rows
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def prob(z):
 a=z.astype(float)-z.max(1,keepdims=True);p=np.exp(a);return p/p.sum(1,keepdims=True)
def order(a,b):return int(a>b)-int(a<b)
def ranks(s,i):return int(1+(s>s[i]).sum()),int((s>=s[i]).sum())
def ce(z,y):
 a=z.astype(float)-z.max(1,keepdims=True);return float((np.log(np.exp(a).sum(1))-a[np.arange(len(y)),y]).mean())
def main():
 track(H/'protocol.json');track(H/'ranking_audit.py');master=track(OLD/'FINAL_SHA256SUMS.txt');pins={}
 for line in master.read_text(encoding='utf-8').splitlines():
  hs,n=line.split('  ',1);pins[n]=hs
 for n in ['BASE.npz','MAX_FULL.npz','metrics.json','decision.json','summary.json']:track(OLD/n,pins[n])
 source=H.parent/'ei_patch_dual_stream_ablation_20261109/single_label_metrics.py';track(source,'8a6baefa2336f7f9cdc4b78c1660c428c7ebc598ae289d5882de61ca415fad37')
 spec=importlib.util.spec_from_file_location('unified_metrics',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);names=list(m.CLASS_NAMES)
 a={}
 for n in ['BASE','MAX_FULL']:
  with np.load(OLD/(n+'.npz'),allow_pickle=False) as z:a[n]={k:z[k].copy() for k in z.files}
 ids=a['BASE']['ids'];y=a['BASE']['labels'];z0=a['BASE']['logits'];z1=a['MAX_FULL']['logits'];assert len(y)==122 and np.array_equal(a['MAX_FULL']['ids'],ids) and np.array_equal(a['MAX_FULL']['labels'],y)
 p0=prob(z0);p1=prob(z1);pred0=z0.argmax(1);pred1=z1.argmax(1);ok0=pred0==y;ok1=pred1==y
 assert int(ok0.sum())==110 and int(ok1.sum())==116 and not np.any(ok0&~ok1)
 fixed=~ok0&ok1;assert fixed.sum()==6
 oldmetrics=json.loads((OLD/'metrics.json').read_text(encoding='utf-8'));r0=m.evaluate(z0,y)['metrics']['softmax'];r1=m.evaluate(z1,y)['metrics']['softmax']
 assert r0==oldmetrics['BASE'] and r1==oldmetrics['MAX_FULL']
 positive_rows=[];negative_rows=[];pair_rows=[];class_rows=[];pair_groups=[];record_rows=[];score_rows=[];valid=[]
 for c,cl in enumerate(names):
  pos=np.where(y==c)[0];neg=np.where(y!=c)[0];newbad=0;newgood=0;total0=0.;total1=0.;ct0=[];ct1=[]
  for i in range(len(y)):
   rank0=ranks(p0[:,c],i);rank1=ranks(p1[:,c],i)
   score_rows.append(dict(id=str(ids[i]),label=int(y[i]),class_name=names[y[i]],evidence_class=cl,is_positive=bool(y[i]==c),baseline_probability=float(p0[i,c]),max_probability=float(p1[i,c]),probability_delta=float(p1[i,c]-p0[i,c]),baseline_rank_best=rank0[0],baseline_rank_worst=rank0[1],max_rank_best=rank1[0],max_rank_worst=rank1[1],classification_fixed=bool(fixed[i]),baseline_prediction=int(pred0[i]),max_prediction=int(pred1[i])))
  for i in pos:
   rank0=ranks(p0[:,c],i);rank1=ranks(p1[:,c],i)
   precision0=float(np.sum(p0[pos,c]>=p0[i,c])/np.sum(p0[:,c]>=p0[i,c]));precision1=float(np.sum(p1[pos,c]>=p1[i,c])/np.sum(p1[:,c]>=p1[i,c]));ct0.append(precision0/len(pos));ct1.append(precision1/len(pos))
   positive_rows.append(dict(class_name=cl,id=str(ids[i]),baseline_prediction=int(pred0[i]),max_prediction=int(pred1[i]),classification_fixed=bool(fixed[i]),still_misclassified=bool(not ok1[i]),baseline_score=float(p0[i,c]),max_score=float(p1[i,c]),baseline_rank_best=rank0[0],baseline_rank_worst=rank0[1],max_rank_best=rank1[0],max_rank_worst=rank1[1],rank_change=rank1[0]-rank0[0],baseline_negatives_above=int(np.sum(p0[neg,c]>p0[i,c])),max_negatives_above=int(np.sum(p1[neg,c]>p1[i,c])),baseline_precision_at_score=precision0,max_precision_at_score=precision1,baseline_AP_contribution_pp=100*precision0/len(pos),max_AP_contribution_pp=100*precision1/len(pos),AP_contribution_delta_pp=100*(precision1-precision0)/len(pos)))
   for j in neg:
    o0=order(p0[i,c],p0[j,c]);o1=order(p1[i,c],p1[j,c]);q0=(1-o0)/2;q1=(1-o1)/2;total0+=q0;total1+=q1
    change='worsened' if q1>q0 else 'improved' if q1<q0 else 'unchanged'
    newbad+=int(q1>q0);newgood+=int(q1<q0)
    pair_rows.append(dict(class_name=cl,positive_id=str(ids[i]),negative_id=str(ids[j]),negative_true_class=names[y[j]],baseline_positive_probability=float(p0[i,c]),baseline_negative_probability=float(p0[j,c]),max_positive_probability=float(p1[i,c]),max_negative_probability=float(p1[j,c]),baseline_order=o0,max_order=o1,baseline_error_credit=q0,max_error_credit=q1,change=change,positive_classification_fixed=bool(fixed[i]),negative_classification_fixed=bool(fixed[j]),involves_fixed_sample=bool(fixed[i] or fixed[j]),positive_still_misclassified=bool(not ok1[i]),negative_still_misclassified=bool(not ok1[j])))
  for j in neg:
   rank0=ranks(p0[:,c],j);rank1=ranks(p1[:,c],j);bad0=int(np.sum(p0[j,c]>p0[pos,c]));bad1=int(np.sum(p1[j,c]>p1[pos,c]))
   negative_rows.append(dict(class_name=cl,id=str(ids[j]),true_class=names[y[j]],baseline_prediction=int(pred0[j]),max_prediction=int(pred1[j]),classification_fixed=bool(fixed[j]),baseline_wrong_class_score=float(p0[j,c]),max_wrong_class_score=float(p1[j,c]),wrong_class_score_delta=float(p1[j,c]-p0[j,c]),baseline_rank_best=rank0[0],max_rank_best=rank1[0],baseline_positives_below=bad0,max_positives_below=bad1,positives_below_delta=bad1-bad0))
  ap0=float(sum(ct0));ap1=float(sum(ct1));auc0=1-total0/(len(pos)*len(neg));auc1=1-total1/(len(pos)*len(neg))
  assert abs(ap0-r0['class_AP'][c])<1e-12 and abs(ap1-r1['class_AP'][c])<1e-12
  assert abs(auc0-r0['class_AUC'][c])<1e-12 and abs(auc1-r1['class_AUC'][c])<1e-12
  class_rows.append(dict(class_name=cl,positives=len(pos),negatives=len(neg),baseline_AP=100*ap0,max_AP=100*ap1,AP_delta_pp=100*(ap1-ap0),macro_mAP_delta_contribution_pp=25*(ap1-ap0),baseline_AUC=100*auc0,max_AUC=100*auc1,AUC_delta_pp=100*(auc1-auc0),positive_negative_pairs=len(pos)*len(neg),baseline_inversion_credit=total0,max_inversion_credit=total1,new_worsened_pairs=newbad,new_improved_pairs=newgood,baseline_correct=int(((y==c)&ok0).sum()),max_correct=int(((y==c)&ok1).sum()),baseline_probability_tie_pairs=int(np.sum(p0[pos,c,None]==p0[neg,c])),max_probability_tie_pairs=int(np.sum(p1[pos,c,None]==p1[neg,c]))))
 for c,cl in enumerate(names):
  for change in ['worsened','improved','unchanged']:
   for flag in [False,True]:
    rr=[r for r in pair_rows if r['class_name']==cl and r['change']==change and r['involves_fixed_sample']==flag]
    pair_groups.append(dict(class_name=cl,change=change,involves_classification_fix=flag,count=len(rr)))
 for i,rid in enumerate(ids):
  row=dict(id=str(rid),label=int(y[i]),class_name=names[y[i]],baseline_prediction=int(pred0[i]),max_prediction=int(pred1[i]),fixed=bool(fixed[i]),new_error=bool(ok0[i] and not ok1[i]),still_error=bool(not ok1[i]),baseline_true_probability=float(p0[i,y[i]]),max_true_probability=float(p1[i,y[i]]))
  for c,cl in enumerate(names):row['baseline_probability_'+cl]=float(p0[i,c]);row['max_probability_'+cl]=float(p1[i,c])
  record_rows.append(row)
 tab('classwise_ranking_metrics.csv',class_rows);tab('positive_AP_contributions.csv',positive_rows);tab('negative_score_ranking.csv',negative_rows);tab('all_positive_negative_pairs.csv',pair_rows);tab('pair_changes_vs_six_corrections.csv',pair_groups);tab('per_record_classification_and_probabilities.csv',record_rows);tab('all_class_probability_ranks.csv',score_rows)
 tab('worsened_and_improved_pairs.csv',[r for r in pair_rows if r['change']!='unchanged'])
 tab('input_SHA256.csv',[dict(path=p,sha256=h) for p,h in READ.items()])
 js('metrics.json',dict(BASE=r0,MAX_FULL=r1))
 js('completion.json',dict(state='completed',N=122,class_order=names,input_SHA256=READ,inputs_unchanged=all(sha(p)==h for p,h in READ.items()),original_predictions_exact=True,AP_from_positive_contributions_verified=True,AUC_from_all_pair_orders_verified=True,pair_count=len(pair_rows),classification_fixes=int(fixed.sum()),classification_new_errors=int((ok0&~ok1).sum()),optimizer_instances=0,updates=0,forward=0,Test_access=False,validation79_access=False,elapsed_seconds=time.monotonic()-T,next='Analyze complete tables and STOP, no training'))
 print(json.dumps(dict(classwise=class_rows,pair_transitions=[r for r in pair_groups if r['change']!='unchanged']),ensure_ascii=False))
if __name__=='__main__':main()
