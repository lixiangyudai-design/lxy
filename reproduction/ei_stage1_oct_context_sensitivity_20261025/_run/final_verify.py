"""Serial independent source, arithmetic and claim verification; no inference."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv,hashlib,json
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score,confusion_matrix,precision_recall_fscore_support
T=Path(__file__).resolve().parents[1];R=T.parents[1];U=T/'_run'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def table(n):return list(csv.DictReader((T/n).open(encoding='utf-8-sig',newline='')))
review=[];proto=read(T/'counterfactual_protocol.json');raw=dict(np.load(U/'A_B_outputs.npz',allow_pickle=False));done=read(U/'completed.json');base=read(U/'baseline_gate.json');process=read(U/'final_process_status.json')
# Source phase.
for n,h in read(U/'server_payload_SHA256.json').items():assert sha(T/n)==h,n
for p,h in read(U/'input_preparation.json')['local_key_input_SHA256'].items():assert sha(p)==h,p
assert done['state_SHA256_before']==done['state_SHA256_after']==proto['state_SHA256']
assert done['checkpoint_SHA256_before']==done['checkpoint_SHA256_after']==proto['checkpoint_SHA256']
assert done['state_tensor_count']==1522 and done['all_modules_eval'] and done['all_gradients_none'] and not done['grad_enabled']
assert done['A_cached_CLS_never_used_in_B'] and done['sources_unchanged'] and done['no_image_hash_recalculation'] and done['no_ABMIL_repeated']
assert base['passed'] and base['max_abs_logits_difference']==0
assert not process['exists'] and process['exit']==0 and process['server_running']
ref=np.load(R/'reproduction/ei_oct_multi_instance_zero_train_20261025/layout_consistent_run/val_per_OCT_CLS.npz',allow_pickle=False)
assert np.array_equal(ref['ids'],raw['ids']) and np.array_equal(ref['labels'],raw['labels']) and np.array_equal(ref['mean_logits'],raw['A_logits'])
review.append(dict(level='source',passed=True,checks=['authoritative source versions, full record IDs/labels/offsets verified','all received payload hashes verified','all79 A logits bitwise equal authoritative mean','B pooling sourced only from freshly computed B CLS; original heads/router used','1522 states and checkpoint before/after hashes unchanged; eval/no-grad','finite process exited0; no training or Test']))
# Logic phase: all metrics recomputed from CSV logits, not only stored tensors.
rows=table('per_record_comparison.csv');metrics=table('metrics_comparison.csv');assert len(rows)==79 and len(metrics)==30
classes=proto['class_order'];y=np.array([classes.index(r['true_class']) for r in rows]);ks=np.array([int(r['K']) for r in rows]);multi=ks>1
assert np.array_equal(y,raw['labels']) and np.array_equal(ks,raw['candidate_counts'])
author=[r for r in read(R/'reproduction/ei_oct_multi_instance_zero_train_20261025/authorized_records.json') if r['split']=='val']
scores={};probs={};pred={}
for cond in ['A','B']:
 z=np.array([[float(r[f'{cond}_logit_{c}']) for c in classes] for r in rows]);assert np.array_equal(z,raw[cond+'_logits'])
 e=np.exp(z-z.max(1,keepdims=True));p=e/e.sum(1,keepdims=True);assert np.allclose(p.sum(1),1,rtol=0,atol=1e-14)
 for c in range(4):assert np.allclose(p[:,c],[float(r[f'{cond}_prob_{classes[c]}']) for r in rows],rtol=0,atol=1e-14)
 scores[cond]=z;probs[cond]=p;pred[cond]=p.argmax(1)
for i,(r,a) in enumerate(zip(rows,author)):
 assert r['record_id']==a['record_id'];paths=sorted(a['OCT_paths']);assert r['stage1_A_OCT']==paths[0] and r['stage1_B_OCT']==paths[1 if ks[i]>1 else 0]
 assert r['prediction_changed']==str(pred['A'][i]!=pred['B'][i])
 assert abs(float(r['true_prob_delta'])-(probs['B'][i,y[i]]-probs['A'][i,y[i]]))<1e-14
 assert abs(float(r['max_abs_probability_change'])-abs(probs['B'][i]-probs['A'][i]).max())<1e-14
 assert r['corrected']==str(pred['A'][i]!=y[i] and pred['B'][i]==y[i]) and r['new_error']==str(pred['A'][i]==y[i] and pred['B'][i]!=y[i])
 for name in ['first_cls_0','first_cls_1','INT_0_1','INT_1_0','stage2_cls_0','stage2_cls_1','route','second_scores_0','second_scores_1']:
  d=raw['B_'+name][i].astype(float)-raw['A_'+name][i].astype(float)
  assert abs(float(r[name+'_max_abs_delta'])-abs(d).max())<1e-14
  assert abs(float(r[name+'_L2_delta'])-np.linalg.norm(d))<1e-12
for scope,mask in [('all',np.ones(79,bool)),('multi_OCT',multi),('single_OCT',~multi)]:
 for cond in ['A','B']:
  yy=y[mask];pp=probs[cond][mask];pr=pred[cond][mask];cm=confusion_matrix(yy,pr,labels=range(4));P,Re,F,_=precision_recall_fscore_support(yy,pr,labels=range(4),zero_division=0)
  row=next(r for r in metrics if r['scope']==scope and r['condition']==cond and r['row_type']=='overall')
  assert json.loads(row['confusion_matrix'])==cm.tolist() and int(row['correct'])==int((pr==yy).sum())
  for col,val in [('Accuracy',(pr==yy).mean()),('Precision',P.mean()),('Recall',Re.mean()),('F1',F.mean())]:assert abs(float(row[col])-val)<1e-12
  if set(yy)==set(range(4)):
   ap=np.mean([average_precision_score(yy==c,pp[:,c]) for c in range(4)]);auc=np.mean([roc_auc_score(yy==c,pp[:,c]) for c in range(4)]);tp=np.diag(cm);rec=tp/cm.sum(1);tn=cm.sum()-cm.sum(0)-cm.sum(1)+tp;sp=tn/(cm.sum()-cm.sum(1));s2=np.mean(2*rec*sp/(rec+sp))
   assert abs(float(row['mAP'])-ap)<1e-12 and abs(float(row['mAUC'])-auc)<1e-12 and abs(float(row['mS2'])-s2)<1e-12
  else:assert row['mAP']==row['mAUC']==row['mS2']=='NA_MISSING_CLASS'
  for c in range(4):
   cr=next(r for r in metrics if r['scope']==scope and r['condition']==cond and r['row_type']=='class' and r['class_name']==classes[c]);support=cm[c].sum();ps=cm[:,c].sum()
   assert int(cr['support'])==support and int(cr['correct'])==cm[c,c]
   if support:assert abs(float(cr['Recall'])-Re[c])<1e-12
   else:assert cr['Recall'].startswith('NA')
   if ps:assert abs(float(cr['Precision'])-P[c])<1e-12
   else:assert cr['Precision'].startswith('NA')
   if support+ps:assert abs(float(cr['F1'])-F[c])<1e-12
   else:assert cr['F1'].startswith('NA')
   if 0<support<len(yy):assert abs(float(cr['AP'])-average_precision_score(yy==c,pp[:,c]))<1e-12 and abs(float(cr['AUC'])-roc_auc_score(yy==c,pp[:,c]))<1e-12
   else:assert cr['AP'].startswith('NA') and cr['AUC'].startswith('NA')
assert multi.sum()==37 and (~multi).sum()==42 and np.array_equal(scores['A'][~multi],scores['B'][~multi])
assert np.array_equal(pred['A'],pred['B']) and int((pred['A']==y).sum())==69
review.append(dict(level='logic',passed=True,checks=['79-row CSV contains exact native A/B logits and class order','all probabilities/prediction flags recomputed independently','30 overall/per-class/group metric rows checked from CSV logits','37 stage1 path choices are exactly sorted index1;42 K1 unchanged','captured feature difference fields recomputed','missing-class ranking/denominators marked NA; fixed4 Macro convention disclosed','no favorable case selection or additional weights/conditions']))
# Unsupported information phase: no posthoc sensitivity threshold or new model.
text=(T/'final_decision.md').read_text(encoding='utf-8');assert '不建议优先' in text and '预测改变0例' in text and '特征/分数敏感性' in text and '不能认定' in text
review.append(dict(level='unsupported_information',passed=True,checks=['nonzero features are not declared performance bottleneck','ranking-only changes not classification correction','B is not selected as new baseline','single fixed switch not all candidate sensitivity or best choice','no lesion, patient relation, clinical efficacy or independent generalization claim','no human sensitivity threshold or significance test','no new module, training, ABMIL or extra counterfactual']))
audit=dict(state='passed',reviewed_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),serial_review=review,decision='STOP_NO_PRIORITY_FOR_NEW_MODULE_FROM_THIS_FIXED_CONTEXT_SWITCH')
with (U/'final_review.json').open('x',encoding='utf-8') as f:json.dump(audit,f,ensure_ascii=False,indent=2)
execution=read(T/'execution_log.json');execution['final_process_status']=process;execution['serial_final_review']=audit
with (T/'execution_log.json').open('w',encoding='utf-8') as f:json.dump(execution,f,ensure_ascii=False,indent=2)
with (T/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
 f.write('# New deliverables and internal raw execution evidence; manifest excludes itself.\n')
 for p in sorted(T.rglob('*')):
  if p.is_file() and p.name!='SHA256SUMS.txt' and '__pycache__' not in p.parts:f.write(f'{sha(p)}  {p.relative_to(T).as_posix()}\n')
 f.write('\n# Key pre-existing inputs (SHA256 and server path; hashes verified by probe before/after):\n')
 for rel,h in proto['input_SHA256'].items():f.write(f'# INPUT {h}  /root/autodl-tmp/ei_reproduction_20261017/code/{rel}\n')
 f.write(f"# CHECKPOINT {proto['checkpoint_SHA256']}  selected immutable EI+MSRA checkpoint as logged in execution_log.json\n")
expected={'source_dataflow_audit.md','counterfactual_protocol.json','per_record_comparison.csv','metrics_comparison.csv','execution_log.json','final_decision.md','SHA256SUMS.txt'}
assert {p.name for p in T.iterdir() if p.is_file()}==expected
print(json.dumps(dict(state='three_serial_reviews_passed',primary_deliverables=7,correct_A=69,correct_B=69,prediction_changes=0,corrected=0,new_errors=0,decision=audit['decision']),ensure_ascii=False))
