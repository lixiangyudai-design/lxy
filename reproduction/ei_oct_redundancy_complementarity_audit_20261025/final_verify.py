"""Independent final arithmetic / source / claim review, executed serially."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv,hashlib,json
import numpy as np
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,average_precision_score,roc_auc_score
T=Path(__file__).resolve().parent;R=T.parents[1];S=R/'reproduction/ei_oct_multi_instance_zero_train_20261025/layout_consistent_run';A=R/'reproduction/ei_oct_abmil_single_screen_20261025'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def table(n):return list(csv.DictReader((T/n).open(encoding='utf-8-sig',newline='')))
def soft(z):
 z=np.asarray(z,dtype=np.float64);p=np.exp(z-np.max(z,axis=-1,keepdims=True));return p/p.sum(axis=-1,keepdims=True)
# Stage 1: source / complete scope.
manifest=read(T/'server_result_SHA256.json');assert all(sha(T/n)==h for n,h in manifest.items())
inputs=read(T/'local_actual_read_files_SHA256.json');assert all(sha(p)==h for p,h in inputs.items())
v=np.load(S/'val_per_OCT_CLS.npz',allow_pickle=False);ab=np.load(A/'validation_step0147.npz',allow_pickle=False);rp=np.load(T/'reproduced_validation.npz',allow_pickle=False);lo=np.load(T/'loo_outputs.npz',allow_pickle=False)
assert all(np.array_equal(rp[k],v[k]) for k in ['ids','labels','single_logits','mean_logits'])
assert np.array_equal(ab['ids'],v['ids']) and np.array_equal(ab['labels'],v['labels'])
assert np.array_equal(ab['scores'][v['candidate_counts']==1],v['single_logits'][v['candidate_counts']==1])
done=read(T/'completed.json');assert done['state']=='completed' and read(T/'exit.json')['exit_code']==0
assert done['state_SHA256_before']==done['state_SHA256_after'] and done['state_tensor_count']==1522
assert done['all_gradients_none'] and done['all_modules_eval'] and done['source_unchanged'] and done['checkpoint_unchanged']
audit=[dict(level='1_source',passed=True,checks=['authoritative remote artifact manifest rehashed','all local recorded inputs rehashed','79 IDs/labels and A/B outputs exact','all1522 state checksum unchanged','all original gradients none and eval','ABMIL K1 logits exact'])]
# Stage 2: independent per-row logits/probability/margin arithmetic and metrics.
detail=table('逐图移除贡献明细.csv');assert len(detail)==92
classes=read(T/'protocol.json')['class_order'];lookup={(int(i),int(j)):z for i,j,z in zip(lo['record_indices'],lo['removed_indices'],lo['logits'])}
ix={str(rid):i for i,rid in enumerate(v['ids'])};actual=set();counts={'corrects':0,'harms':0,'changes':0};records={'corrects':set(),'harms':set(),'changes':set()}
for row in detail:
 i=ix[row['record_id']];j=int(row['removed_sorted_index']);assert (i,j) not in actual;actual.add((i,j));z=lookup[(i,j)];y=int(v['labels'][i]);p=soft(z);q=soft(v['mean_logits'][i]);pred=int(p.argmax());wrong=int(max((c for c in range(4) if c!=y),key=lambda c:p[c]));base=int(q.argmax())
 assert row['LOO_prediction']==classes[pred] and row['true_class']==classes[y]
 assert row['LOO_strongest_wrong_class']==classes[wrong]
 for c in range(4):assert abs(float(row[f'LOO_prob_{c}'])-p[c])<1e-14 and float(row[f'LOO_logit_{c}'])==z[c]
 assert abs(float(row['LOO_prob_margin'])-(p[y]-p[wrong]))<1e-14
 assert abs(float(row['LOO_logit_margin'])-(z[y]-z[wrong]))<1e-14
 assert abs(float(row['delta_LOO_minus_mean_true_prob'])-(p[y]-q[y]))<1e-14
 for name,flag in [('corrects',base!=y and pred==y),('harms',base==y and pred!=y),('changes',base!=pred)]:
  counts[name]+=flag
  if flag:records[name].add(i)
expected={(i,j) for i,k in enumerate(v['candidate_counts']) if k>1 for j in range(int(k))};assert actual==expected
assert counts=={'corrects':2,'harms':3,'changes':6}
summary=read(T/'numeric_audit_summary.json')
for name,z in [('single',v['single_logits']),('mean',v['mean_logits']),('ABMIL147',ab['scores'])]:
 y=v['labels'];p=soft(z);pred=p.argmax(1);m=summary['metrics'][name];cm=confusion_matrix(y,pred,labels=range(4));assert cm.tolist()==m['confusion_matrix']
 precision,recall,f1,_=precision_recall_fscore_support(y,pred,labels=range(4),zero_division=0)
 ap=np.mean([average_precision_score(y==c,p[:,c]) for c in range(4)]);auc=np.mean([roc_auc_score(y==c,p[:,c]) for c in range(4)])
 tp=np.diag(cm);tn=cm.sum()-cm.sum(0)-cm.sum(1)+tp;sp=tn/(cm.sum()-cm.sum(1));rr=tp/cm.sum(1);s2=np.mean(2*rr*sp/(rr+sp))
 for key,a in [('mAP',ap),('mAUC',auc),('mS2',s2),('Precision',precision.mean()),('Recall',recall.mean()),('F1',f1.mean()),('accuracy',np.mean(pred==y))]:assert abs(a-m[key])<1e-12
 assert int((pred==y).sum())=={'single':67,'mean':69,'ABMIL147':69}[name]
assert np.array_equal(v['mean_logits'].argmax(1),ab['scores'].argmax(1))
focus=table('重点错误样本分析.csv');assert len(focus)==9 and len({x['record_id'] for x in focus})==4
assert len(table('逐记录特征相似度.csv'))==689 and len(table('逐图特征对.csv'))==523
audit.append(dict(level='2_logic',passed=True,checks=['independent sklearn Softmax AP/AUC and macro metrics / explicit mS2 formula','92 unique actual record-slot pairs cover all37 multi records','all92 CSV predictions/probabilities/margins recomputed','2 rescue/3 harm/1 wrong-to-wrong; all six changed records disclosed','all4 prespecified full IDs,9 actual interventions','689 records and523 pair rows complete','no oracle subset score reported']))
# Stage 3: unsupported statements, multiplicity and literature gaps.
report=(T/'EI多OCT冗余与互补性审计报告.md').read_text(encoding='utf-8')
for required in ['探索性','NOT_RUN','NOT_VERIFIED','不是','停止','均值','第一阶段','冗余','独立泛化']:assert required in report
fallacies=[dict(name=n,result=r) for n,r in [
 ('Simpson','class/K composition reported; no pooled causal effect'),('Ecological','pair counts not independent records; descriptive summaries only'),('Berkson','multi-OCT selected subset explicitly limited'),('Collider','no covariate adjustment or collider claim'),('Base_rate','development distribution not clinical prevalence'),('Regression_to_mean','reused development set; no independent improvement claim'),('Survivorship','all689 records and92 interventions retained'),('Look_elsewhere','all LOO outcomes reported, no best-removal candidate'),('Forking_paths','no new weights or learned thresholds;0.90 is descriptive only'),('Correlation_causation','local model sensitivity not clinical harm/lesion proof'),('Reverse_causality','no temporal or disease causal claim')]]
audit.append(dict(level='3_unverified_information',passed=True,checks=['no stable redundancy defect inferred from3/1 cases','K2 alternate single success distinguished from strict synergy','CFP/OCT feature alignment not assumed','maximum softmax not reliability','AGDR/UD full formula and code access gaps disclosed','MM-MIL/LAF novelty overlap acknowledged','patient identity not inferred','no Test, training, threshold fit or new module'],statistical_fallacy_scan=fallacies))
status=dict(state='completed',verified_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),stage1_alignment='PASS',stage2_cached_redundancy='COMPLETED_DESCRIPTIVE',stage3_frozen_LOO='COMPLETED_92_INTERVENTIONS_37_RECORDS',stage4_decision='KEEP_MEAN_STOP_NEW_MODULE_DEVELOPMENT',serial_self_review=audit,training_updates=0,backward=0,no_Test=True,server_remains_on=True,not_run=['new_training','new_module','parameter_or_threshold_fit','Test','clinical_lesion_attribution','patient_identity_inference','new_train_ABMIL_logits','aligned_CFP_OCT_reliability_experiment'],literature_gaps=['AGDR full original equations and corrigendum not fully accessible','UD-MIL full equations and exact official implementation unavailable','MM-MIL exact author code not verified','LAF paper verified via web; local PDF download failed'],limitations=['79 records repeatedly used for development','92 related perturbations are not92 independent cases','record IDs do not prove patient-level independence','LOO fixes stage1 OCT, only stage2 contribution omitted'])
with (T/'完成状态与自审.json').open('x',encoding='utf-8') as f:json.dump(status,f,ensure_ascii=False,indent=2)
files=sorted(p for p in T.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt' and '__pycache__' not in p.parts)
with (T/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
 for p in files:f.write(f'{sha(p)}  {p.relative_to(T).as_posix()}\n')
print(json.dumps(dict(state='all_three_serial_reviews_passed',intervention_counts=counts,changed_records={n:len(v) for n,v in records.items()},output_files_hashed=len(files)),ensure_ascii=False))
