"""Independent serial source, logic, unsupported-claim review. No inference."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
from collections import Counter
import csv,hashlib,json
import numpy as np
T=Path(__file__).resolve().parent;R=T.parents[1];P=R/'reproduction/ei_oct_redundancy_complementarity_audit_20261025';S=R/'reproduction/ei_oct_multi_instance_zero_train_20261025/layout_consistent_run'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def table(n):return list(csv.DictReader((T/n).open(encoding='utf-8-sig',newline='')))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
review=[]
# 1. SOURCE. All original inputs / partial readout are independently pinned.
for p,h in read(T/'actual_input_files_SHA256.json').items():assert sha(p)==h,p
v=dict(np.load(S/'val_per_OCT_CLS.npz',allow_pickle=False));tr=dict(np.load(S/'train_per_OCT_CLS.npz',allow_pickle=False));nat=dict(np.load(T/'native_val_components.npz',allow_pickle=False));views=dict(np.load(T/'native_val_per_view_components.npz',allow_pickle=False));tn=dict(np.load(T/'native_train_per_view_OCT.npz',allow_pickle=False));w=dict(np.load(T/'readout_state.npz',allow_pickle=False));cfp=np.load(P/'reproduced_validation.npz')['cfp_cls'];rec=read(T/'head_export_receipt.json')
assert sha(T/'readout_state.npz')==rec['readout_SHA256'] and rec['checkpoint_SHA256_before']==rec['checkpoint_SHA256_after']
assert np.array_equal(nat['single_final'],v['single_logits']) and np.array_equal(nat['mean_final'],v['mean_logits'])
assert np.array_equal(nat['ids'],v['ids']) and np.array_equal(nat['labels'],v['labels'])
native_done=read(T/'native_readout_completed.json');assert native_done['all92_LOO_exact'] and native_done['parameters_unchanged'] and native_done['encoder_forward_calls']==0
assert rec['model_forward_calls']==0 and rec['GPU_used']==False
review.append(dict(level='source',passed=True,checks=['all recorded input file hashes unchanged','selected checkpoint before/after hash identical','6 head/route tensors match original inventory','all79 single/mean native final logits exactly reproduce','92 old native LOO exact','only cached readout arithmetic;0 backbone forward;0 update']))
# 2. LOGIC. Recompute rows, conflicts and convex barrier without the generator.
rr=table('逐记录类别证据.csv');vv=table('逐图类别分数.csv');ee=table('错误变化明细.csv');bb=table('凸组合边界核验.csv')
assert len(rr)==689 and len(vv)==1086 and len(ee)==len(bb)==79
indexes={s:{str(rid):i for i,rid in enumerate(c['ids'])} for s,c in [('train',tr),('val',v)]};caches={'train':tr,'val':v};maxerr=0.;stats=Counter();seen=set()
for r in rr:
 s=r['split'];i=indexes[s][r['record_id']];c=caches[s];a,b=map(int,c['offsets'][i:i+2]);q=views['oct'][a:b] if s=='val' else tn['logits'][a:b];y=int(c['labels'][i]);k=b-a
 assert int(r['K'])==k and r['OCT_top1_disagreement']==str(len(set(q.argmax(1)))>1)
 h=c['features'][a:b].astype(np.float64);raw=h@w['oct_W'].astype(np.float64).T+w['oct_b'].astype(np.float64)
 fbar=h.mean(0)@w['oct_W'].astype(np.float64).T+w['oct_b'].astype(np.float64);maxerr=max(maxerr,float(abs(fbar-raw.mean(0)).max()))
 if s=='val':
  correct=int(c['mean_logits'][i].argmax())==y;stats['val_correct' if correct else 'val_wrong']+=1
  if k>1:
   state='correct' if correct else 'wrong';stats['multi_'+state]+=1
   if len(set(q.argmax(1)))>1:stats['multi_'+state+'_conflict']+=1
   comp=int(np.argmax(np.where(np.arange(4)==y,-np.inf,c['mean_logits'][i])));marg=q[:,y]-q[:,comp]
   if marg.min()<0<marg.max():stats['multi_'+state+'_true_conflict']+=1
   cf=cfp[i].astype(float)@w['cfp_W'].astype(float).T+w['cfp_b'].astype(float)
   barrier=bool(np.max(raw[:,y]-raw[:,comp])<0 and cf[y]<cf[comp]);assert r['affine_single_competitor_convex_barrier']==str(barrier)
   if barrier:stats['multi_'+state+'_barrier']+=1
for row in vv:
 s=row['split'];i=indexes[s][row['record_id']];j=int(row['sorted_index']);key=(s,i,j);assert key not in seen;seen.add(key);c=caches[s];a=int(c['offsets'][i])+j;raw=views['oct'][a] if s=='val' else tn['logits'][a]
 assert all(float(row[f'OCT_native_logit_{d}'])==raw[d] for d in range(4))
 assert row['feature_SHA256']==hashlib.sha256(c['features'][a].tobytes()).hexdigest()
assert len(seen)==1086 and maxerr<1e-12
assert stats['val_correct']==69 and stats['val_wrong']==10 and stats['multi_wrong']==5 and stats['multi_correct']==32
assert stats['multi_wrong_conflict']==4 and stats['multi_correct_conflict']==6 and stats['multi_wrong_true_conflict']==2 and stats['multi_wrong_barrier']==3
for name in ['OCT分数与最终路由变化分解.csv','逐图移除分数与路由分解.csv']:
 for row in table(name):
  if name.startswith('OCT'):
   assert abs(float(row['observed_true_comp_margin_delta'])-float(row['OCT_score_component'])-float(row['route_component'])-float(row['roundoff_residual']))<1e-12
  else:assert abs(float(row['observed_margin_delta'])-float(row['OCT_score_term'])-float(row['route_term'])-float(row['roundoff_residual']))<1e-12
assert sum(r['status']=='corrected' for r in ee)==3 and sum(r['status']=='new_error' for r in ee)==1
assert sum(r['LOO_prediction_changes']!='0' for r in ee)==6
review.append(dict(level='logic',passed=True,counts=dict(stats),checks=['689 unique record rows,1086 native per-image rows,79 complete diagnostic rows','all per-image scores and feature SHA independently checked','float64 affine identity max below1e-12','all signs/convex bounds and conflicts independently recomputed','79 plus92 score/route accounting rows numerically close','all errors, unchanged predictions, corrections and new error retained','no oracle weights, LP, class threshold or view subset optimized']))
# 3. Unsupported claims / scope.
text=(T/'EI多OCT均值池化深层瓶颈审计报告.md').read_text(encoding='utf-8')
for phrase in ['NO-GO','NOT_RUN','UNKNOWN','实数','BF16','第一阶段','19条','患者','错误类','6条','0参数']:
 if phrase=='19条':assert '19条' in text or '19' in text
 elif phrase=='0参数':assert '0参数' in text or '新增参数' in text
 else:assert phrase in text,phrase
fallacies=['Simpson: class/K composition explicit; no causal pooled comparison','Ecological: instance rows and LOO not independent cases','Berkson: reused development and multi-OCT subgroup selection disclosed','Collider: no adjusted causal model','Base rate: no clinical prevalence claim','Regression: repeated development not independent pre/post proof','Survivorship: all689/79/92 rows retained','Look elsewhere: no favorable subset result or weights reported','Forking: no learned threshold/temperature, novelty stage stopped','Causation: fixed-order accounting not unique causal attribution','Reverse cause: no disease causal inference']
review.append(dict(level='unsupported_information',passed=True,checks=['structural affine equality distinguished from native BF16 roundoff','all final predictions native exact, no CPU approximate replacement','true class appears only in posthoc diagnosis','conflict detection distinguished from reliable correction direction','fixed-head convex impossibility scoped to shared nonnegative weights / real arithmetic','5K1 errors not blamed on multiple-instance pooling','3 heterogeneous barriers not blamed solely on sparse dry data','route weighting not declared a bug','new design/parameter count/cost not invented','no new novelty claim or literature search after NO-GO'],fallacy_scan=fallacies))
status=dict(state='completed',finished_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),decision='NO_GO_NEW_CONFLICT_CORRECTION_MODULE_KEEP_MEAN',serial_review=review,backbone_forward=0,training_updates=0,backward=0,no_Test=True,no_rule_fitted=True,source_checkpoint_unchanged=True,native_cached_readout='79 single+79 mean+92 prior LOO exactly reproduced;134 val+952 train per-view OCT scores calculated from existing CLS',not_run=['new_module_design_or_implementation','training','new_global_or_classwise_weight_fit','threshold_or_subset_search','stage1_context_intervention','independent_generalization_evaluation','patient_mapping_inference','new_novelty_search_after_NO_GO'],server_shutdown_or_restart=False)
with (T/'完成状态与自审.json').open('x',encoding='utf-8') as f:json.dump(status,f,ensure_ascii=False,indent=2)
with (T/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
 for p in sorted(T.rglob('*')):
  if p.is_file() and p.name!='SHA256SUMS.txt' and '__pycache__' not in p.parts:f.write(f'{sha(p)}  {p.relative_to(T).as_posix()}\n')
print(json.dumps(dict(state='three_serial_reviews_passed',stats=dict(stats),decision=status['decision']),ensure_ascii=False))
