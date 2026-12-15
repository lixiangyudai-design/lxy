"""Generate the requested A/B tables and decision, only from actual outputs."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv,hashlib,importlib.util,json
import numpy as np
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,average_precision_score,roc_auc_score
T=Path(__file__).resolve().parents[1];R=T.parents[1];U=T/'_run';TZ=timezone(timedelta(hours=8))
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def savecsv(name,rows):
 with (T/name).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def js(p,d):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2)
def sm(z):
 x=np.asarray(z,dtype=np.float64);e=np.exp(x-x.max(-1,keepdims=True));return e/e.sum(-1,keepdims=True)
protocol=read(T/'counterfactual_protocol.json');manifest=read(U/'server_payload_SHA256.json')
assert all(sha(T/n)==h for n,h in manifest.items())
done=read(U/'completed.json');base=read(U/'baseline_gate.json');assert done['state']=='completed' and base['passed'] and read(U/'exit.json')['exit_code']==0 and not (U/'failed.json').exists()
assert done['multi_records_success']==37 and done['all_parameters_and_buffers_unchanged'] and done['A_cached_CLS_never_used_in_B']
z=dict(np.load(U/'A_B_outputs.npz',allow_pickle=False));ref=dict(np.load(R/'reproduction/ei_oct_multi_instance_zero_train_20261025/layout_consistent_run/val_per_OCT_CLS.npz',allow_pickle=False))
assert np.array_equal(z['ids'],ref['ids']) and np.array_equal(z['labels'],ref['labels']) and np.array_equal(z['A_logits'],ref['mean_logits'])
classes=protocol['class_order'];y=z['labels'];K=z['candidate_counts'];multi=K>1
records=[r for r in read(R/'reproduction/ei_oct_multi_instance_zero_train_20261025/authorized_records.json') if r['split']=='val']
assert [r['record_id'] for r in records]==z['ids'].tolist()
probs={c:sm(z[c+'_logits']) for c in ['A','B']};preds={c:p.argmax(1) for c,p in probs.items()}
assert np.array_equal(z['A_logits'][~multi],z['B_logits'][~multi])
features=['first_cls_0','first_cls_1','INT_0_1','INT_1_0','stage2_cls_0','stage2_cls_1','first_scores_0','first_scores_1','second_scores_0','second_scores_1','route']
differences={};sensitivity={}
for name in features:
 diff=z['B_'+name].astype(float)-z['A_'+name].astype(float);flat=diff.reshape(79,-1);baseflat=z['A_'+name].astype(float).reshape(79,-1)
 ma=np.max(abs(flat),1);l2=np.linalg.norm(flat,axis=1);relative=l2/np.maximum(np.linalg.norm(baseflat,axis=1),1e-30)
 differences[name]=(ma,l2,relative)
 sensitivity[name]=dict(multi_records=37,bitwise_different_records=int(np.count_nonzero(ma[multi])),max_abs_min=float(ma[multi].min()),max_abs_median=float(np.median(ma[multi])),max_abs_mean=float(ma[multi].mean()),max_abs_max=float(ma[multi].max()),L2_min=float(l2[multi].min()),L2_median=float(np.median(l2[multi])),L2_max=float(l2[multi].max()))
rows=[]
for i,r in enumerate(records):
 paths=sorted(r['OCT_paths']);ap=int(preds['A'][i]);bp=int(preds['B'][i]);yy=int(y[i]);pd=probs['B'][i]-probs['A'][i]
 row=dict(record_id=r['record_id'],true_class=classes[yy],K=int(K[i]),stage1_A_OCT=paths[0],stage1_B_OCT=paths[1] if K[i]>1 else paths[0],stage2_all_OCT_paths=json.dumps(paths),
 execution_status='B_counterfactual_completed' if multi[i] else 'K1_skipped_identical_condition_reuse_A',A_prediction=classes[ap],B_prediction=classes[bp],prediction_changed=ap!=bp,A_correct=ap==yy,B_correct=bp==yy,corrected=ap!=yy and bp==yy,new_error=ap==yy and bp!=yy,
 A_true_prob=float(probs['A'][i,yy]),B_true_prob=float(probs['B'][i,yy]),true_prob_delta=float(pd[yy]),max_abs_probability_change=float(abs(pd).max()),max_abs_logits_change=float(abs(z['B_logits'][i]-z['A_logits'][i]).max()),
 OCT_per_view_B_vs_A_max_abs=float(z['OCT_per_view_B_vs_A_max_abs'][i]) if multi[i] else 'NOT_RECOMPUTED_K1',
 A_CFP_route=float(z['A_route'][i,0]),B_CFP_route=float(z['B_route'][i,0]),A_OCT_route=float(z['A_route'][i,1]),B_OCT_route=float(z['B_route'][i,1]))
 for c in range(4):
  for cond in ['A','B']:row[f'{cond}_logit_{classes[c]}']=float(z[cond+'_logits'][i,c]);row[f'{cond}_prob_{classes[c]}']=float(probs[cond][i,c])
 for name,(ma,l2,rel) in differences.items():row[name+'_max_abs_delta']=float(ma[i]);row[name+'_L2_delta']=float(l2[i]);row[name+'_relative_L2_delta']=float(rel[i])
 rows.append(row)
savecsv('per_record_comparison.csv',rows)
spec=importlib.util.spec_from_file_location('unified_metrics',R/'reproduction/demo_metric_audit_20261022/single_label_metrics.py');metric=importlib.util.module_from_spec(spec);spec.loader.exec_module(metric)
metricrows=[];allmetrics={};groupcounts={}
for scope,mask in [('all',np.ones(79,dtype=bool)),('multi_OCT',multi),('single_OCT',~multi)]:
 groupcounts[scope]={}
 for cond in ['A','B']:
  yy=y[mask];p=probs[cond][mask];pr=preds[cond][mask];cm=confusion_matrix(yy,pr,labels=range(4));tp=cm.diagonal().astype(float);support=cm.sum(1);predsupport=cm.sum(0)
  pp,rr,ff,_=precision_recall_fscore_support(yy,pr,labels=range(4),zero_division=0)
  m=metric.evaluate(z[cond+'_logits'][mask],yy)['metrics']['softmax'] if set(yy)==set(range(4)) else None
  groupcounts[scope][cond]=dict(N=len(yy),correct=int((yy==pr).sum()),confusion_matrix=cm.tolist(),recall=[float(tp[c]/support[c]) if support[c] else 'NA_NO_POSITIVE' for c in range(4)])
  if scope=='all':allmetrics[cond]=m
  common=dict(scope=scope,condition=cond,row_type='overall',class_name='ALL',N=len(yy),support=len(yy),correct=int((yy==pr).sum()),Accuracy=float((yy==pr).mean()),
   mAP=m['mAP'] if m else 'NA_MISSING_CLASS',mAUC=m['mAUC'] if m else 'NA_MISSING_CLASS',mS2=m['mS2'] if m else 'NA_MISSING_CLASS',Precision=float(pp.mean()),Recall=float(rr.mean()),F1=float(ff.mean()),AP='NA_OVERALL',AUC='NA_OVERALL',confusion_matrix=json.dumps(cm.tolist()),
   convention='Softmax ranking; overall P/R/F1 fixed4 Macro zero_division0; absent-class ranking/mS2 undefined; fractions0..1')
  metricrows.append(common)
  for c in range(4):
   both=0<support[c]<len(yy);tn=cm.sum()-predsupport[c]-support[c]+tp[c];sp=tn/(cm.sum()-support[c]) if cm.sum()>support[c] else None;rec=tp[c]/support[c] if support[c] else None
   s2=2*rec*sp/(rec+sp) if rec is not None and sp is not None and rec+sp>0 else (0. if rec is not None and sp is not None else 'NA_MISSING_POSITIVE_OR_NEGATIVE')
   r=dict(common,row_type='class',class_name=classes[c],support=int(support[c]),correct=int(tp[c]),Accuracy='NA_CLASS',mAP='NA_CLASS',mAUC='NA_CLASS',mS2=s2,
          Precision=float(pp[c]) if predsupport[c] else 'NA_NO_PREDICTED_POSITIVE',Recall=float(rr[c]) if support[c] else 'NA_NO_POSITIVE',F1=float(ff[c]) if support[c]+predsupport[c] else 'NA_NO_POSITIVE_OR_PREDICTION',
          AP=float(average_precision_score(yy==c,p[:,c])) if both else 'NA_MISSING_POSITIVE_OR_NEGATIVE',AUC=float(roc_auc_score(yy==c,p[:,c])) if both else 'NA_MISSING_POSITIVE_OR_NEGATIVE',convention='per-class undefined denominator is NA; overall Macro keeps unified zero_division0 convention; fractions0..1')
   metricrows.append(r)
savecsv('metrics_comparison.csv',metricrows)
changed=[r for r in rows if r['prediction_changed']];corrected=[r for r in rows if r['corrected']];harmed=[r for r in rows if r['new_error']]
summary=dict(all_metrics=allmetrics,group_counts=groupcounts,prediction_changes=len(changed),corrected=len(corrected),new_errors=len(harmed),changed_records=[r['record_id'] for r in changed],sensitivity_multi=sensitivity)
js(U/'analysis_summary.json',summary)
def step(n,state,evidence):return dict(step=n,state=state,evidence=evidence)
start=read(U/'started.json');controls=read(U/'B_controls.json')
execution=dict(state='completed',scope='one frozen stage1 sorted OCT index0 versus index1 on79 development records',steps=[
 step('source_dependency_gate','PASS','source_dataflow_audit.md, pinned source hashes'),step('formal_val_ID_label_offsets','PASS','79 exact formal record IDs/labels;37 multi42 single'),
 step('A_all79_bitwise_gate','PASS',base),step('B_fixed_second','COMPLETED',dict(success=37,failed=0,skipped_K1=42,all_B_means_from_B_features=True)),
 step('immutability','PASS',dict(state_before=done['state_SHA256_before'],state_after=done['state_SHA256_after'],checkpoint_before=done['checkpoint_SHA256_before'],checkpoint_after=done['checkpoint_SHA256_after'],state_tensors=done['state_tensor_count'],all_eval=done['all_modules_eval'],all_grads_none=done['all_gradients_none'])),
 step('independent_output_metrics','COMPLETED','per_record_comparison.csv and metrics_comparison.csv; independent final verification retained in _run')],
 started_Beijing=datetime.fromtimestamp(start['time_unix'],TZ).isoformat(),finished_Beijing=datetime.fromtimestamp(done['time_unix'],TZ).isoformat(),wall_seconds=done['wall_seconds'],B_seconds_including_final_checks=done['B_seconds_including_final_checks'],
 total_model_forward_calls=done['forward_calls'],B_candidate_forward_calls=done['B_candidate_forward_calls'],GPU=done['GPU'],peak_allocated_bytes=done['peak_allocated_bytes'],peak_reserved_bytes=done['peak_reserved_bytes'],cpu_peak_rss_KiB=done['cpu_peak_rss_KiB'],
 errors=[],optimizer_created=False,training_updates=0,backward=0,no_Test=True,no_training_data_read=True,no_ABMIL_repeated=True,no_image_hash_recalculation=True,
 input_SHA256=protocol['input_SHA256'],checkpoint_SHA256=protocol['checkpoint_SHA256'],
 exact_execution=dict(command='/root/autodl-tmp/ei_reproduction_20261017/venv/bin/python -u reproduction/ei_stage1_oct_context_sensitivity_20261025/_run/run_once.py',launcher='ordinary finite subprocess; not an agent',inference='original full EI forward, BF16 SDPA batch8; source files never edited',pooling='A authoritative cached mean; B freshly recomputed B candidate CLS mean, no A cached tensor fed into B'),
 single_record_handling='42 K1 records have identical A/B rule; A reused for controls, mixed-batch padding checked exact, not claimed as42 independent B interventions',
 input_reads=dict(original_A_images='79 formal val selected CFP/OCT pairs',additional_B_reads=controls['additional_image_reads'],all_image_hashes='prior image audit reused; no raw image hashes recalculated'),
 runtime_file_tracking='explicit scientific inputs and selected checkpoint are hashed; interpreter/library binary files not exhaustively traced',
 special_transport_note='authorized existing SSH bridge may append connection receipts; no old experimental source/checkpoint/prediction/report modified')
js(T/'execution_log.json',execution)
tabletext='| 条件 | mAP% | mAUC% | mS2% | Macro P% | Macro R% | Macro F1% | Accuracy% | 正确数 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
for cond,m in allmetrics.items():tabletext+='|'+cond+'|'+'|'.join(f'{m[key]*100:.6f}' for key in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'])+f"|{round(m['accuracy']*79)}/79|\n"
recalltext='| 类别 | A召回% | B召回% | 变化pp |\n|---|---:|---:|---:|\n'
drops=[]
for c,name in enumerate(classes):
 a=allmetrics['A']['recall'][c];b=allmetrics['B']['recall'][c];recalltext+=f'|{name}|{a*100:.6f}|{b*100:.6f}|{(b-a)*100:+.6f}|\n'
 if b<a:drops.append(name)
sens='| 实测量（37条多图） | 逐值不相等记录数 | 每记录max绝对差：min / median / max | L2：min / median / max |\n|---|---:|---|---|\n'
for name,d in sensitivity.items():sens+=f"|{name}|{d['bitwise_different_records']}/37|{d['max_abs_min']:.8g} / {d['max_abs_median']:.8g} / {d['max_abs_max']:.8g}|{d['L2_min']:.8g} / {d['L2_median']:.8g} / {d['L2_max']:.8g}|\n"
changes='| 完整正式记录ID | 真实类 | A→B | 真类概率变化 | 类型 |\n|---|---|---|---:|---|\n'
for r in changed:changes+=f"|{r['record_id']}|{r['true_class']}|{r['A_prediction']}→{r['B_prediction']}|{r['true_prob_delta']:+.8f}|{'纠错' if r['corrected'] else '新增错误' if r['new_error'] else '错误类别变化'}|\n"
if not changed:changes='无类别预测变化；不制造空案例或有利样本。全部79行概率/分数及零类别变化标记均已保留。'
if not changed:
 decision='不建议优先把这一不一致作为下一项创新开发切入点。'
 reasoning='固定切换的类别预测没有改变。即使下游特征、logits或排序指标有变化，也只支持特征/分数敏感性，不能认定它造成当前分类错误。'
else:
 decision='值得保留为后续确认输入上下文稳定性的研究问题；当前不足以批准新模块或替换基线。'
 reasoning='固定切换已改变类别预测，说明第一阶段上下文可影响决策；但只有一种预固定切换、同一批反复开发的79例，不能据此认定过度敏感、稳定收益或可行创新。必须同时看纠错与新增错误，不能把B当作已经选出的更好模型。'
mdtext=f'''# 第一阶段OCT上下文敏感性：最终判断

**{decision}** 本轮到此停止，不训练、不开发模块、不更换当前A基线。

## 1. 核验与执行范围

A基线79例的完整ID、标签顺序、四类logits与`layout_consistent_run/val_per_OCT_CLS.npz`中的`mean_logits`逐值相同，最大差0。通过后才运行B：37条多图成功、0失败；42条单图不干预，沿用同条件A输出。所有K1在混合批中的数值填充也核对相等，不把无干预的沿用结果称为新的独立实验。

仅这一项B：第一阶段OCT从排序第0张改为第1张，第二阶段仍使用全部原候选的算术均值。B的每个聚合CLS均由B自身的原完整前向重新计算；INT、CFP、MSRA、原分类头和route自然运行，没有把A缓存拼进B，没有手工替换route。没有重新提取全训练/验证A缓存，没有重做图像哈希或ABMIL。

## 2. 总体与类别取舍

{tabletext}

预测改变{len(changed)}例，纠正{len(corrected)}例、新增错误{len(harmed)}例，净正确数变化{len(corrected)-len(harmed):+d}例。多图子集A为{groupcounts['multi_OCT']['A']['correct']}/37，B为{groupcounts['multi_OCT']['B']['correct']}/37；单图子集均为{groupcounts['single_OCT']['A']['correct']}/42。

37条多图的真类概率变化范围为{min(r['true_prob_delta'] for r in rows if r['K']>1):+.9f}至{max(r['true_prob_delta'] for r in rows if r['K']>1):+.9f}；任意类别概率最大绝对变化{max(r['max_abs_probability_change'] for r in rows if r['K']>1):.9f}，最大logit变化{max(r['max_abs_logits_change'] for r in rows if r['K']>1):.9f}。这里只报告连续测量，不设置“过度敏感”阈值。

{recalltext}

召回下降类别：{', '.join(drops) if drops else '无（本次记录范围内）'}。总体指标如有上升，也不能掩盖此表中的类别损失。

`metrics_comparison.csv`完整保存A/B总体、单图/多图分组及逐类P/R/F1/AP/AUC/mS2、混淆矩阵。多图子集无no_amd正例，四类mAP/mAUC/mS2及相应不可定义的类指标标NA。其Macro P/R/F1沿用统一固定四类zero_division0约定，并显式注明；这不意味着该子集能估计no_amd召回。所有排名只使用最终Softmax概率。

{changes}

## 3. 真实路径变化范围

{sens}

补充测量：B逐图OCT CLS相对同路径A缓存的最大绝对差为{float(z['OCT_per_view_B_vs_A_max_abs'][multi].max()):.8g}。这是差异核对，不把A特征作为B输入。原OCT均值、OCT分类头、CFP分类头输入以及route的差异均来自实际捕获的张量。

`first_cls_0/1`分别为第一阶段CFP/OCT；`INT_0_1`是OCT→CFP；`INT_1_0`是CFP→OCT；`stage2_cls_0/1`分别是第二阶段CFP与OCT均值（即原模态头输入）。逐值不相等仅指实际浮点数不同，不是人为的“明显/过度”阈值。

## 4. 对研究问题的回答

{reasoning}

源码已经证明存在OCT首图→INT→CFP→route的路径，实验量化的是这条路径在当前冻结检查点与固定切换下的响应。没有标注证明哪张OCT临床质量更好，没有患者/眼别/就诊推断，也没有按标签挑图。不能从一次换图判定首图策略普遍有害，更不能把当前开发集成绩称为独立泛化或统计显著证据。

本实验不估计选图的最优规则，不枚举所有候选，不追加测试条件或阈值。无论结果如何，A均继续作为有效基线；B是敏感性对照，不是新模型候选的自动晋级。

## 5. 完整性、成本与停止

原1522个参数/缓冲状态前后SHA均`{done['state_SHA256_before']}`；选中检查点前后SHA均`{done['checkpoint_SHA256_before']}`。全部eval、所有梯度None、全局梯度未启用、没有创建优化器；原源码哈希复核不变。

运行开始：{execution['started_Beijing']}；结束：{execution['finished_Beijing']}；实际墙钟{done['wall_seconds']:.3f}秒（含加载、验证、哈希），共{done['forward_calls']}次原完整前向。GPU {done['GPU']}，峰值分配{done['peak_allocated_bytes']/2**30:.3f}GiB、峰值预留{done['peak_reserved_bytes']/2**30:.3f}GiB；进程峰值RSS约{done['cpu_peak_rss_KiB']/2**20:.3f}GiB。不是未来训练耗时估计。执行与错误记录见`execution_log.json`；内部原始张量和运行脚本保留在`_run/`以供复核，未生成空实验文件。

只交付本次指定7项主文件，`_run/`为内部证据。未访问Test、未训练或新增模块、未关机或重启。本轮结束，等待用户指令。
'''
with (T/'final_decision.md').open('x',encoding='utf-8') as f:f.write(mdtext)
print(json.dumps(dict(metrics=allmetrics,prediction_changes=len(changed),corrected=len(corrected),new_errors=len(harmed),sensitivity_multi=sensitivity,decision=decision),ensure_ascii=False,indent=2))
