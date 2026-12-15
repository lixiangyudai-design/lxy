"""Unify existing EI/MSRA/mean/median validation outputs; no new experiment."""
from pathlib import Path
import csv,hashlib,importlib.util,json
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parents[1];R=ROOT/'reproduction';READS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arr(p):
 READS[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def read(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
frozen=R/'smsa_root_cause_preparation_20261019/frozen_verified_small'
ei=arr(frozen/'screen/validation_step0000.npz');first=arr(frozen/'screen/validation_step0147.npz');reference=read(frozen/'baseline_seed0_validation_reference.json')
livebase=R/'ei_oct_centered_median_live_verify_20261104/verified_download';live=arr(livebase/'live_outputs.npz');receipt=read(livebase/'delivery_manifest.json')
assert sha(livebase/'live_outputs.npz')==receipt['files']['live_outputs.npz']['sha256']
assert receipt['completed']['all_three_logits_bitwise_equal_offline'] and receipt['completed']['original_state_unchanged']
assert all(np.array_equal(ei[k],live[k]) and np.array_equal(first[k],live[k]) for k in ['ids','labels'])
assert np.array_equal(first['scores'],live['single'])
metricpath=R/'demo_metric_audit_20261022/single_label_metrics.py';READS[str(metricpath)]=sha(metricpath)
spec=importlib.util.spec_from_file_location('metrics',metricpath);mm=importlib.util.module_from_spec(spec);spec.loader.exec_module(mm)
original=mm.evaluate(ei['scores'],ei['labels']);raw=original['metrics']['raw']
assert abs(raw['mAP']-reference['validation_metrics']['mAP'])<1e-14 and abs(raw['mAUC']-reference['validation_metrics']['mAUC'])<1e-14
assert raw['confusion_matrix']==reference['validation_metrics']['confusion_matrix']
data=[('EI复现','原EI融合best441，单OCT',ei['scores']),('EI＋MSRA','冻结EI后适配器best147，单OCT',first['scores']),('EI＋MSRA＋多OCT均值（过渡对照）','同MSRA权重，仅启用多OCT均值',live['mean']),('EI＋MSRA＋多OCT均值＋中心化中位数修正','同MSRA权重，无参数分数修正，真实前向核验',live['median'])]
classes=list(mm.CLASS_NAMES);keys=['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'];rows=[];classrows=[];metrics={};deltas=[];last=None
for title,selection,scores in data:
 m=mm.evaluate(scores,live['labels'])['metrics']['softmax'];correct=int((scores.argmax(1)==live['labels']).sum());metrics[title]=m
 row=dict(model=title,selection=selection,**{k:m[k]*100 for k in keys},correct=correct,total=79);rows.append(row)
 for i,c in enumerate(classes):classrows.append(dict(model=title,class_name=c,AP=m['class_AP'][i]*100,AUC=m['class_AUC'][i]*100,Precision=m['class_precision'][i]*100,Recall=m['recall'][i]*100,F1=m['class_F1'][i]*100,support=m['class_support'][i],confusion_row=json.dumps(m['confusion_matrix'][i])))
 if last is not None:deltas.append(dict(model=title,reference=last['model'],**{k+'_pp':row[k]-last[k] for k in keys},correct_difference=row['correct']-last['correct']))
 last=row
assert [r['correct'] for r in rows]==[66,67,69,70]
table('三阶段主结果.csv',[rows[0],rows[1],rows[3]]);table('含均值过渡对照的完整结果.csv',rows);table('逐步收益拆分.csv',deltas);table('逐类指标与混淆矩阵.csv',classrows)
save('来源与指标复核.json',dict(input_SHA256=READS,class_order=classes,samples=79,all_IDs_labels_exact=True,MSRA_original147_equals_current_live_single_bitwise=True,EI_raw_reference_reproduced=True,reporting_convention='Softmax mAP/mAUC; MacroP/R/F1; original checkpoints kept, no re-selection',metrics=metrics,raw_EI_reference_metrics=raw,original_model_checkpoint_sha256=reference['original_checkpoint_sha256'],no_Test=True,no_inference=True,no_training=True))
def lines(rs):
 out=['|阶段/条件|mAP|mAUC|mS2|Macro Precision|Macro Recall|Macro F1|Accuracy|正确数|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in rs:out.append('|'+r['model']+'|'+'|'.join(f'{r[k]:.4f}' for k in keys)+f"|{r['correct']}/79|")
 return '\n'.join(out)
text='''# EI复现及两项改进的当前验证结果汇总

所有结果来自MMC-AMD同一批79条开发验证记录；类别顺序no_amd、dry_amd、pcv、wet_amd，支持数20/20/20/19。mAP、mAUC统一由Softmax概率计算，Precision/Recall/F1均为Macro；单位为百分数。只复算既存原始数组，没有训练、推理、Test访问或重新选检查点。

## 按三阶段展示

'''+lines([rows[0],rows[1],rows[3]])+'''

第一项改进为MSRA空间残差适配器。第二项当前候选为多OCT读出中的中心化稳健类别证据修正；它依赖多OCT输入与原均值特征，不是替换MSRA、不是训练新分类头，也未认定独立创新成立。

## 必须保留的均值过渡对照

'''+lines(rows)+'''

按原始数组逐步拆分：
'''
for d in deltas:text+=f"- {d['model']}相对前一条件：mAP {d['mAP_pp']:+.4f}、mAUC {d['mAUC_pp']:+.4f}、mS2 {d['mS2_pp']:+.4f}、Macro F1 {d['F1_pp']:+.4f}、Accuracy {d['accuracy_pp']:+.4f}个百分点，正确数{d['correct_difference']:+d}例。\n"
text+='''
均值池化贡献了67→69的主要多图收益；中位数修正在此基础上贡献69→70。不能将MSRA之后的全部增益都归为中位数修正。完整方案相对EI复现为66→70，净增4例。

## 逐类召回与取舍

|条件|no_amd|dry_amd|PCV|wet_amd|
|---|---:|---:|---:|---:|
'''
for title in metrics:text+='|'+title+'|'+'|'.join(f'{v*100:.4f}' for v in metrics[title]['recall'])+'|\n'
text+='''
MSRA阶段PCV召回90%→85%，wet召回63.1579%→73.6842%，存在类别取舍。均值阶段PCV总召回仍85%，但内部既有纠错也有新增错误，wet提高至84.2105%。中位数阶段只纠正4699-r，PCV回到90%，其他类不变。

## 口径与证据边界

历史原EI报告88.1174% mAP和94.6302% mAUC采用raw-logits口径；本表同一预测改用统一Softmax口径为90.3083%和95.7419%，不是重新训练获得提升。原EI保留历史best441；MSRA保留历史best147，不用新口径重新挑选历史检查点。
第一项MSRA从已选原EI融合检查点出发，另有适配训练预算；后两项没有训练更新。此表是实际开发路线汇总，不是严格匹配总预算、从头配对重跑的消融。单个探索性seed0，79例已多轮开发，患者独立性未知，历史Test也曾影响种子选择；均不是独立Test结论、种子均值/方差、统计显著性或临床获益证据。
中位数修正已在2026-11-05真实模型冻结前向中逐值复现；它依然只是开发候选，不因本汇总被重新定义为已充分验证的独立创新模块。
'''
with (H/'EI复现与两项改进结果汇总.md').open('x',encoding='utf-8') as f:f.write(text)
save('串行自审.json',dict(source='Original EI step0 reproduced historical raw reference; MSRA147 bitwise equals current single; live output SHA verified.',logic='All79 IDs/labels and metric convention aligned; mean transition separated from median contribution; no new selection or training.',limits='Development-only; first MSRA changes training budget/start checkpoint; no independent novelty/generalization claims.',state='COMPLETED'))
assert all(sha(p)==h for p,h in READS.items())
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
 for p in sorted(H.iterdir()):
  if p.is_file() and p.name!='SHA256SUMS.txt':f.write(sha(p)+'  '+p.name+'\n')
print(json.dumps(dict(state='COMPLETED',rows=rows,report=str(H/'EI复现与两项改进结果汇总.md')),ensure_ascii=False))
