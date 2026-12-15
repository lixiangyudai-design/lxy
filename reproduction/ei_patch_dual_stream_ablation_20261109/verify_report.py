"""Independent saved-score decomposition and metric recomputation, CPU only."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,csv,hashlib,importlib.util
import numpy as np
H=Path(__file__).resolve().parent;V=H/'verified_download'
def read(n):return json.loads((V/n).read_text(encoding='utf-8'))
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvout(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
c=read('completed.json');assert c['state']=='completed' and read('pipeline_exit.json')['exit_code']==0
assert c['updates']==0 and c['optimizer_instances']==0 and c['gradient_blocks_independent'] and c['gradient_max_difference']==0
assert c['parameter_state_before']==c['parameter_state_after']
with np.load(V/'branch_increments.npz',allow_pickle=False) as z:ids=z['ids'];y=z['labels'];base=z['baseline_logits'];db=z['delta_mean'];dm=z['delta_max']
spec=importlib.util.spec_from_file_location('unified',H/'single_label_metrics.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
expected=dict(BASE=base,MEAN_ONLY_HALF=base+0.5*db,MAX_ONLY_HALF=base+0.5*dm,DUAL_HALF=base+0.5*(db+dm))
metrics={};pred={};rows=[];classes=[];reported=read('metrics.json')
for name,exp in expected.items():
 with np.load(V/f'{name}.npz',allow_pickle=False) as z:assert np.array_equal(ids,z['ids']) and np.array_equal(y,z['labels']) and np.array_equal(exp,z['logits'])
 r=m.evaluate(exp,y)['metrics']['softmax'];metrics[name]=r;pred[name]=exp.argmax(1)
 for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy','recall','class_AP','class_AUC','class_precision','class_F1']:
  assert np.allclose(r[k],reported[name][k],rtol=0,atol=1e-12),(name,k)
 assert r['confusion_matrix']==reported[name]['confusion_matrix']
 rows.append(dict(condition=name,correct=int((pred[name]==y).sum()),N=len(y),**{k:100*r[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},fixed_vs_base=int(((pred['BASE']!=y)&(pred[name]==y)).sum()),new_errors_vs_base=int(((pred['BASE']==y)&(pred[name]!=y)).sum())))
 for i,cl in enumerate(m.CLASS_NAMES):classes.append(dict(condition=name,Class=cl,support=r['class_support'][i],Precision=100*r['class_precision'][i],Recall=100*r['recall'][i],F1=100*r['class_F1'][i],AP=100*r['class_AP'][i],AUC=100*r['class_AUC'][i],confusion_row=json.dumps(r['confusion_matrix'][i])))
with np.load(H.parent/'ei_dsmil_factor_controls_20261109/verified_download/UNIFORM_step0200.npz',allow_pickle=False) as z:assert np.array_equal(expected['DUAL_HALF'],z['logits']) and np.array_equal(ids,z['ids'])
csvout('comparison_metrics.csv',rows);csvout('per_class_metrics.csv',classes)
bok=pred['BASE']==y;mok=pred['MEAN_ONLY_HALF']==y;xok=pred['MAX_ONLY_HALF']==y;dok=pred['DUAL_HALF']==y
attribution=dict(mean_and_max_predictions_equal=bool(np.array_equal(pred['MEAN_ONLY_HALF'],pred['MAX_ONLY_HALF'])),mean_only_correct=int(mok.sum()),max_only_correct=int(xok.sum()),dual_correct=int(dok.sum()),dual_baseline_error_corrections=int((~bok&dok).sum()),dual_new_errors=int((bok&~dok).sum()),dual_corrections_both_single_correct=int((~bok&dok&mok&xok).sum()),dual_corrections_mean_only_correct=int((~bok&dok&mok&~xok).sum()),dual_corrections_max_only_correct=int((~bok&dok&~mok&xok).sum()),dual_corrections_neither_single_correct=int((~bok&dok&~mok&~xok).sum()),dual_harms_mean_correct=int((mok&~dok).sum()),dual_harms_max_correct=int((xok&~dok).sum()))
cases=[];margins=[]
for i,rid in enumerate(ids):
 row=dict(record_id=str(rid),label=int(y[i]))
 for name in expected:row[name+'_prediction']=int(pred[name][i]);row[name+'_logits']=json.dumps(expected[name][i].tolist())
 row['delta_mean']=json.dumps(db[i].tolist());row['delta_max']=json.dumps(dm[i].tolist());cases.append(row)
 if (not bok[i] and dok[i]) or (bok[i] and not dok[i]):
  rival=int(pred['BASE'][i]) if not bok[i] else int(pred['DUAL_HALF'][i]);truth=int(y[i])
  bm=float(base[i,truth])-float(base[i,rival]);a=0.5*(float(db[i,truth])-float(db[i,rival]));z=0.5*(float(dm[i,truth])-float(dm[i,rival]))
  final=float(expected['DUAL_HALF'][i,truth])-float(expected['DUAL_HALF'][i,rival]);assert abs((bm+a+z)-final)<2e-6
  margins.append(dict(record_id=str(rid),label=truth,rival=rival,kind='fixed' if dok[i] else 'new_error',baseline_prediction=int(pred['BASE'][i]),mean_prediction=int(pred['MEAN_ONLY_HALF'][i]),max_prediction=int(pred['MAX_ONLY_HALF'][i]),dual_prediction=int(pred['DUAL_HALF'][i]),baseline_true_minus_rival=bm,half_mean_margin_contribution=a,half_max_margin_contribution=z,dual_true_minus_rival=final))
csvout('per_sample_changes.csv',cases);csvout('corrected_and_new_error_margins.csv',margins)
with (V/'gradient_block_audit.csv').open(encoding='utf-8-sig') as f:grad=list(csv.DictReader(f))
assert len(grad)==8 and all(float(r['dual_vs_own_max_difference'])==0 and r['cross_gradient_zero']=='True' for r in grad)
save('independent_verification.json',dict(saved_arithmetic_exact=True,original115_logits_exact=True,all_metrics_recomputed=True,all_IDs_labels_aligned=True,gradient_blocks_independent=True,gradient_difference=0,updates=0,attribution=attribution,forward_calls_during_verification=0,scope='Existing checkpoint fixed0.5 branch deletion; no newly trained standalone results'))
table='\n'.join('|'+r['condition']+'|'+str(r['correct'])+'/122|'+'|'.join(f"{r[k]:.4f}" for k in ['mAP','mAUC','mS2','F1','accuracy'])+'|' for r in rows)
done=datetime.fromtimestamp(c['completed_unix'],timezone(timedelta(hours=8))).isoformat()
report=f'''# 115/122简化双流读出的收益来源分解

完成时间：{done}。只对既有UNIFORM200步检查点进行固定系数消融与零更新梯度核验。**没有重复训练，没有优化器、参数更新或新的权重搜索。原115例完整输出逐值复现。**

## 为什么无需重复训练

实际源码中，均值流可训练参数仅为两模态bag末端分类器，最大值流仅为两模态实例分类器；特征和模态路由冻结，query不用。原目标是0.5CE(z0+δmean,y)+0.5CE(z0+δmax,y)，两项各自只依赖本流参数。没有全局梯度裁剪或共享可训练层，Adam逐参数更新。

在相同初始化、相同200批次、相同0.5损失系数及Adam设置的条件下，分别训练各流不会得到新的训练相互作用。对真实拟合前8条记录的梯度块核验：8个活动参数张量的联合梯度与各自单项梯度最大差0，跨流梯度为None或0，参数前后state哈希一致。

这一等价性有明确条件：若改损失系数、全局裁剪或引入共享训练层，则不能直接沿用。不把它推广为“所有双流训练都独立”。

## 固定四种输出，保留原系数

- BASE：z0，即原EI+MSRA+均值池化+第二模块的冻结分数。
- MEAN_ONLY_HALF：z0+0.5δmean。
- MAX_ONLY_HALF：z0+0.5δmax。
- DUAL_HALF：z0+0.5δmean+0.5δmax，即已有115/122。

删除一条流时不把另一条乘2，也不扫描系数。因此这里是**已有检查点的固定贡献消融，不是新训练、单位系数输出的最优单流模型**。每条保留分量的幅度没变，但双流总修正量可能更大，组合增益仍可能是相同方向证据的累加，不能自动认定独特互补。

## 结果：相同122例内部开发集

| 条件 | 正确数 | mAP% | mAUC% | mS2% | Macro-F1% | Accuracy% |
|---|---:|---:|---:|---:|---:|---:|
{table}

| 条件 | no_amd召回 | dry召回 | PCV召回 | wet召回 |
|---|---:|---:|---:|---:|
'''
for name,r in metrics.items():report+='|'+name+'|'+'|'.join(f'{v*100:.4f}%' for v in r['recall'])+'|\n'
report+=f'''
## 收益分到哪里

两种单流预测类别是否逐例完全相同：{attribution['mean_and_max_predictions_equal']}。均值单流、最大单流分别为{int(mok.sum())}/{len(y)}、{int(xok.sum())}/{len(y)}；分类效果不能据此排出明显主次，但分数排序不同。最大单流mAP比原基线变化{(metrics['MAX_ONLY_HALF']['mAP']-metrics['BASE']['mAP'])*100:+.6f}个百分点，这一差值很小，不是显著性结论。

完整双流相对原基线纠正{attribution['dual_baseline_error_corrections']}例、新增{attribution['dual_new_errors']}例错误。其中纠错中，两种单流都已正确{attribution['dual_corrections_both_single_correct']}例，仅均值单流正确{attribution['dual_corrections_mean_only_correct']}例，仅最大单流正确{attribution['dual_corrections_max_only_correct']}例，两种单流均未正确而双流正确{attribution['dual_corrections_neither_single_correct']}例。每例真类与竞争类间隔的两个分量贡献均已保存，不把得分分解当临床病灶因果解释。

单流PCV均25/29、wet均54/58；双流PCV24/29、wet56/58。按类别正确数看，双流wet净增加2例、PCV净减少1例，不是所有类别全面改善；具体样本是否同时存在反向变化，应以逐样本表为准。

**当前更谨慎的解释是：均值和最大值两种局部读出都能给出有用的增量；115/122的额外收益包含强化分数后的wet/PCV取舍，不能写成两流训练协同或已证实的独特互补。** 是否存在各自独立负责的纠错病例，以前述交集分解为准，不能仅凭两个总正确数相同来判断。

## 保留的研究线索与未确认事项

最大值分量单独保留时，在本内部集上保护了PCV召回，mAP略高于基线，正确数高于基线。这是值得保留的简化读出线索，尚未证明新颖性，也没有自动晋级或评价79例。均值分量也有分类增益但mAP低于原基线，不能只报114例忽略排序代价。

本轮不能证明最大值单流普遍最好、临床病灶已定位、原CLS完全缺少局部信息，或单流系数1的结果。没有根据这批标签调系数、阈值或选择Patch。

所有原始权重、历史文件与缓存哈希不变；原均值池化和第二模块未修改。只对已有新头做必要前向，原EI未加载或前向；无新训练、79例评价、Test访问。耗时约{c['elapsed_seconds']:.2f}秒。122例是上游训练暴露过的内部开发记录，患者映射未知、dry仅4例，不能宣称独立泛化或统计显著。

本轮到此停止，服务器保持开启，不自动执行下一项实验。
'''
with (H/'双流收益来源分解报告.md').open('x',encoding='utf-8') as f:f.write(report)
print(json.dumps(dict(metrics=rows,attribution=attribution),ensure_ascii=False))
