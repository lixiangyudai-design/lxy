"""Recompute saved predictions and write the bounded diagnostic conclusion."""
from pathlib import Path
import sys,json,csv,hashlib
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[1]
sys.path.insert(0,str(R/'reproduction/demo_metric_audit_20261022'))
from single_label_metrics import evaluate,CLASS_NAMES
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,value):
    with (H/name).open('x',encoding='utf-8') as f:f.write(value)

s=read(H/'summary.json');m=rows(H/'完整指标.csv');folds=rows(H/'逐折拟合与隔离核验.csv')
sources=read(H/'source_manifest.json');z=dict(np.load(H/'leave_group_out_predictions.npz',allow_pickle=False))
cases=rows(H/'逐记录读出对照.csv');ids=z['ids'].tolist();y=z['labels'];checks=[]
assert len(folds)==194 and len(cases)==97
for condition in ['SCORE8_RIDGE','CLS_PCA8_RIDGE']:
    f=[r for r in folds if r['condition']==condition]
    held=[json.loads(r['held_record_ids'])[0] for r in f]
    assert sorted(held)==sorted(ids) and len(set(held))==97
    assert all(int(r['fit_N'])==96 and int(r['excluded_N'])==1 and int(r['supervised_head_parameters'])==36 and r['heldout_in_fit']=='False' for r in f)
    for row in f:
        hold=json.loads(row['held_record_ids'])[0];tr=[rid for rid in ids if rid!=hold]
        assert row['fit_record_ids_SHA256']==hashlib.sha256('\n'.join(tr).encode()).hexdigest()
    checks.append(dict(condition=condition,each_record_excluded_once=True,head_coefficients=36))
for row in m:
    condition=row['condition'];result=evaluate(z[condition],y)['metrics']['softmax']
    for key in ['accuracy','mAP','mAUC','mS2','Precision','Recall','F1']:
        assert float(row[key])==result[key]
    assert int(row['correct'])==int((z[condition].argmax(1)==y).sum())
    for i,c in enumerate(cases):
        assert c['record_id']==ids[i] and c['true_class']==CLASS_NAMES[y[i]]
        assert np.array_equal(np.asarray(json.loads(c[condition+'_scores'])),z[condition][i])
assert all(sha(Path(p))==v for p,v in sources['inputs_SHA256'].items())
with (H/'independent_recalculation.json').open('x',encoding='utf-8') as f:
    json.dump(dict(status='PASS',saved_arrays_metrics_exact=True,case_scores_exact=True,
        input_hashes_unchanged=True,fold_checks=checks,original_model_run=False),f,indent=2)

table='|条件|正确数|纠错/新增错误|mAP%|mAUC%|Macro-F1%|mS2%|\n|---|---:|---:|---:|---:|---:|---:|\n'
for r in m:
    table+=f"|{r['condition']}|{r['correct']}/97|{r['corrected_vs_mean']}/{r['new_errors_vs_mean']}|{100*float(r['mAP']):.6f}|{100*float(r['mAUC']):.6f}|{100*float(r['F1']):.6f}|{100*float(r['mS2']):.6f}|\n"
pc=rows(H/'逐类指标与混淆矩阵.csv')
ct='|条件|no_amd召回%|dry召回%|PCV召回%|wet召回%|\n|---|---:|---:|---:|---:|\n'
for r in m:
    p=[q for q in pc if q['condition']==r['condition']]
    ct+='|'+r['condition']+'|'+'|'.join(f"{100*float(q['Recall']):.6f}" for q in p)+'|\n'
dry=[c for c in cases if c['true_class']=='dry_amd']
dt='\n'.join('- `'+r['record_id']+'`：原均值 '+r['original_mean_reference_prediction']+'；分数读出 '+r['SCORE8_RIDGE_prediction']+'；CLS读出 '+r['CLS_PCA8_RIDGE_prediction']+'。' for r in dry)
report=f'''# 校准记录的分数与CLS匹配读出诊断

## Material Passport

日期：2026-11-18。类型：固定缓存数值实验。状态：完成并停止。来源：新390条训练的原EI，未加入MSRA；97条上游排除校准记录。患者级独立性UNKNOWN。验证状态：已保存输出独立复算通过；没有新原模型推理或训练。本文不是新模块或独立泛化报告。

## 1. 为什么做，和旧实验有什么不同

上一轮发现20条错误中12条被共同竞争类压过，普通共享凸加权无法修正；这不等于CLS没有信息。本轮检验：在一组严格固定的简单读出下，压缩CLS是否比分支四类分数增加可利用的判别能力。

旧2026-11-08空间邻接读出使用旧610训练上游，122只是小头内部排除；不能替代本轮新390上游对全部97条的排除。本轮不重做邻接、max、DSMIL或通道协方差，只比较两套固定8维输入。亦不将新旧不同上游的数值相减归因模块。

## 2. 实际设计及拟合边界

- 原均值参考：直接复算缓存native logits，77/97。它没有在97条上重拟合。
- SCORE8：拼接CFP/OCT各4类原logits，8维。
- CLS_PCA8：拼接两路768维postnorm CLS，共1536维；在每个拟合折内部用无监督PCA保留8维。
- 两种输入分别使用拟合折均值和标准差归一化；使用相同36个监督读出系数（8×4权重和4个偏置），同一one-hot标签及平方损失，岭系数固定为1。目标为sum squared error + ||W||²，偏置不惩罚；记录等权，不重复采样。
- 逐条留出，共97折；每折96条用于拟合、1条留出。先检查完整路径和已有重复文件组；本池没有因此需要合并的记录。不是患者分组，无法排除未知同患者交叉。
- 拟合过程不接收当前留出标签；PCA和归一化也不接触留出特征。协议在拟合前写入，无超参数搜索、无中间选点，所有97条都参加评价；不挑20条错误单独训练。
- 这是**真实的诊断性参数拟合**：每条记录都参与其他96折的拟合。虽然没有反向传播、优化器或原EI更新，不能宣称“完全没有拟合”，也不能再将97条称为未用校准集。

相同的是监督头维度、目标和预算；不同的是输入信息和额外无监督PCA。因此不能声称整体流水线参数量或有效容量完全相同。PCA8累计方差保留率实际范围{s['PCA8_retained_variance_min']:.6%}—{s['PCA8_retained_variance_max']:.6%}，失败无法排除压缩丢掉低方差判别方向。

## 3. 完整总体与类别结果

{table}
{ct}

各类支持数为25、3、22、47。所有指标使用原single_label_metrics.py的softmax口径；岭读出分数作为类别得分，只执行一次Softmax。岭回归并非概率校准方法，不把其输出解释为可信疾病概率；不同拟合折输出尺度对合并排序的影响也是本诊断限制。

分数读出纠正6条，新增2条错误，净多对4条；新增两条恰好是原本正确的dry。CLS读出纠正2条、同样新增2条dry错误，正确总数没有净增长。两者相对彼此：CLS独有正确0条，SCORE独有正确4条；共有5条预测类别不同，其中1条两者均错但错类不同。

这解释了为什么正确数增加也不能宣布有效：较多的PCV/wet正确增加，伴随稀少dry类别全部失守，宏平均指标明显下降。不能仅据此确定是样本量、等权目标、压缩或读出尺度哪项导致；本轮不追加类别权重和正则搜索来补分。

三条dry完整记录如下，不能用文件名推断患者身份：
{dt}

## 4. 对上一轮12条共同错误的补充

SCORE读出修正其中2条；CLS读出修正其中1条。但前者已经不是原两路共享非负凸组合，而是允许跨类别、带正负系数的线性映射，所以不反驳上一轮共同竞争类证明。这也说明“原分数的简单加权无解”和“原分数无法被任何读出利用”是不同命题。

其余原5条两路机会中，分数读出修正3条、CLS修正1条；原3条实例机会中，分数读出修正1条、CLS为0。全部正确记录保护结果、完整逐类混淆矩阵及逐记录得分均交付，未只展示有利病例。

## 5. 已证实与不能判断

**事实：**这套固定PCA8-CLS读出没有比分数读出获得独有正确；两套读出都破坏原来2条dry正确决策；SCORE的81/97不是保持原有疾病检出能力后的改进。

**可支持的判断：**当前没有得到“增加压缩CLS信息可以解决共同错误并保护原正确”的正面证据；不批准基于本轮结果增加CLS残差、注意力或新的可靠性模块。SCORE81/97也不作为新候选。

**不能判断：**完整1536维CLS是否含低方差有效信息；Patch是否含新信息；病灶是否缺失；患者级泛化；哪一个训练目标一定能够修好dry。这次失败不能推导为EI特征彻底无效，也不证明增加新骨干一定必要。

## 6. 下一步与停止条件

本轮决策为**NO-GO：不将这两种诊断读出升级为模块**。关于“完整CLS信息不足还是当前读出不足”的根因，仍是INCONCLUSIVE，必须与本次候选失败区分。

不继续在这97条上扫描PCA维度、岭系数、类别权重或更换复杂头。下一项若仍要研究读出，需先有能够保留判别方向、又不以这批成绩选结构的依据，并明确另一个未参与选择的数据如何评价；目前不自动安排。实际最先暴露的证据短板是：仅3条dry的校准池难以支撑可靠的稀少类别保护或新模块效果判断；补充可靠身份与独立病例比继续换头更有信息价值。

## 7. 执行与完整性

原检查点来源SHA256：`{sources['checkpoint_SHA256']}`，引用既有导出回执，本轮不重新加载或哈希1.4GB权重。实际读取的缓存、标签、划分元数据、已有重复映射、上轮逐记录分组及评价源码均记录在source_manifest.json，前后哈希相同。

数值循环及评价实测{s['seconds']:.3f}秒（不包括Python/库启动），CPU，GPU开销0。共194次闭式小头拟合，不是194次原模型训练。原EI前向、反向、优化器、GPU任务、122开发数组与Test均未执行或读取。

独立核验覆盖：保存预测重新复算全部指标与逐记录得分逐值一致；97折排除ID逐折核对；首折另用sklearn Ridge检查两组闭式解，最大差分别{s['independent_solver_check'][0]['independent_sklearn_max_abs_delta']:.3g}、{s['independent_solver_check'][1]['independent_sklearn_max_abs_delta']:.3g}。这只是求解实现复核，不是额外候选。

解释检查：未做显著性检验；未根据指标选择配置；未以总正确数代替类别保护；未将记录数当患者数；未把相关性写成因果；未把PCA负结果泛化为所有特征；未把重复开发数据当独立评价；未声称临床有效。没有重新拟合最终部署头，也没有保存待部署模型。

交付包括固定协议、运行/复算脚本、完整指标、逐类与混淆矩阵、全部97条预测、原错误和新增错误、逐折来源隔离、保存的交叉拟合数组、来源哈希及执行日志。至此停止。
'''
write('分数与CLS读出诊断报告.md',report)
manifest=[]
for p in sorted(H.iterdir()):
    if p.is_file() and p.name!='SHA256SUMS.txt':manifest.append(f'{sha(p)}  {p.name}')
for p,d in sources['inputs_SHA256'].items():manifest.append(f'{d}  {p}')
write('SHA256SUMS.txt','\n'.join(manifest)+'\n')
print(json.dumps(dict(status='REPORT_COMPLETE_STOPPED',report=str(H/'分数与CLS读出诊断报告.md'),all_checks_passed=True),ensure_ascii=False))
