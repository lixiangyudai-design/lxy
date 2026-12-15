"""Document preservation contract, audit boundaries, verify acceptance on saved controls."""
from pathlib import Path
import json,hashlib,csv,shutil
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;H=R/'route_module3_closeout_validation_20261114'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,s):
    with p.open('x',encoding='utf-8') as f:f.write(s)
def save(p,x):write(p,json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
c=read(P/'protocol.json');done=read(P/'results/execution_receipt.json');contract=read(P/'protected_reference_contract.json')
for p,h in done['source_SHA256'].items():assert sha(Path(p))==h,p
assert done['boundary_roots_independent_max_error']<1e-12
shutil.copyfile(H/'single_label_metrics.py',P/'single_label_metrics.py')
assert sha(P/'single_label_metrics.py')==sha(H/'single_label_metrics.py')
from check_candidate import check
with np.load(H/'completion/internal122_terminal_predictions.npz',allow_pickle=False) as z:
    positive=check(z['record_ids'],z['MLP_SEED0_REFERENCE_logits'],'internal122')
    negative=check(z['record_ids'],z['AFFINE_CONTROL_SEED0_logits'],'internal122')
assert positive['preservation_passed'] and not positive['additional_classification_benefit']
assert not negative['preservation_passed'] and any(r.get('metric')=='mAP' for r in negative['violations'])
save(P/'results/acceptance_checker_saved_control_review.json',dict(known_reference=positive,known_lower_ranking_affine=negative,checker_SHA256=sha(P/'check_candidate.py'),new_candidate_run=False))
with (P/'results/all_fixed_boundary_descriptor_statistics.csv').open(encoding='utf-8-sig') as f:stats=list(csv.DictReader(f))
stat_table=['| 固定描述量 | 拟合18对16的描述AUC | 内部5对6的描述AUC |','|---|---:|---:|']
for name in c['boundary_features']:
    a=next(r for r in stats if r['subset']=='fit488' and r['feature']==name);b=next(r for r in stats if r['subset']=='internal122' and r['feature']==name)
    stat_table.append(f"| {name} | {float(a['unflipped_descriptive_AUC']):.6f} | {float(b['unflipped_descriptive_AUC']):.6f} |")
f=contract['per_subset']['internal122']['overall_floors']
report=f'''# 模块三既有收益保护与无标签翻转边界审查

## Material Passport

- 时间：{done['completed_at']}。
- 执行范围：固定保存数组与解析边界，无模型前向、梯度、训练或新参数。
- 状态：历史收益锁定、边界算术核验与验收器历史正反对照均完成。
- 本轮没有新模型，没有替换、覆盖或修改历史配置、权重和输出。

## 1. 对“不能降低之前收益”的具体落实

保留三个真实历史参照：EI＋前两个模块、模块三原非线性初始化0的最佳观测、简化仿射共同下降＋安全校准版本。保护原非线性最佳观测不等于推翻其稳定性未通过的结论。

内部122条的主要保护下限锁为：

| 指标 | 最低保留值 |
|---|---:|
| mAP | {f['mAP']*100:.6f}% |
| mAUC | {f['mAUC']*100:.6f}% |
| mS2 | {f['mS2']*100:.6f}% |
| Macro Precision | {f['Precision']*100:.6f}% |
| Macro Recall | {f['Recall']*100:.6f}% |
| Macro F1 | {f['F1']*100:.6f}% |
| Accuracy | {f['accuracy']*100:.6f}% |
| 正确记录 | 保留已经正确的111条完整记录ID |

不能只达到111例而换错另一批原正确记录；四类召回也不得低于参照。拟合488条则保护三个参照正确记录的并集，共{contract['per_subset']['fit488']['protected_correct_records']}条，以及参照逐指标最大值。多个参照的指标包络是保守验收要求，不是一份虚构模型的结果。

若下一版声称额外分类纠错，内部需至少112/122，且不得损失上述原正确记录或其他保护指标。只有排序提升时标为排序改善，不能称新增分类收益。内部标签只能用于冻结候选后的验收，不用于拟合参数、阈值、选择最好种子或检查点。

这是一项**工程替换规则**，不是对所有未来病例的数学保证，也不是重新定义上一轮的失败结果。新候选不过关就保留旧版本，不把试验性下降写入正式模型。

## 2. 收益保护验收器已经落地

`check_candidate.py`只接受与固定拟合或内部记录ID逐项一致的四类logits，使用同一概率口径计算指标，检查所有总体下限、逐类召回和受保护记录。它不训练，不作自动替换，也不访问Test。

已用保存的内部历史对照核验：

- 原初始化0：通过既有收益保护，仍为111例，未满足“新增纠错”112例要求。
- 简化仿射版：虽同为111例，但mAP与mAUC低于原观测，验收器明确拒绝将其认定为完整保留历史收益的替代版本。

因此，后续不会再只用“正确数相同”掩盖排序指标下降。只有同时通过拟合和内部保护、来源审计等条件，才交人工审阅；验收器永远不自动部署。

## 3. 本次继续检查了什么

对已保存的仿射共同下降残差delta，固定当前安全k，先只用分支分数、原路由和**当前预测类别**，求出向未校准终点移动时，原预测何时首次改变。这里使用预测类别而不是真实标签，属于推理时可计算的几何量。

计算函数不接收真实标签。全部610条边界描述先写入`label_free_boundary_features.csv`并哈希封存，再读取真实标签进行事后分组。没有根据标签为某条记录挑选k，没有执行新的k条件、门控或分类指标搜索。

逐类别边际的独立直接求根与主实现最大差为{done['boundary_roots_independent_max_error']:.3g}，且首次退出是否发生与已有安全/未校准预测类别变化逐项一致。

## 4. 翻转风险没有等同于纠错收益

{chr(10).join(stat_table)}

描述AUC的正组为额外修正有益的病例（拟合18、内部5），负组为额外修正有害的病例（拟合16、内部6）；全部预定描述量均披露，没有翻转AUC方向或选择阈值。原始距离和归一化距离只差同一正常量，代表同一排序，不是两份独立证据。

两组边界距离取值均重叠。内部距离描述AUC为0.5，当前结果不支持仅凭“离翻转边界近或远”识别哪些翻转有益。是否发生翻转在两组中均为1，本来就不能判断改变是否正确；该项是完整性对照，不是新发现或新预测器。

这些小组是根据既有修正结果事后定义的，不能作独立泛化或统计显著性结论。没有训练多变量选择器，也不能从单变量失败断言现有表示在信息论上完全无用。

## 5. 完全不越界为何不能继续纠错

若对每条记录都施加“始终留在当前预测类别的区间内”的硬限制，那么所有当前类别保持不变。现有111条正确记录会保住，但11条错误也全部保留，不能增加正确数。

这条性质来自类别区间的定义，不是另一个新模型实验。它揭示了两种保证的差别：

1. 保证不改变任何旧预测，可用无标签边界约束做到，但没有新增分类纠错。
2. 允许改变旧错误、同时保证不改变旧正确，需要知道哪些旧预测值得保留。推理时缺少真值和额外假设，当前方法无法对所有新病例作出这种保证。

所以边界量适合作为风险信息；判断“是否值得越界”的依据仍然缺失。直接加入边界门控并不能自动解决问题。本轮不据此启动新训练。

## 6. 明确结论与停止

- 既有结果与文件已冻结，未来候选有可执行的非退化验收器。
- 简化仿射版未完整保留原观测的排序收益，因此继续作为隔离研究基座，不替换历史参照。
- 当前边界距离不能单独支持病例选择性修正；无标签保类别约束也不能同时带来新增分类纠错。
- 下一方案若继续，必须说明如何获得“越界后更可能正确”的依据，不能只增加风险量或重新命名门控。
- 原非线性稳定性失败、患者级独立性未核实、内部122条反复开发、上游见过全部610条等限制均保留。

本轮没有新候选、没有新训练，没有79例或Test评价，不进行自动后续实验。我们能保证历史资产和既有输出不被试验覆盖；对未见病例是否退化，仍须通过可信评价而非口头承诺判断。

## 7. 文件索引

- `protected_reference_contract.json`：完整保护下限与后续替换规则。
- `results/protected_correct_records.csv`：拟合与内部逐条受保护记录。
- `check_candidate.py`：只读候选验收器，类别顺序沿用no_amd、dry_amd、pcv、wet_amd。
- `results/acceptance_checker_saved_control_review.json`：历史正反对照回执。
- `results/label_free_boundary_features.csv`与`feature_seal_before_outcome_analysis.json`：无标签边界及封存哈希。
- `results/retrospective_boundary_diagnostics.csv`、`all_fixed_boundary_descriptor_statistics.csv`：事后分组与全部预定统计。
- `protocol.json`、`results/execution_receipt.json`、`完成状态与自审.json`、`SHA256SUMS.txt`：执行范围与完整性。
'''
write(P/'既有收益保护与翻转边界审查报告.md',report)
save(P/'完成状态与自审.json',dict(state='COMPLETE_GAIN_LOCK_AND_BOUNDARY_RISK_AUDIT',source_review='PASS_OLD_HASHES_IDS_AND_METRICS',logic_review='PASS_BOUNDARY_RISK_NOT_CORRECTNESS; unconditional preservation also preserves errors',unproven_review=['No universal unseen-case nonregression guarantee','No selector learned','No new visual information','No independent patient evaluation','No stability or novelty rescue'],known_gain_protection_checker='VERIFIED_ON_SAVED_POSITIVE_AND_NEGATIVE_CONTROLS',known_best_observation_not_replaced=True,nonlinear_expansion=False,training_updates=0,model_forward=0,Test=False,DEV79=False,auto_followup=False))
files={**c['source_SHA256'],**done['source_SHA256']}
for p in sorted(P.rglob('*')):
    if p.is_file() and '__pycache__' not in p.parts and p.name!='SHA256SUMS.txt':files[str(p)]=sha(p)
write(P/'SHA256SUMS.txt','\n'.join(f'{h}  {p}' for p,h in sorted(files.items()))+'\n')
print(json.dumps(dict(state='PACKAGED_GAIN_PROTECTION_NO_NEW_MODEL',manifest_entries=len(files),report=str(P/'既有收益保护与翻转边界审查报告.md')),ensure_ascii=False))
