from pathlib import Path
import csv,json,hashlib
P=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,t):
    with p.open('x',encoding='utf-8') as f:f.write(t)
def save(p,x):write(p,json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
c=read(P/'protocol.json');done=read(P/'run/completed.json');v=read(P/'review/independent_review_receipt.json');assert v['state']=='PASS_MATCHED_ENDPOINT_AND_GATE_REVIEW'
with (P/'run/comparison_metrics.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
names={'PROTECTED_ANCHOR':'历史受保护锚点','SCORES_ONLY_RAW':'仅分数：未校准','SCORES_ONLY_SAFE':'仅分数：安全校准','SCORES_PLUS_CLS_RAW':'分数＋CLS：未校准','SCORES_PLUS_CLS_SAFE':'分数＋CLS：安全校准'}
def table(sub):
    t=['| 条件 | mAP% | mAUC% | mS2% | Macro-F1% | 正确数 | 相对锚点纠错/新增错误 |','|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['subset']!=sub:continue
        t.append('| '+names[r['model']]+' | '+' | '.join(f'{float(r[k])*100:.6f}' for k in ['mAP','mAUC','mS2','F1'])+f" | {r['correct_count']}/{488 if sub=='fit488' else 122} | {r['corrections_vs_anchor']}/{r['new_errors_vs_anchor']} |")
    return '\n'.join(t)
text=f'''# 仅分数与分数＋冻结CLS：固定匹配对照报告

## Material Passport

- 完成时间：{done['completed_at']}。
- 类型：同头、同预算、固定训练缓存的两组匹配输入对照。
- 运行状态：两组合法早停，端点与指标独立复算通过，历史版本未替换。
- 决策：NO_GO_REPLACING_PROTECTED_REFERENCE。

## 结论

**本次固定8维CLS编码没有带来额外分类纠错。** 安全校准后，两组拟合488条和内部122条的预测类别均与锚点逐项相同；内部均111/122。分数＋CLS保留历史内部指标，只有分数组mAP、mAUC略低。CLS相对分数有微小排序优势，但只是回到锚点水平，不能写成超过原版本。

未校准的CLS组纠正6例、同时新增6例错误；仅分数组纠正5例、同时新增5例错误。正确总数相同掩盖了大量取舍，不能把未校准结果作为安全收益。两组都未达到至少112/122的额外纠错门槛，不选择相对较好的一组替换旧模型。

## 1. 为什么做这项对照

此前12292参数双线性Referral与12404参数拼接MLP已经使用过CLS＋分数，并未通过可靠性选择筛查。本轮不把加入CLS称作全新想法，而是补齐相同读出头、相同监督下的“仅分数/分数＋CLS”信息来源比较。

缓存来自同一EI＋MSRA权重链及第二模块的原精度step0输出。CFP/OCT都是已经INT交互的分支。CFP CLS和保存OCT均值CLS各610×768，OCT逐图952×768；当前修正OCT分数确实来自中心化中位数机制，未把修正前分数或学习后的CDRA step147混入。

## 2. 两组固定实现

- 同一9参数Linear(8,1)，权重偏置全零，没有GELU或新分类器。
- 同一两路中心化四类分数和原路由，10维经固定投影到8维；CLS组另将两路1536维CLS固定投影到8维后加入上下文。
- 投影seed0、矩阵及仅fit488计算的均值/标准差来自上一轮准备产物，训练中完全冻结。
- 只改变固定输入视图。训练参数数目、初始化、损失、动作分组、步长和停止条件一致；不宣称不同输入的有效函数空间、冻结存储和推理成本完全相同。
- 所有附加修正都叠加在历史原初始化0安全校准锚点上。初始化610条route/logits逐值一致，未以mAP更低的仿射版本替代保护参照。

这只是一次固定低维编码筛查。8维随机投影可能丢失信息，不能据此否定全部768维CLS或其他正当编码。

## 3. 实际训练与停止

两组都只用固定488条中的历史28条动作记录计算四分类融合CE，其中27条增加CFP动作、1条增加OCT动作；这些是动作组，不是疾病组。28条中2条已被冻结锚点纠正，本轮为匹配历史监督而保留相同目标集合。没有另加正确性、排序、辅助或蒸馏损失。

每步用两组归一化均值梯度的共同下降LP，并对28条逐记录梯度施加一阶非增约束；方向坐标范围[-1,1]、LP容差1e-9，正共同下降门槛1e-7。Armijo从1开始，缩半，最多20次回溯，系数1e-4。各最多200次尝试，不选中间检查点。

| 条件 | 接受更新 | 尝试次数 | 正常停止原因 | 拟合集安全k |
|---|---:|---:|---|---:|
| 仅分数 | 11 | 12 | 无满足门槛的共同下降方向 | 0.00830662797198179 |
| 分数＋CLS | 3 | 4 | 无满足门槛的共同下降方向 | 0.0019719670756256687 |

新增实际更新共14次；没有把200次上限误写成完成200次更新，没有取消约束、追加轮数、重试或加种子。首步总梯度有限且非零，9个输出参数实际改变；最终停止是现有LP规则下的局部结果，不证明全局不可优化或CLS完全没有信息。

原骨干与大检查点未载入，只有本机CPU小读出拟合。输入缓存及固定预处理前后哈希不变。安全k仅由锚点原正确的451条拟合记录计算，两组都保证这451条在实际FP32端点不被改错；之后才评价内部122条。

## 4. 内部122条完整总体结果

{table('internal122')}

CLS安全版相对仅分数安全版mAP高0.015942个百分点，mAUC高0.009270个百分点；但两者全部类别预测相同，且CLS版指标恰好等于锚点。这个“相对对照优势”不是“对既有模型的增量”。概率/logits可有微小变化，AP/AUC本身由排序决定，不能由指标相同推断数组逐值相同。

未校准版本的全部纠错、新增错误及逐类取舍均在CSV中保留，不只报告校准后有利的一行。原保护目标111条正确记录没有在安全端点被损害，但也没有增加新的正确记录。

## 5. 拟合488条同时披露

{table('fit488')}

两组安全版均保留锚点451条正确记录；未校准版本分别产生13、14例相对锚点新增错误。安全收缩恢复原正确预测，也压掉本次所有新增分类纠错。

## 6. 保护验收结果及一个重要区别

- 内部仅分数安全版：111条原正确记录保留，但mAP、mAUC低于保护下限，未通过完整保护。
- 内部分数＋CLS安全版：完整保留下限通过，但正确数仍111，未达到新增纠错至少112的要求。
- 拟合两组：与锚点相比没有新损害，但均未达到历史多参照正确记录并集454及对应指标包络，故整体替换门槛未通过。

**拟合并集缺失的3条在当前锚点中本来就错误，不是这次训练新改错。** 这项多参照包络比“保留当前锚点”更严格；不能把验收失败解释成两个安全版伤害了451条锚点原正确记录。

未降低保护条件，没有部署任一候选，历史原初始化结果与前两个模块的资产和输出均未改变。

## 7. 可以支持和不能支持的结论

可支持：此固定小读出设置下，CLS上下文改变了未校准修正方向；安全校准后未产生新增净纠错。仅分数与加CLS之间的排序差异很小，未形成对受保护锚点的额外价值。

不能支持：CLS普遍无用；新模型稳定不退化；模型已学会病例可靠性；更复杂的投影或延长训练一定有效；此结果证明临床病灶机制或独立泛化。

两组的优化都在固定严格约束下较早停止，且额外修正幅度受已有锚点的安全边界限制。本次同时受到固定8维编码、局部优化、固定监督和保护规则的边界，不能将零净纠错全部归因于单一因素。本轮不据此再改目标、换编码或放松保护。

122条只是在新读出拟合中留出，上游已使用全部610条，且该122条反复开发。患者级独立性未知，dry拟合仅15条、内部4条，不作统计显著性或独立泛化主张。

## 8. 独立核验与交付

保存的两组小头重放拟合/内部的8个raw/safe端点，logits、route、delta全部逐值一致。用独立并列分组AP和正负样本对AUC、手算混淆矩阵与Macro指标及mS2复算，误差≤1e-14。独立竞争类边际根复算安全k最大差{v['independent_safe_scale_max_error']:.3g}。日志计数11+3、合法停止和候选保护判定一致，无额外训练更新。

- `protocol.json`、`prelaunch_serial_review.json`：正式运行前配置和串行预审。
- `run/*/terminal_raw.pt`与`fit_only_calibration.json`：两组小头及训练集安全系数。
- `run/steps.jsonl`、`initialization_and_gradient_checks.json`：实际更新、停止与梯度记录。
- `run/comparison_metrics.csv`、`per_class_metrics.csv`、`metrics_full.json`：完整总体、逐类及混淆矩阵。
- `run/per_sample_changes.csv`及两份预测NPZ：全样本纠错与分数，可独立复算。
- `run/protection_gates.json`、`input_information_contrast.json`：保护门槛与相对比较。
- `review/independent_metrics.csv`、`changed_cases.csv`、`independent_review_receipt.json`：独立复核。
- `完成状态与串行自审.json`、`SHA256SUMS.txt`：完成状态及完整性。

**本轮结束并停止，不替换原模型，不访问79例开发集或Test，不自动启动下一方案。**
'''
write(P/'分数与CLS匹配对照实验报告.md',text)
save(P/'完成状态与串行自审.json',dict(state='COMPLETE_TWO_MATCHED_FITS',decision=done['decision'],source_review='PASS_FROZEN_PREPARED_VIEWS_AND_ANCHOR',logic_review='PASS_ALLRAW_SAFE_METRICS_AND_EARLY_STOPS_REPORTED',unproven_review=['No CLS-general impossibility conclusion','No extra correction under tested encoding','No stability, clinical, novelty or independent generalization claim','Three union-fit misses predate new fitting'],protection_internal_CLS=True,extra_correct_internal_CLS=0,old_model_not_replaced=True,training_updates=14,trained_arms=2,budget_extension=False,autonomous_next_experiment=False,DEV79=False,Test=False,GPU=False))
files={**done['source_SHA256'],**v['checkpoint_SHA256']}
for p in sorted(P.rglob('*')):
    if p.is_file() and '__pycache__' not in p.parts and p.name!='SHA256SUMS.txt':files[str(p)]=sha(p)
write(P/'SHA256SUMS.txt','\n'.join(f'{h}  {p}' for p,h in sorted(files.items()))+'\n')
print(json.dumps(dict(state='REVIEWED_REPORTED_STOPPED',decision=done['decision'],manifest_entries=len(files)),ensure_ascii=False))
