from pathlib import Path
import json,csv,hashlib
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readcsv(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(n,s):
    with (P/n).open('x',encoding='utf-8') as f:f.write(s)
def save(n,v):write(n,json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False))
m=readcsv(P/'无MSRA条件现有指标.csv');inv=readcsv(P/'输入来源SHA256.csv')
assert all(sha(r['path'])==r['SHA256'] for r in inv)
testroot=ROOT/'reproduction/ei_formal_Test_fixed8_20261116/results'
manifest={line.split('  ',1)[1]:line.split('  ',1)[0] for line in (testroot/'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines() if '  ' in line}
assert sha(testroot/'complete_metrics.csv')==manifest['complete_metrics.csv']
assert sha(testroot/'per_class_metrics.csv')==manifest['per_class_metrics.csv']
factor=ROOT/'reproduction/ei_current_three_module_factorial_batchfixed_20261116'
budget=readcsv(factor/'actual_training_budget.csv')
factor_manifest={line.split('  ',1)[1]:line.split('  ',1)[0] for line in (factor/'final_review/SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines() if '  ' in line}
for name in ['actual_training_budget.csv','complete_metrics.csv','fit488_all8_predictions.npz','internal122_all8_predictions.npz']:
    assert sha(factor/name)==factor_manifest[name],name
save('历史交付清单复核.json',dict(aggregate_Test_files_match_historical_manifest=True,non_Test_factorial_arrays_metrics_budget_match_historical_manifest=True,Test_raw_arrays_opened=False))

table='| 条件（均不含MSRA） | 旧拟合488正确数 | 旧内部122正确数 | 历史Test正确数 | 历史Test mAP | 历史Test Macro-F1 |\n|---|---:|---:|---:|---:|---:|\n'
names={'EI':'原EI','EI_plus_mean_only':'EI＋均值池化','EI_plus_M2_mean_median':'EI＋第二模块（均值＋中位数修正）','EI_plus_M3':'EI＋第三模块','EI_plus_M2_M3':'EI＋第二、第三模块'}
for name in names:
    f=next(r for r in m if r['context']=='OLD610_UPSTREAM_fit488' and r['condition']==name)
    d=next(r for r in m if r['context']=='OLD610_UPSTREAM_internal122' and r['condition']==name)
    t=next((r for r in m if r['context']=='OLD610_UPSTREAM_HISTORICAL_TEST_AGGREGATES' and r['condition']==name),None)
    table+=f"| {names[name]} | {f['correct']}/488 | {d['correct']}/122 | "+(f"{t['correct']}/79 | {float(t['mAP'])*100:.4f}% | {float(t['F1'])*100:.4f}% |\n" if t else 'NOT_AVAILABLE | NOT_AVAILABLE | NOT_AVAILABLE |\n')

report=f'''## Material Passport

- 模式：已有实验结果验证与方案取舍；Verification Status: ANALYZED，非Test训练外数组复算部分为VERIFIED。
- 研究问题：暂停MSRA作为默认有效前提后，第二、第三模块是否已有可独立保留的收益证据？
- 资源：仅已知源码、记录级训练池缓存、已有指标表与历史交付哈希；未访问原图或Test原始输出。
- 新训练、新模型前向、新参数搜索：全部0。

# 去掉MSRA前提后的第二、第三模块证据复核

## 1. 结论先行

**不能直接删掉MSRA后，把第二、第三模块原封不动认定为有效创新。** 当前已有无MSRA对照并未在历史Test中超过EI正确数；第二模块、第三模块及其组合都存在反例。应先补齐新重建上游下的无MSRA冻结聚合对照，而非立即重训或增添结构。

也需要限定上一轮“移除MSRA”的含义：暂停把它作为已证实有效的主方案前提，不修改或删除历史实现与权重。新固定488训练链没有新增MSRA纠错，并不抹去旧610上游内曾观察到的训练内改善，更不证明所有MSRA配置都无效。

## 2. 两套上游不能混用

| 来源 | 上游拟合范围 | 122条记录身份 | MSRA单图前后正确数 | 可解释范围 |
|---|---|---|---:|---|
| 旧610记录上游 | 包含全部610记录 | 仅第三模块拟合留出，上游已经见过 | 98→110 | 旧已见记录上的组件变化 |
| 新488记录重建上游 | 仅488条，排除122条 | 记录级上游训练外，已多轮开发使用 | 101→101 | 固定新训练链的记录级留出诊断 |

旧EI源检查点SHA256为`0db171833280a5241d9c808f9bc950975d52034e9914e500312d4c0aa7ee4b63`；新EI为`93a863c3b4d59ebaa6beb396b95f4581d36cda57a53fe1c4301139139a6c18f5`。不是一个检查点。旧内部122例的高mAP不能与新上游mAP相减后归因于某个模块。患者独立性在两套链中均未核实。

## 3. 不含MSRA的既有对照

{table}

旧488与旧122的数值本轮从现存非Test数组重新计算；与历史四个消融端点的总体指标差值小于1e-12，ID、标签、单图端点及第二模块端点逐值一致。Test列只引用既有完整指标CSV，核对历史SHA256；没有打开Test图像、标签、逐条预测、特征或原始数组，没有重算Test指标。

这里第二模块包含两个部分：多OCT CLS均值池化，以及中心化中位数分数修正。不能把二者合并后的结果都归因于均值，也不能把关闭MSRA视为仅关闭一个末端权重：原依赖路径在历史消融中已自然重算。

## 4. 第二模块：均值与中位数修正拆开后发生了什么？

### 不含MSRA，旧训练池的同源对照

- 拟合488：单图412→均值414，纠正10、新错8，净+2；均值414→中位数修正413，纠正1、新错2，净−1。
- 内部122：单图98→均值98，纠正2、新错2；均值→中位数修正仍98，类别完全不变，仅排序略变。
- 完整第二模块相对EI：历史Test 66→65，纠错0、新错1；mAP提高0.1605个百分点，但Macro-F1下降1.3209个百分点。只能报告排序与分类结果不一致，不能把它称为全面改善。

### 含MSRA的历史分阶段记录（仅帮助区别两个子步骤）

此前完整汇总已显示：历史Test单图66→均值67→中位数修正66。开发79例则是67→69→70。方向不同，说明中位数修正的额外收益没有稳定复现。不能据此按Test重新选一组更好看的条件作为最终方法，也不能把该含MSRA均值结果冒充无MSRA均值结果。

**当前可支持：多图输入、均值、中位数修正必须分别核查；中位数修正不能被默认保留。当前不能支持：均值已经在无MSRA、上游排除122的新模型上有效。** 后一种输出尚未保存。

## 5. 第三模块：无MSRA后还有多少收益？

旧内部122：单独第三模块98→99；配合第二模块98→100，但mAP分别下降0.2241和0.3139个百分点。历史Test分别66→66、65→65，未新增净正确分类；单独第三模块相对EI的mAP下降1.8466个百分点。

还必须披露有效训练容量差异：无MSRA的M001只完成锚点24次更新，RAW为0次，选择头为0次；M011锚点200次、RAW和选择头均0次，原因是预定共同下降/动作偏好条件未满足。因此这些组合是**相同配方在该上游下退化后的实际结果**，不能写成每个内部组件都同样活跃，也不能为得到收益强行改条件开启选择器。

这支持“第三模块收益依赖上游及可用训练动作”，尚不支持“删掉MSRA也能原封不动保留第三创新”。旧小头也不能直接加载到新488上游后，把输出当作重新验证过的方法。

## 6. 新重建上游已有证据与缺口

现有新488上游的122例：EI单图101，MSRA单图101，MSRA均值100，MSRA均值加中位数100。这些均值/中位数仍包含MSRA，不能用作无MSRA对照。

缺少的具体资源：

1. 新488上游关闭MSRA、固定第一阶段首张OCT时，第二阶段各候选的CLS和分数，以及原路由的真实输出。
2. 基于上述同源输入形成的EI均值、EI均值加中位数输出。
3. 若后续确有必要评估第三模块，必须有该新上游的正式拟合侧输入及重新固定的小头协议；当前不得自动拟合。

不能以MSRA开启时提取的CLS代替关闭时CLS，也不能拼接旧上游分类头/路由或把旧模型的内部122当成全链路训练外。

## 7. 最低成本下一步与停止条件

**下一步仅做一组冻结三条件对照：A原EI排序首张，B原EI全部OCT均值，C在B上加入原中位数修正；均关闭MSRA，不加入第三模块。** 用新488模型和既有122记录，不需要训练任何组件。协议见`下一步零训练协议.json`，本轮只准备，没有执行新前向。

先要求A与上一轮已核验的原EI122输出逐值一致；随后自然重算真实INT依赖及第二阶段候选路径，不能复用MSRA开启时特征。保持同样的CFP、第一阶段OCT、原分类头、路由与BF16布局，原权重/缓冲区不变。不访问Test和原79例，不增加聚合方法、权重或阈值。

三条件仅回答均值和中位数在新上游能否产生额外收益，并披露纠错、新错和逐类退化，不保证必然改善。不因得到结果自动进入第三模块训练。如果A无法复现、来源不一致或冻结失败，立即停止；如果两种聚合均没有可靠额外价值，停止在这些聚合上继续叠加新模块，保留负结果并重新定义研究问题。

## 8. 11项解释自审

| 检查项 | 本轮处理 |
|---|---|
| 辛普森悖论 | 两套上游和不同数据用途分别列示，不合并 |
| 生态谬误 | 不由总体指标推断患者或病灶机制 |
| 选择偏倚 | 记录历史反复开发及未知患者独立性 |
| 碰撞偏倚 | 未按本轮正确性筛选分析对象或拟合规则 |
| 基础率忽略 | 保留逐类支持；旧内部dry仅4例 |
| 均值回归 | 不把一次较高开发结果视为稳定收益 |
| 幸存者偏倚 | 含负结果、未激活小头及全部固定条件 |
| 多重探索 | 不新增网格或从Test选最好组合 |
| 分析自由度 | 不修改原聚合、不改阈值、结果按来源固定 |
| 相关因果混淆 | 不认定MSRA或中位数是所有Test退化的唯一根因 |
| 反向因果 | 不由结果差反推代码一定有错 |

本轮完成并停止：原代码和历史产物未改动，模型前向0、训练0、反向0，Test仅旧汇总表读取。完整来源、逐记录训练池变化、分阶段收益与缺失字段分别保留在CSV。
'''
write('去掉MSRA前提后的方案复核报告.md',report)
source=json.loads((ROOT/'reproduction/ei_msra_train_holdout_gain_audit_20261116/protocol_locked.json').read_text(encoding='utf-8-sig'))
save('下一步零训练协议.json',dict(state='PREPARED_NOT_EXECUTED',question='Whether mean and centered-median add final classification information without MSRA on the rebuilt fit488-only EI',upstream_run=source['source_run'],EI_checkpoint_SHA256=source['EI_checkpoint_SHA256'],EI_state_SHA256=source['EI_state_SHA256'],scope='existing upstream-excluded historical development heldout122 only; patient independence UNKNOWN',conditions=['A: MSRA disabled, sorted-first stage1 and stage2 OCT','B: MSRA disabled, stage1 sorted-first; stage2 all-candidate postnorm CLS mean through original head/route','C: B plus unchanged centered-median per-image score correction'],gate='A ID/labels/logits bitwise exact vs prior EI_fused heldout122; all source states and hashes unchanged',reference=str(ROOT/'reproduction/ei_msra_train_holdout_gain_audit_20261116/heldout122_paired_outputs.npz'),reference_SHA256=sha(ROOT/'reproduction/ei_msra_train_holdout_gain_audit_20261116/heldout122_paired_outputs.npz'),do_not_reuse='MSRA-on or old610 upstream features/heads',evaluation=['existing single_label_metrics softmax mAP/mAUC and macro PRF; mS2, Accuracy, correct counts','four-class metrics/confusion','corrections and harms, multi/single OCT subgroups'],training=False,backward=False,optimizer=False,Test=False,dev79=False,M3=False,parameter_search=False,freeze_all_parameters_and_buffers=True,no_automatic_followup=True))
save('完成状态与自审.json',dict(status='COMPLETE_EXISTING_EVIDENCE_REVIEW_STOPPED',conclusion='NO_EVIDENCE_TO_AUTOMATICALLY_RETAIN_M2_M3_AFTER_REMOVING_MSRA',historical_Test_aggregate_hash_verified=True,non_Test_array_metrics_recomputed=True,new488_without_MSRA_mean_median='NOT_AVAILABLE',source_files_unchanged=True,model_forward_calls=0,training_steps=0,backward_calls=0,Test_raw_access=False,patient_independence='UNKNOWN',fallacy_checks_completed=11,prepared_protocol_only=True))
files=sorted(x for x in P.iterdir() if x.is_file() and x.name!='SHA256SUMS.txt')
write('SHA256SUMS.txt','\n'.join(f'{sha(x)}  {x.name}' for x in files)+'\n')
print(json.dumps(dict(state='REPORT_COMPLETE',report=str(P/'去掉MSRA前提后的方案复核报告.md'),files=len(files)+1),ensure_ascii=True))
