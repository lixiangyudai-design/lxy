from pathlib import Path
import csv, json, hashlib, time
from collections import Counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
START = time.time()
INPUTS = {}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(rel):
    p = ROOT / rel
    raw = p.read_bytes()
    INPUTS[str(p)] = hashlib.sha256(raw).hexdigest()
    return raw.decode('utf-8-sig')

def obj(rel):
    return json.loads(read(rel))

def save(name, value):
    p = HERE / name
    if p.exists():
        raise RuntimeError(f'Output exists: {p}')
    p.write_text(value, encoding='utf-8')

def table(name, rows):
    p = HERE / name
    if p.exists():
        raise RuntimeError(f'Output exists: {p}')
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def anno(rel):
    out = []
    for line in read(rel).splitlines():
        sep = '\t' if '\t' in line else '\\t'
        rid, label = line.rsplit(sep, 1)
        out.append((rid, label))
    return out

classes = ['no_amd', 'dry_amd', 'pcv', 'wet_amd']
train = anno('datasplit/mmc-amd_train/anno.txt')
balanced = anno('datasplit/mmc-amd_train_balance/anno.txt')
dev = anno('datasplit/mmc-amd_val/anno.txt')
labels = dict(train)
assert len(train) == len(labels) == 610
assert set(balanced) == set(train)
assert len(dev) == 79 and not (set(labels) & {i for i, _ in dev})
split = obj('reproduction/trust4conflict_prior_anchor_repair_20261114/split_locked.json')
fit, hold = split['fit_ids'], split['holdout_ids']
assert len(fit) == len(set(fit)) == 488
assert len(hold) == len(set(hold)) == 122
assert not (set(fit) & set(hold)) and set(fit + hold) == set(labels)
fitcounts = Counter(labels[i] for i in fit)
holdcounts = Counter(labels[i] for i in hold)
assert [fitcounts[c] for c in classes] == split['fit_class_counts']
assert [holdcounts[c] for c in classes] == split['holdout_class_counts']

cost = obj('reproduction/demo_classwise_fusion_minimum_cost_20261023/collected_cost_evidence.json')
old_rows = list(csv.DictReader(read('reproduction/demo_classwise_fusion_minimum_cost_20261023/historical_runtime_evidence.csv').splitlines()))
runtime = []
for stage in ['CFP_MoR', 'OCT_MoR', 'EI_fusion']:
    prior = next(x for x in old_rows if x['stage'] == stage)
    p = Path(prior['source'])
    logs = list(csv.DictReader(read(p.relative_to(ROOT)).splitlines()))
    assert INPUTS[str(p)] == prior['source_sha256']
    seconds = float(logs[-1]['total_time'])
    assert seconds == float(prior['observed_seconds'])
    runtime.append(dict(stage=stage, measured_seconds=seconds, GPU_hours=seconds/3600,
        updates=logs[-1]['iteration'], evidence=str(p), evidence_SHA256=INPUTS[str(p)],
        qualification='Historical full610 cumulative training+validation; excludes model build/final unlogged IO; new488 time UNKNOWN'))
comp_rel = 'reproduction/msra_scale_condition_control_20261031/verified_download/completion_status.json'
comp = obj(comp_rel)
runtime.append(dict(stage='current_A_MSRA', measured_seconds=comp['times']['A_MSRA']['seconds'],
    GPU_hours=comp['times']['A_MSRA']['seconds']/3600, updates=147, evidence=str(ROOT/comp_rel),
    evidence_SHA256=INPUTS[str(ROOT/comp_rel)], qualification='Current fixed147 A_MSRA receipt, not old selected147 timestamp'))
export_rel = 'reproduction/ei_current_three_module_ablation_sdpa_fixed_20261116/verified_download/export_completed.json'
export = obj(export_rel)
runtime.append(dict(stage='frozen_export_reference', measured_seconds=export['elapsed_seconds'],
    GPU_hours=export['elapsed_seconds']/3600, updates=0, evidence=str(ROOT/export_rel),
    evidence_SHA256=INPUTS[str(ROOT/export_rel)], qualification='Both MSRA ON/OFF,610 records; conservative existing reference, not measured single-mode122 export'))
reference_seconds = sum(r['measured_seconds'] for r in runtime)
hours = reference_seconds / 3600
protocol = obj('reproduction/msra_scale_condition_control_20261031/protocol.json')
for rel in ['trainer.py', 'nets/base_net.py', 'nets/models.py', 'nets/ei_fusion.py',
    'reproduction/smsa_frozen_repair.py', 'reproduction/msra_scale_condition_control_20261031/run_trial.py',
    'reproduction/msra_scale_condition_control_20261031/model_control.py',
    'reproduction/ei_dev_Test_gap_diagnostic_20261116/actual_R2_supervision_by_class_action.csv',
    'reproduction/ei_dev_Test_gap_diagnostic_20261116/R2_actual_supervision_class_weights.csv']:
    read(rel)
weights = list(csv.DictReader(read('reproduction/ei_dev_Test_gap_diagnostic_20261116/R2_actual_supervision_class_weights.csv').splitlines()))
assert next(x for x in weights if x['class_name']=='dry_amd')['preference_rows'] == '0'

counts = []
for c in classes:
    counts.append(dict(class_name=c, official_unique_train=sum(y==c for _,y in train),
        official_balanced_rows=sum(y==c for _,y in balanced), proposed_upstream_fit=fitcounts[c],
        proposed_upstream_excluded=holdcounts[c], existing_development79=sum(y==c for _,y in dev),
        proposed_balanced_fit_rows=max(fitcounts.values()), patient_count='UNKNOWN',
        exclusion_status='Proposed only; old models saw both sides; not a fresh research-independent split'))
table('划分数量与限制.csv', counts)
table('历史耗时与预算.csv', runtime)
reuse = [
 ('外部原始DINOv2预训练','可条件复用','必须是未被本任务覆盖的原始权重，核实文件SHA与来源；本轮未重新读取服务器大权重','nets/models.py:75-90'),
 ('CFP任务MoR、路由及分类头','必须重建','旧模型用过610记录；只在488拟合任务可训练部分','nets/base_net.py:73-88'),
 ('OCT任务MoR、路由及分类头','必须重建','同上；原始冻结DINO无需从零训练','nets/base_net.py:73-88'),
 ('EI两阶段MoR、INT投影、分类头与融合路由','必须重建','first/second均绑定新488单模态检查点，禁止加载旧全610任务模型','nets/models.py:156-209'),
 ('MSRA','必须重新初始化并训练','在新EI上仅用488；旧A_MSRA参数不能作为独立上游','reproduction/smsa_frozen_repair.py:8-23'),
 ('多OCT均值池化','规则可保留，缓存须重提','无可训练参数；新权重需要新特征；不重复历史图像哈希','Current frozen export receipt'),
 ('中心化中位数修正','本次不改规则，仅作固定诊断','已有新增错误反例；不在留出上搜索修正规则','Existing completed gap diagnosis'),
 ('第三模块候选和动作选择头','不复用已拟合权重，本阶段不训练','旧头用过488且依据122开发；真实训练外动作样本尚未形成','Existing locked split and supervision summaries'),
 ('DeMo、D2','不在当前成本链路','不是当前第三模块，禁止把旧DeMo训练费用混入','Current task scope'),
]
table('阶段与权重复用.csv', [dict(component=a, decision=b, reason=c, source=d) for a,b,c,d in reuse])

plan = {
 'status':'PLAN_ONLY_NO_TRAINING', 'hypothesis':'Are useful vs harmful correction cases still identifiable when their entire task-trained upstream excludes them?',
 'scope':'One upstream-chain diagnostic proposal, not new independent final validation',
 'class_order':classes, 'split_source':str(ROOT/'reproduction/trust4conflict_prior_anchor_repair_20261114/split_locked.json'),
 'upstream_fit_records':488, 'upstream_excluded_records':122,
 'patient_independence':'UNKNOWN', 'historically_unused_evaluation_data':'NOT_AVAILABLE in this plan',
 'proposed_order':['fresh CFP task adaptation on488','fresh OCT task adaptation on488','fresh EI on488 using new branch weights','fresh MSRA on488','frozen export of122','coverage audit only'],
 'original_development79_role':'Existing development selection only if explicitly locked before execution; never an independent final endpoint',
 'holdout122_role':'Parameter-training-excluded diagnostic only; never used for checkpoint choice; becomes meta-training if used to fit M3 later',
 'upstream_training_budget':'UNLOCKED; historical stopping steps are evidence, not silently adopted new caps',
 'training_configuration_reference':protocol['training_params'],
 'balancing_if_protocol_retained':{'fit_rows':936, 'rows_each_class':234, 'batch_size':8, 'trainer_inter_val':118, 'old_inter_val':147,
     'warning':'Same epochs and same updates differ. Explicit budget/scheduler choice required before any execution.'},
 'budget_reference_GPU_hours':hours, 'GPU_hour_price':'UNKNOWN',
 'budget_qualification':'Historical mixed-precision RTX3090 evidence sum, not a measured new488 runtime or guaranteed upper bound',
 'no_current_training':True, 'no_new_forward':True, 'no_Test_access':True,
 'no_M3_fitting':True, 'no_new_split_or_folds':True,
 'execution_gate':['resolve source bindings so every task checkpoint excludes122','lock update caps and scheduler without122 outcomes',
     'verify external pretrained origin','verify resource availability','log identity limitation','do not use122 for training and evaluation of same M3'],
 'stop_rules':['source leak or mismatched IDs:stop','nonfinite values or frozen-state mutation:stop',
     'absent or too sparse dry helpful/harmful correction cases:report coverage insufficiency; no fabricated pairs or re-splitting',
     'no incremental information relative to existing diagnostics:do not train M3',
     'after frozen coverage audit:stop and review; no automatic ablation or Test execution']
}
save('方案配置草案.json', json.dumps(plan, ensure_ascii=False, indent=2))

report = f'''# 训练外留出最小补救方案

## Material Passport
模式：plan。状态：方案与历史预算已核实，未启动任何训练或推理。日期：2026-11-16。

## 结论
不推倒三个模块，也不在旧Test上反复补救。现阶段暂停当前中位数修正与第三模块的扩展，保留原EI、MSRA及多OCT均值作为开发参照。最低成本的新信息来源是一条排除122条记录的上游链路，先检查真实训练外纠错监督是否存在，不立即训练第三模块。

这只是一个可选的开发诊断方案。现有122条记录已经参与过开发，重新训练只能移除新模型的参数训练接触，不能消除研究者对它们的历史选择影响；不能称为新的独立验证或患者级泛化。

## 为什么不能只重训小头
`nets/base_net.py:73-88`确认任务MoR及头参与训练；`nets/models.py:156-209`将任务单模态检查点加载到EI两阶段。`reproduction/smsa_frozen_repair.py:8-23`在任务EI上冻结并训练适配器。冻结不清除上游已接触122记录的信息。原始DINO可作为相同外部起点，任务CFP、OCT、EI及MSRA须在488上重建；缓存也随新权重重提。当前方案没有DeMo或D2训练环节。

## 唯一提议的执行顺序
1. 沿用已锁定488/122成员，不重新抽样，不创建新折。正式610记录与其成员、标签本次已完整对齐。
2. 只在488上依次拟合CFP任务适配、OCT任务适配、EI、MSRA。普通冻结骨干从外部原始预训练复用，任务拟合权重不得从旧610模型迁移。
3. 122不参与上述任何梯度、统计拟合或检查点选择。既有79只能作为反复使用的开发选择数据，其用途必须预先锁定。
4. 用新冻结链路提取122分数及必要特征，仅诊断正确、错误、可纠错与有害修正覆盖。先判断旧监督缺口是否改变。
5. 本阶段不拟合第三模块。若以后用122训练第三模块，122就成为元训练集，不能同时用于证明该小头有效；还需另设评价安排。需要全部训练记录的配套训练外预测时，再评估交叉拟合，不自动选择折数。

## 样本数量及信息上限
| 类别 | 正式唯一训练 | 新上游拟合 | 新上游排除 |
|---|---:|---:|---:|
''' + '\n'.join(f"|{x['class_name']}|{x['official_unique_train']}|{x['proposed_upstream_fit']}|{x['proposed_upstream_excluded']}|" for x in counts) + f'''

dry留出只有4条，一条变化即25个百分点召回率。没有依据计算能确认创新所需的患者样本量：独立患者数、预期效应及病例内关联均未知。不能声称122条足够；总共19条dry记录也不保证19名患者。历史R2有效偏好监督中dry为0条、PCV19行、wet90行；原始分类的平衡采样没有自动解决动作选择监督覆盖。不得通过重复记录、换留出、人工改标签补足。

## 历史GPU成本参照
| 阶段 | 历史秒数 | 历史更新数 |
|---|---:|---:|
''' + '\n'.join(f"|{x['stage']}|{x['measured_seconds']:.6f}|{x['updates']}|" for x in runtime) + f'''

相加为{reference_seconds:.6f}秒，即{hours:.6f} GPU小时，约1.58 GPU小时。前三项是完整610任务训练历史累计时间；MSRA用当前A_MSRA固定147步的真实回执；缓存用610条MSRA开关两次导出的真实耗时作保守参照，不把它冒称122单次提取耗时。日志本次重新读取并核对哈希。

该数值不是新488训练的实测或上界。阶段早停、更新预算、验证频率、GPU型号、加载及保存开销都会变化。若各阶段耗时在参考值的r倍，总成本为约1.58r GPU小时；r未知，不虚构低中高置信区间。K条同预算链路的算术参考为K×1.58，尚未选择K，也未包括嵌套拟合或最终模型成本。

历史设备为RTX3090；旧EI预检峰值约{cost['memory']['EI_fusion']['peak_cuda_GiB']:.3f}GiB，不能把冻结导出的{export['peak_allocated_bytes']/2**30:.3f}GiB当成训练显存。新方案训练显存和磁盘实际占用UNKNOWN。每小时单价UNKNOWN，租费公式为GPU小时×实际单价，加载、空闲计费及存储另外记录。工程适配与审计人力UNKNOWN。

## 不能直接启动旧Trainer的原因
`trainer.py:214-229`以验证AP保存best、连续10次不改善早停；`trainer.py:238-241`按inter_val验证。488平衡后应为936行、每类234，batch8下inter_val变为118，旧1168行是147。同训练轮数、同更新次数不是同一个预算，学习率warmup与cosine进度也随之改变。

历史CFP2940、OCT3234、EI1911是已观察到的结束步数，不是已经批准的新硬预算。不能只运行旧best点，也不能自动复制动态早停后承诺1.58小时。本报告保留原优化器、学习率、辅助损失配置作为起点，不搜索；真正启动前须单独锁定更新上限、调度、选点数据与新权重路径。草案明确标记UNLOCKED。

## 何时值得付出这笔成本
仅在研究目标是“核实训练外错误和动作监督覆盖是否发生变化”时，这一条链路有诊断价值。它不能证明机制有独立泛化收益，也不能修复患者身份元数据缺失。若必须直接获得小论文的独立评价证据，先补充可靠患者映射和未用于开发的兼容评价病例，比反复拆旧数据更重要。

若新留出仍没有dry的有效偏好样本，或两个分支共同出错占主导，应停止当前分支选择方向；缺的是可辨认纠错信息，不能靠再加选择头保证解决。若发现足够可修正案例，也只是允许下一阶段设计，不能直接认定第三模块成立。

## 本轮完成范围
本机只读源码、正式train/val标注、锁定成员、训练日志和历史回执；未访问原始图像、服务器、Test标签或预测，未推理、反向传播或创建优化器。读取了既有错误诊断目录内的训练监督汇总CSV，没有重跑历史诊断。所有新文件在独立目录，历史输入哈希前后复核。完成方案后停止。
'''
save('训练外留出最小方案.md', report)

unchanged = {p: sha(Path(p)) == expected for p, expected in INPUTS.items()}
assert all(unchanged.values())
table('输入来源与SHA256.csv', [dict(path=p, SHA256=s, unchanged=unchanged[p]) for p,s in INPUTS.items()])
save('执行日志.json', json.dumps(dict(status='PLAN_COMPLETE_NO_EXECUTION', actual_command='D:/python/python.exe '+str(__file__),
    elapsed_seconds=time.time()-START, inputs=list(INPUTS), input_integrity=unchanged,
    train_val_alignment='PASS', new_split_created=False, GPU_jobs=0, forwards=0, backwards=0, optimizer_steps=0,
    Test_arrays_read=False, historical_artifacts_modified=False, missing=['patient mapping','fresh independent evaluation records','new fixed training caps','GPU price','new runtime and disk measurement'],
    stop_reason='Planning completed; no automatic execution'), ensure_ascii=False, indent=2))
manifest = [f'{sha(p)}  {p.name}' for p in sorted(HERE.iterdir()) if p.is_file() and p.name != 'SHA256SUMS.txt']
manifest += [f'{s}  {p}' for p,s in INPUTS.items()]
save('SHA256SUMS.txt', '\n'.join(manifest)+'\n')
print(json.dumps(dict(status='COMPLETE', output=str(HERE), reference_GPU_hours=hours, input_count=len(INPUTS), counts=counts), ensure_ascii=False))
