from pathlib import Path
import json,csv,hashlib
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(n,s):
    with (HERE/n).open('x',encoding='utf-8') as f:f.write(s)
def save(n,z):write(n,json.dumps(z,ensure_ascii=False,indent=2,allow_nan=False))
def csvsave(n,rows):
    with (HERE/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
locked=read(HERE/'source_lock_before.json');sources=[]
for rel,h in locked.items():
    assert sha(ROOT/rel)==h,rel
    sources.append(dict(path=str(ROOT/rel),SHA256=h,verification='LOCAL_BEFORE_AFTER_MATCH',purpose='original source or historical frozen evidence'))
test=read(HERE/'synthetic_test_receipt.json');val=read(HERE/'validation_completed.json');vp=read(HERE/'validation_protocol.json')
assert test['state']=='PASS' and test['tests']==7 and val['state']=='PASS_ALL_THREE_BITWISE_FROZEN_INTERFACE'
assert sha(HERE/'interface_replay_outputs.npz')==val['output_SHA256']
ref=ROOT/vp['reference_relative'];assert sha(ref)==vp['reference_SHA256']
comparisons=[]
with np.load(HERE/'interface_replay_outputs.npz',allow_pickle=False) as a,np.load(ref,allow_pickle=False) as b:
    for k in ['ids','labels','counts','A_single','B_mean','C_mean_median']:
        assert np.array_equal(a[k],b[k]),k
        comparisons.append(dict(array=k,shape=str(a[k].shape),dtype=str(a[k].dtype),exact=True,max_abs_difference=float(abs(a[k]-b[k]).max()) if a[k].dtype.kind in 'if' else 'NOT_APPLICABLE'))
csvsave('真实接口逐值核验.csv',comparisons)
src=ROOT/'reproduction'/vp['upstream_run'];coverage=[]
for collection in ['fit_unique','fit_balance','heldout122']:
    path=src/'collections'/collection/'anno.txt';rows=[s.split('\t') for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    assert all(len(r)==2 for r in rows)
    ids=[r[0] for r in rows];seen={}
    for rid,label in rows:
        if rid in seen:assert seen[rid]==label
        seen[rid]=label
    labels=Counter(r[1] for r in rows);unique=Counter(seen.values());counts=Counter(len(rid.split(',')[1].split()) for rid in seen)
    for c in vp['class_order']:coverage.append(dict(collection=collection,class_name=c,rows=labels[c],unique_records=unique[c],total_candidate_count_distribution=json.dumps(counts,sort_keys=True)))
    sources.append(dict(path=str(path),SHA256=sha(path),verification='READ_FORMAL_METADATA_ONLY',purpose='existing split and balancing; no new split'))
fit=set(r[0] for r in [s.split('\t') for s in (src/'collections/fit_unique/anno.txt').read_text(encoding='utf-8-sig').splitlines() if s.strip()]);held=set(r[0] for r in [s.split('\t') for s in (src/'collections/heldout122/anno.txt').read_text(encoding='utf-8-sig').splitlines() if s.strip()])
assert len(fit)==488 and len(held)==122 and not(fit&held)
csvsave('正式记录与平衡采样核对.csv',coverage)
csvsave('原始输入SHA256.csv',sources)
for rel,h in vp['original_source_SHA256'].items():sources.append(dict(path='/root/autodl-tmp/ei_reproduction_20261017/code/'+rel,SHA256=h,verification='SERVER_BEFORE_AFTER_MATCH',purpose='locked original implementation'))
csvsave('完整源码来源清单.csv',sources)
save('后续匹配训练设计草案.json',dict(status='DRAFT_NOT_EXECUTED_BUDGET_NOT_LOCKED',source_EI_checkpoint_SHA256=vp['EI_checkpoint_SHA256'],arms=['frozen_original_EI_reference','single_readout_adaptation','all_OCT_mean_readout_adaptation'],stage1_policy='preserve original random-train/sorted-first-eval anchor',dataset_policy='both learned controls use identical BagBatch loader so record order/anchor/augmentation RNG consumption can be matched',fit_unique=488,fit_balanced_rows=936,heldout122='historically reused development only, no upstream gradient',potential_trainable_existing_parameters=['second_backbones.0.fc.weight','second_backbones.0.fc.bias','second_backbones.1.fc.weight','second_backbones.1.fc.bias','route.weight','route.bias'],parameter_count_formula='2*(768*4+4)+(1536*2+2)=9226',count_status='PROPOSED_EXISTING_PARAMETER_COUNT_NOT_ENABLED',new_parameters=0,loss='original EI helper; same auxiliary weights and prior_gaps in both controls',encoder_INT_MSRA_policy='all EI encoders/INT frozen eval; MSRA absent',optimizer='NOT_SET',learning_rate='NOT_SET',updates='NOT_SET',seeds='NOT_SET',Test=False,no_automatic_training=True,necessary_before_execution=['lock common optimizer/LR/update budget and input source','check group-wise initialized equivalence and frozen set','predeclare metric/class harm reporting and final evaluation limits']))
report=f'''# 模块二改版实施与核验报告

## Material Passport

- 范围：隔离工程改造、CPU合成测试及真实EI冻结接口重放。
- Verification Status: VERIFIED（实现不变量及前向一致性）；性能收益未验证，独立创新未成立。
- 实际训练与优化器更新：0；真实EI反向：0；Test和79例访问：0。

## 1. 修改的具体内容

原模块二的多OCT路径来自冻结评估探针，逐图CLS捕获中存在detach，不能直接作为训练路径。原`data/dataset.py`在训练和评估都只选一张图，导致第二阶段训练没有直接使用整个bag。

本次在独立目录增加`bag_data.py`和`bag_forward.py`，没有修改原文件：

- 训练和评估第二阶段都显式使用全部正式OCT候选；保持原第一阶段选择策略和增强，不把训练阶段随机anchor悄悄改成固定首张。
- 使用逐记录变长bag和有效mask，候选不会跨记录平均；辅助计算为保持批量布局重复的图像不进入该记录均值。
- postnorm CLS均值接原分类头和原路由，保留INT依赖。捕获的CLS保留自动微分图，使原第二阶段辅助损失能够作用于所有候选。
- 默认只用均值，不默认叠加中位数；中位数保留为历史推理开关，禁止将其重构融合用于训练而意外绕过原detach。
- 原融合损失的梯度分离、路由先验和原辅助损失权重均不变。新增参数0，未新增分类器、门控或损失。

这是对训练输入与读出接口的修正，不是已解决两张OCT相反证据的算法。K≤2时原中位数修正仍为零。

## 2. 实际验证

CPU合成测试7项全部通过：单图逐值保持、ragged均值与K1恒等、全部有效候选的辅助梯度、最终融合原分离边界、原损失算术、异常清理和数据anchor一致性。只对合成模型调用autograd.grad，原模型和真实样本没有执行反向；没有优化器或权重更新。

真实EI采用源检查点`{vp['EI_checkpoint_SHA256']}`，新488训练链，既有122开发记录。三个公开模式`single`、`mean`、`legacy_median_eval_only`全部122条最终logits逐值复现上一轮缓存，最大差均0；ID、标签、候选数量亦逐值一致。源模型状态前后均为`{val['EI_state_before']}`，原源码哈希匹配，临时hook均已清理。新增参数实际核验为{val['new_parameters']}。

GPU为{val['GPU']}，此次工程重放耗时{val['seconds']:.3f}秒，PyTorch峰值分配{val['peak_allocated_bytes']}字节；该耗时包含构建、三种模式前向和哈希，不作为未来训练时间估计。结束后GPU占用0。

前向保持原结果意味着：单图101/122、均值100/122、均值加中位数100/122仍成立。**没有把接口通过写成新增纠错，也没有重新挑选检查点或修改指标。**

## 3. 训练接口的准确边界

当前要求EI保持eval，避免候选多次前向中随机层改变INT/CFP上下文。eval允许自动微分，但不等于已支持完整骨干train模式。原`ProcessorEI.fit`接收两个定长张量，不能直接传新BagBatch；后续需独立bag循环及固定训练方案，本轮没有擅自替换生产处理器。

已提供`original_ei_loss_parts`构造原损失，未提供自动更新入口。未来若训练，必须明确开放哪些原参数。最低成本待评审方案是两路原第二阶段Linear头和原路由，共理论9,226个已有参数；该解冻尚未启用。

对照应为同源、同输入加载器、同参数集合、同初始值和同预算的“单图读出适配”与“多图均值读出适配”，保留完全冻结的EI。否则普通微调收益可能被误记为新聚合机制收益。具体优化器、学习率、步数尚未锁定，未启动训练。

## 4. 已保护的边界与剩余风险

- 新488训练链的正式拟合记录488条、平衡采样936行，dry仅15条唯一拟合记录；重复行不是新增病例。122条与拟合记录ID无交叉，但患者独立性未知。
- 原第一阶段随机训练anchor与固定评估anchor仍按原策略保留；本次统一的是第二阶段bag覆盖，不声称所有训练与评估操作完全相同。
- 原路由偏好、有限类别多样性、两候选可靠性尚未解决；不能保证读出适配会提升Macro-F1或mAP。
- 多次完整EI调用增加计算与潜在图存储；仅放开读出头时，冻结编码器输出无需保留其参数梯度图，但未来实际资源仍需实测。
- 不支持同一模型的并发hook调用、DataParallel或DDP；不将该隔离入口描述为并行生产实现。
- 122已经多轮参与开发，旧Test已使用，不能靠再次评价现有集合得到全新独立泛化证据。

## 5. 决策

本轮完成了可复用的模块二工程改版和逐值接口验证，停止默认使用中位数修正。它为下一步区分“通用读出优化”与“多图训练的额外作用”提供了接口，但尚未通过训练验证，也未解决病例级可靠性。

本轮到此停止，不启动训练，不增加新聚合函数、阈值、权重搜索或其他模块。下一步只能在固定匹配训练协议后进行受控比较，不能直接宣称模块二修复成功或论文创新成立。

## 6. 解释自审

11项统计解释检查覆盖：两种模式分别报告，不混淆不同上游（辛普森）；不推断病灶或患者机制（生态）；披露历史选择（选择偏倚）；不按真标签筛候选（碰撞）；披露类别支持（基础率）；不承诺旧高分重现（均值回归）；保留失败和边界（幸存者）；未增加搜索（多重探索）；固定工程路径（分析自由度）；接口一致不等于因果或收益（相关因果）；不由下降反推代码错误（反向因果）。
'''
write('模块二改版与接口核验报告.md',report)
save('completion_status.json',dict(status='ENGINEERING_REVISION_COMPLETE_STOPPED',new_parameters=0,original_sources_unchanged=True,synthetic_tests_passed=7,real_interface_replay='ALL_122_ALL_THREE_MODES_BITWISE_EXACT',real_EI_backward_calls=0,training_updates=0,optimizer_instantiated=False,Test=False,dev79=False,new_reliability_rule=False,performance_improvement='NOT_VERIFIED',production_ProcessorEI_fit_integration='NOT_IMPLEMENTED_USE_ISOLATED_BAG_API',training_budget='NOT_SET',no_automatic_followup=True))
save('execution_log.json',dict(commands=['D:/python/python.exe -B test_bag_interface.py (CPU synthetic only)','server venv/bin/python frozen_interface_validation.py (eval, inference_mode, CUDA BF16)','D:/python/python.exe -B finalize_revision.py (saved-output and source-hash audit)'],actual_inputs='source_lock_before.json; validation_protocol.json; 正式记录与平衡采样核对.csv; reference frozen ABC cache',real_images='only existing heldout122 candidates, no new selection',original_source_before_after_equal=True,model_state_before_after_equal=True,failed_tests=0,errors=[],not_executed=['optimizer creation','training','real-model backward','Test evaluation','79 evaluation','new hyperparameter search','original source edit'],stop_reason='Engineering/API modification and strict replay complete. Training budget and controlled loop are not authorized or locked.'))
files=sorted(x for x in HERE.iterdir() if x.is_file() and x.name!='SHA256SUMS.txt')
write('SHA256SUMS.txt','\n'.join(f'{sha(x)}  {x.name}' for x in files)+'\n')
print(json.dumps(dict(state='REVISION_AND_REPORT_COMPLETE',files=len(files)+1,report=str(HERE/'模块二改版与接口核验报告.md')),ensure_ascii=True))
