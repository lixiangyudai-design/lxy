"""Verify downloaded receipts and produce the completed real-EI precheck report."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
H=Path(__file__).resolve().parent;S=H.parent/'ei_correction_calibration_protocol_20261118'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,v):
    with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def write(n,s):
    with (H/n).open('x',encoding='utf-8') as f:f.write(s)
def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
protocol=read(H/'protocol_locked.json');terminal=json.loads(read(H/'terminal_artifact_hashes_and_resource.json')['stdout'])
all_checks=[];gradients=[];batches=[];unique=set();independent=[]
for label,base in [('first_batch',H),('multi_OCT_coverage',H/'multi_OCT_coverage')]:
    d=base/'verified_download';s=read(d/'completed.json')
    assert s['status']=='REAL_EI_NATIVE_BF16_PRECHECK_PASS_STOPPED'
    assert s['source_checkpoint_SHA256']==protocol['source_checkpoint_SHA256']
    assert s['source_state_SHA256']==protocol['source_state_SHA256']
    assert all(s[k] for k in ['native_cache_reference_bitwise','original_parameters_buffers_unchanged',
        'all_original_gradients_none','all_original_eval','gate_parameters_buffers_unchanged','final_fusion_loss_detached_as_expected'])
    assert s['updates']==0 and not s['optimizer'] and not s['training_started']
    for name,digest in terminal[label].items():assert sha(d/name)==digest
    z=dict(np.load(d/'gradient_and_initial_outputs.npz',allow_pickle=False));rows=csvrows(d/'gradient_checks.csv')
    assert z['ids'].tolist()==s['record_ids'] and len(z['labels'])==8
    for row in rows:
        vector=z[row['method']+'_'+row['parameter']]
        assert np.isfinite(vector).all()
        norm=float(np.linalg.norm(vector.astype(np.float64)))
        assert abs(norm-float(row['norm']))<1e-6
        if row['parameter']=='author.fc.0.weight':assert norm==0
        else:assert norm>0
        gradients.append(dict(batch=label,**row))
    for condition in ['top1','top16']:
        assert np.array_equal(z[condition+'_final_logits'],z['baseline_logits'])
        assert s['variants'][condition]['parameters']==73728 and s['variants'][condition]['state_unchanged']
        assert all(v['prefix_and_INT_unchanged'] and v['patch_identity'] for v in s['variants'][condition]['trace'])
    assert all(q['max_abs_delta']==0 and q['bitwise_equal'] for q in s['all_initialization_checks'])
    all_checks.extend(dict(batch=label,**q) for q in s['all_initialization_checks'])
    unique.update(s['record_ids']);batches.append(dict(batch=label,N=s['records'],OCT_counts=s['OCT_counts'],
        class_counts=s['class_counts'],seconds=s['seconds'],peak_allocated_bytes=s['peak_allocated_bytes']))
    independent.append(dict(batch=label,downloaded_artifact_SHA256_match=True,arrays_bitwise_match=True,gradient_norms_match=True))
assert len(unique)==14 and max(batches[1]['OCT_counts'])==3 and min(batches[1]['OCT_counts'])==1
assert batches[1]['class_counts']==[2,2,2,2]
with (H/'真实梯度核验汇总.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(gradients[0]));w.writeheader();w.writerows(gradients)
with (H/'初始化逐值核验汇总.csv').open('x',encoding='utf-8-sig',newline='') as f:
    keys=list(dict.fromkeys(k for q in all_checks for k in q));w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(all_checks)
save('independent_real_precheck_verification.json',dict(status='PASS',checks=independent,
    compared_batches=2,record_evaluations=16,unique_training_records=14,
    initialization_comparisons=len(all_checks),all_maximum_differences_zero=True,updates=0))

# Concrete next comparison, fixed but NOT executed or implemented as a training task here.
cfg=read(S/'configs/EI.json')['training_params']
comparison=dict(status='FIXED_FOR_NEXT_CONTROLLED_EXPERIMENT_NOT_STARTED',date='2026-11-18',
    real_precheck_passed=True,source_checkpoint_SHA256=protocol['source_checkpoint_SHA256'],
    variants=[dict(name='DC_ONLY',frequency='top1'),dict(name='MULTISPECTRAL',frequency='top16')],
    unchanged=['original EI backbone parameters and buffers','CFP branch','first-stage INT','original second-stage head','native route formula','all-OCT mean'],
    gate=dict(location='OCT patches before final Transformer block',C=768,grid=[32,32],reduction=16,
        parameters=73728,seed=0,initialization='second FC zero, gain2*sigmoid',DCT_and_MLP='FP32',gate_cast='original token dtype'),
    fit=dict(unique_records=390,balanced_annotation=str(S/'collections/upstream_balance/anno.txt'),
        balanced_annotation_SHA256=sha(S/'collections/upstream_balance/anno.txt'),balanced_rows=748,rows_per_class=187,
        seed=0,batch_size=8,updates_per_variant=147,
        inputs='fixed eval preprocessing, sorted per-record OCT candidates, all OCT with original stage1 anchor; frozen-prefix adaptation, not original random-augmentation training',
        loss='original second-stage OCT CE after mean CLS',loss_weight=cfg['second_single_loss_weight'],
        auxiliary_other_losses=False,final_fusion_loss_used_for_gate=False,
        optimizer=cfg['optimizer'],lr=cfg['lr'],momentum=cfg['momentum'],weight_decay=cfg['weight_decay'],
        schedule='same original CosineWithWarmup convention',warmup_updates=94,cosine_total_updates=4700,eta_min=1e-7),
    evaluation=dict(records=97,steps=[0,147],intermediate_selection=False,
        comparison=['native mean baseline','DC_ONLY','MULTISPECTRAL'],
        metrics='existing single_label_metrics Softmax mAP/mAUC; Macro P/R/F1, mS2, Accuracy, confusion and all recalls',
        report='all corrections and new errors; compare against native baseline and DC_ONLY; ranking and argmax gains distinct'),
    protections=['stop on nonfinite loss/gradients','stop if original parameters/buffers change',
        'stop on loss of forward equivalence at step0','inspect unexpected persistent zero gate gradients after first effective update',
        'no extra updates, seeds, frequency variants or posthoc threshold searches',
        'class recall harms must be disclosed; no method superiority claim from accuracy alone'],
    no_97_labels_in_fit=True,development122=False,Test=False,
    frozen_prefix_cache='NOT_YET_EXPORTED; must use this checkpoint before last block, not postnorm CLS or old610 Patch cache',
    training_script='NOT_YET_IMPLEMENTED',GPU_training_cost='UNKNOWN',
    evidence_scope='exploratory developer calibration, not independent patient generalization')
save('下一组短程匹配对照固定配置.json',comparison)
save('real_precheck_status.json',dict(status='REAL_EI_PRECHECK_PASS_TRAINING_NOT_STARTED',
    source_checkpoint_SHA256=protocol['source_checkpoint_SHA256'],native_EI_BF16_path=True,new_gate_FP32=True,
    initialization_exact=True,auxiliary_gradient_pass=True,original_state_unchanged=True,
    first_batch_only_single=True,coverage_supplement_pass=True,unique_training_records=14,
    optimizer=False,updates=0,training_started=False,calibration97=False,development122=False,Test=False,
    next='implement current-checkpoint frozen-prefix cache and the fixed two-arm short comparison; this task stops before training'))
table='|批次|记录数|OCT候选数|类别计数 no/dry/PCV/wet|耗时秒|峰值GPU分配GiB|\n|---|---:|---|---|---:|---:|\n'
for q in batches:table+=f"|{q['batch']}|{q['N']}|{q['OCT_counts']}|{q['class_counts']}|{q['seconds']:.3f}|{q['peak_allocated_bytes']/1024**3:.3f}|\n"
gt='|批次|频率|前层梯度范数|末层梯度范数|OCT辅助CE|\n|---|---|---:|---:|---:|\n'
for label in ['first_batch','multi_OCT_coverage']:
    for method in ['top1','top16']:
        a,b=[r for r in gradients if r['batch']==label and r['method']==method]
        gt+=f"|{label}|{method}|{float(a['norm']):.8f}|{float(b['norm']):.8f}|{float(a['auxiliary_CE']):.10f}|\n"
report=f'''# FcaNet真实EI零更新接入预检报告

## Material Passport

日期：2026-11-18。状态：**REAL_EI_PRECHECK_PASS_TRAINING_NOT_STARTED**。本次恢复服务器后已实际完成，不再是前轮本地合成结果。任务仅为真实接口、初始化等价性、零更新梯度和冻结检查，没有训练或评价模块收益。

## 1. 固定输入及覆盖补充

使用新390原EI检查点，SHA256 `{protocol['source_checkpoint_SHA256']}`；模型state SHA256 `{protocol['source_state_SHA256']}`。当前模型无MSRA。来源配置、源码、正式upstream_unique标注及同源390特征缓存均按锁定哈希核验。

原协议固定取首8条训练记录，实际均只有一张OCT。因此该批次通过后，没有将它冒充多图均值通过；新增独立multi_OCT_coverage补充批次，保留首轮脚本和结果不变。补充只按训练元数据每类取2条，优先原顺序最早多OCT记录；no_amd没有多OCT，取原顺序前2条。未使用预测、错误或开发标签选择记录，覆盖修正记录在coverage_amendment.json。

{table}

两批共16个记录次、**14条唯一训练记录**；no_amd两条重复覆盖。原训练数据目录中的存在性检查打印390条标签计数，但只有选中的批次图像被读入前向，没有390全量前向，也没有97/122/Test前向。

## 2. 接入与初始化逐值结果

在OCT最后一个Transformer块的临时前置钩子中，仅处理1024个Patch；真实输入448×448，Patch14×14，网格32×32，原CLS+4个register和末尾1个INT均保留。两版是同一作者FC头、同一初始化，分别top1与top16；新增参数各73728，DCT及MLP按FP32计算，再按原Token类型回写；原EI按CUDA BF16路径运行。

所有{len(all_checks)}项数值比较最大绝对差均为0：首先复现原390缓存对应记录的单图/均值logits与两路CLS，再检查新门控无梯度、有梯度前向的最终logits、CFP/OCT分支分数、均值CLS及路由。没有放宽容差或换参考缓存。每次钩子还检查Patch初始恒等以及CLS/register/INT前缀后缀未改。

多OCT逐图特征仍走原最后块和norm，按有效候选求原均值，再通过原OCT头与原路由。没有沿用旧路由输出模拟新结果，也没有改成逐图概率平均。

## 3. 实际梯度结果

{gt}

两组的梯度均存在且有限，末层非零。前层初始为0，因为末层权重为0，这是预先规定的正常情况。本轮没有做更新来人为产生前层非零梯度；后续只能在正常训练首次有效更新后检查它。

原第二阶段OCT辅助CE可以训练新增门控；**原最终融合CE仍与门控分离**，这与原EI的route_feature.detach和out_scores.detach一致，不把这项预期分离记为程序故障，也没有删除detach。后续固定方案据此采用原OCT辅助CE，不宣称用最终融合CE训练门控。

## 4. 冻结、资源与独立复核

两批均检查：原EI参数与缓冲区state哈希前后完全相同，原参数requires_grad=False且grad=None，原模块全eval，新增门控参数/缓冲区也没有变化。使用autograd.grad提取梯度，没有创建优化器或执行参数更新；钩子结束移除。原源码与检查点文件哈希前后不变。

服务器为RTX3090，两批实测总时长{sum(q['seconds'] for q in batches):.3f}秒，峰值分配取较大批次为{max(q['peak_allocated_bytes'] for q in batches)/1024**3:.3f}GiB；这是预检成本，不是147步训练估计。服务器终点GPU任务列表为空。

回传文件与服务器SHA256逐项一致。另从保存NPZ复算两版最终logits与原基线逐值一致、各梯度向量有限及其范数与CSV一致；未重新运行模型或拟合任何参数来完成复核。

## 5. 下一步已固定，但未启动

已生成“下一组短程匹配对照固定配置.json”：DC-only和top16两组，参数各73728，seed0、batch8、各147次更新，沿用已核实SGD lr0.001/momentum0.95/weight_decay0.0001，原暖启动/余弦调度约定，使用390允许记录及748行平衡协议。原模块全部冻结，仅门控FC训练；输入为同源冻结前段、固定eval预处理、多OCT全部候选，和原随机增强训练有区别，两组严格相同。

只在第0与147步评价97条，既和原均值基线比较，也和DC-only比较；完整披露mAP、Macro-F1、准确数、混淆矩阵、逐类召回、纠错和新增错误。原97条已参与多轮开发，不称独立泛化。122和Test不访问，不追加频率、种子、步数或调参。

**本轮没有导出全量末块前令牌，也没有实现或启动正式训练脚本。** 后续需使用当前检查点的真正末块前序列缓存，不能拿已有postnorm CLS或旧610模型Patch缓存替代。真实训练耗时与显存仍UNKNOWN。

当前结论是：两版满足进入固定短程对照的工程条件；没有证据表明它们已经改善分类，更没有把接口通过等同创新点成立。本轮到此停止。
'''
write('真实EI零更新接入预检报告.md',report)
save('execution_log_real_precheck.json',dict(status='COMPLETE_PRECHECK_PASS_STOPPED',
    phases=['server restored and idle verified','one fixed8 training batch','metadata-only multi-OCT coverage amendment','one mixed8 training batch','download SHA256 and independent saved-array verification','fixed next comparison configuration'],
    original_sources_edited=False,original_weights_updated=False,updates=0,optimizer=False,
    no_validation_or_Test=True,first_protocol_and_results_preserved=True,
    actual_real_forward_records_unique=14,real_forward_record_evaluations=16,
    next_training_started=False,errors=[],coverage_gap_found_and_resolved='first batch all single OCT; independent class-balanced mixed bag supplement',
    CUDA_BF16_original_EI=True,new_gate_precision='FP32',terminal_GPU_processes=terminal['GPU_processes']))
lines=[]
for q in sorted(H.rglob('*')):
    if q.is_file() and q.name not in ['SHA256SUMS.txt','SHA256SUMS_real_precheck.txt']:
        lines.append(f'{sha(q)}  {q.relative_to(H)}')
write('SHA256SUMS_real_precheck.txt','\n'.join(lines)+'\n')
print(json.dumps(dict(status='COMPLETE_REAL_EI_PRECHECK_PASS_NO_TRAINING',unique_records=14,comparisons=len(all_checks),max_abs_difference=0,
    report=str(H/'真实EI零更新接入预检报告.md')),ensure_ascii=True))
