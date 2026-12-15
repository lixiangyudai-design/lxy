"""Independently verify downloaded preflight receipts; write the audit report."""
from pathlib import Path
import csv, hashlib, json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
D=HERE/'verified_download'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,z):
    with (HERE/name).open('x',encoding='utf-8') as f:json.dump(z,f,ensure_ascii=False,indent=2,allow_nan=False)

manifest=read(HERE/'remote_output_manifest.json')
for n,e in manifest.items():assert sha(D/n)==e['SHA256'],n
done=read(D/'completed.json');forward=read(D/'forward_equivalence.json')
synthetic=read(HERE/'synthetic_check.json');proto=read(HERE/'protocol_locked.json')
assert done['status']=='PASS_ZERO_UPDATE_ENGINEERING_PREFLIGHT'
assert done['parameter_updates']==0 and not done['optimizer_created']
assert not done['heldout122'] and not done['development79'] and not done['Test']
assert done['original_sources_unchanged'] and done['original_checkpoints_unchanged']
assert synthetic['status']=='PASS' and forward['status']=='PASS_BITWISE_ALL'
grad=list(csv.DictReader((D/'gradient_paths.csv').open(encoding='utf-8-sig')))
resources=list(csv.DictReader((D/'memory_and_runtime.csv').open(encoding='utf-8-sig')))
table='|参数组|单图梯度范数|多图梯度范数|梯度张量数|\n|---|---:|---:|---:|\n'
for mode in ['single','mean']:
    rows=[r for r in grad if r['mode']==mode and r['loss_component']=='all_original_losses_accumulated8']
    assert sum(int(r['covered_tensors']) for r in rows)==790
    assert sum(int(r['nonzero_tensors']) for r in rows)==790
    assert all(float(r['norm'])>0 for r in rows)
for row in [r for r in grad if r['mode']=='single' and r['loss_component']=='all_original_losses_accumulated8']:
    peer=next(r for r in grad if r['mode']=='mean' and r['group']==row['group'] and r['loss_component']==row['loss_component'])
    table+=f"|{row['group']}|{float(row['norm']):.8f}|{float(peer['norm']):.8f}|{row['covered_tensors']}|\n"
for row in grad:
    if row['loss_component'] in ('fusion','route') and row['group']!='route':
        assert int(row['covered_tensors'])==0
assert done['storage']['delta_SHA256']==manifest['initial_trainable_delta.pt']['SHA256']
assert done['storage']['strict_full_state_reconstruction']
batch=read(D/'training_batch_manifest.json')
assert len(batch['records'])==8 and max(r['OCT_count'] for r in batch['records'])==5

draft=read(ROOT/'reproduction/ei_full_single_multi_training_feasibility_20261117/paired_training_protocol_DRAFT.json')
draft['status']='INTERFACE_AND_ZERO_UPDATE_PREFLIGHT_PASSED_NOT_STARTED'
draft['common'].update(microbatch_records=1,gradient_accumulation_records=8,
                       activation_checkpointing_both_arms=True,num_workers=0,
                       checkpoint_strategy='first-stage whole-module nonreentrant; second-stage original blocks nonreentrant; preserve RNG')
draft['storage']=dict(format='all original trainable tensors plus immutable full-EI frozen reference',
                      reference_checkpoint_SHA256=proto['input_SHA256']['checkpoints/EI/runs_0/best_model.pkl'],
                      initial_state_reconstruction='PASS_FULL_STATE_SHA256',
                      measured_initial_delta_bytes=done['storage']['delta_bytes'],
                      optimizer_and_final_checkpoint_sizes='NOT_MEASURED')
draft['preflight']=dict(report_directory=HERE.name,proof=done['status'],parameter_updates=0,
                       checked_records=8,max_OCT_candidates=5,original_trainable_tensors=790)
draft['unresolved']=['正式配对训练驱动尚未执行；本轮没有构建优化器或测试optimizer.step',
                     '完整1911步耗时与训练后效果UNKNOWN',
                     '实际SGD动量状态的额外显存及落盘大小未实测',
                     '122条仍是多轮使用的开发留出，患者级独立性UNKNOWN']
save('next_training_protocol.json',draft)

memory='|条件|微批量与累积|峰值已分配显存|峰值保留显存|预检耗时|\n|---|---|---:|---:|---:|\n'
for r in resources:
    memory+=f"|{r['mode']}|1条×8|{int(r['peak_allocated_bytes'])/2**30:.4f} GiB|{int(r['peak_reserved_bytes'])/2**30:.4f} GiB|{float(r['seconds']):.4f}秒|\n"
report=f'''## Material Passport

- 任务：原EI单OCT与多OCT完整训练接口零更新核验。
- Verification Status: VERIFIED（限定于下面实际执行的接口与梯度检查）。
- 状态：工程预检通过；正式训练未启动；分类性能未评价。

# 原EI多OCT完整训练接口零更新核验报告

## 1. 决策

本次独立接口通过了CPU合成测试和真实训练记录CUDA BF16预检。现在有实际依据开展固定的单图与多图匹配训练，不需要再依赖只训练9,226个读出参数的结果来判断完整原EI训练的多图作用。

本轮不创建优化器、不更新参数、不运行122条留出、79例开发验证或Test，不生成新的分类指标。工程通过不等于多图训练有效，也不等于任何论文创新成立。

## 2. 实际接入位置

新文件为`trainable_bag_forward.py`，原始项目文件未修改。

|阶段|输入与输出|复用与差异|
|---|---|---|
|第一阶段|每记录CFP与一个OCT锚点，各[1,1,3,448,448]；输出原分数与CLS|复用原first_backbones；两组锚点完全相同|
|INT|两个第一阶段CLS经原projs_cls；每方向[1,1,768]|原INT投影只计算一次并复用|
|第二阶段CFP|原CFP和OCT来源INT；输出CLS[1,768]|复用原pre/blocks/post与分类头|
|第二阶段OCT|同一记录各张OCT和同一CFP来源INT；逐张CLS[K,768]|S取锚点，M按K张取算术均值；未增加可训练参数|
|最终读出|两路分数[1,4]、拼接CLS[1,1536]与路由[1,2]|分类头、route及两处detach完全保留|

变长记录使用明确的候选分组和有效mask，补齐计算结果不参与均值。每条记录的损失权重相同，不因OCT数量较多而获得更多监督权重。第一阶段仍只用一个锚点，本轮没有改变这一机制。

## 3. 已执行的逐值检查

- CPU合成：原单图、旧均值接口、变长mask、K=1恒等、激活重计算前向及参数梯度逐值一致；参数与缓冲区未变化。
- 真实BF16：重新构建的完整EI初始状态SHA256与历史初始化一致：`{done['model_state_before_after_SHA256']}`。
- 在8条训练记录上，单图接口对原EI、均值接口对旧BagMeanForward，融合分数、两阶段分支分数和路由均逐值一致，最大差0。
- 8次K=1恒等检查通过；真实最大K=5记录上训练模式启用与关闭激活重计算的前向输出逐值一致。
- 第一阶段上下文、CFP第二阶段CLS与均值CLS也按实际缓存张量比较通过。

真实GPU没有另做两份完整梯度向量的逐值比较；该项逐值梯度比较只在CPU合成案例完成。真实GPU已完成的是原损失分项梯度路径、有限性、非零覆盖与冻结检查。不能把两者混为同一证据。

## 4. 实际梯度路径与冻结结果

依照原EI，融合分类损失及路由监督只到最终route；两处detach未删除。第一阶段和第二阶段辅助损失负责原分支、INT与MoR的学习。本次没有另加辅助损失或调整权重，只复用原配置。

两组各对相同8条训练记录累积梯度，不执行更新。790个原可训练张量全部存在有限非零梯度；冻结参数梯度均为None；所有梯度结束后清空。

{table}

分项梯度数据在`verified_download/gradient_paths.csv`。该表中分项损失的范数来自第一条诊断训练记录，总损失范数来自8条记录累积；不能把它们当作完整训练集统计或训练轨迹。

原始完整模型状态、冻结状态、源码与13项输入文件的SHA256前后核验通过。冻结状态哈希：`{done['frozen_before_after_SHA256']}`。

## 5. 显存和存储方案

{memory}

这不是历史batch8训练与新方案的等价速度对比。预检包含分项梯度归因，且未创建SGD动量、执行更新或保存最终训练检查点，不能直接乘1911估算总训练时长。

本次固定采用两组相同的1条记录微批量、8条记录梯度累积；两组均启用相同激活重计算。实际模型未发现BatchNorm，也未发现非零dropout或随机深度。该训练执行策略仍不同于历史直接batch8的BF16数值归约，因此不能拿旧终点充当此次唯一公平对照；两组均需重新训练。

本次实测显存只覆盖这一批8条唯一训练记录（包含最大K=5），并非逐一测量全部训练批次。配置预留显存余量，但不能声称全程绝无显存问题。

初始可训练参数增量文件实际{done['storage']['delta_bytes']:,}字节（{done['storage']['delta_bytes']/2**20:.3f} MiB）。引用未改动的原EI冻结状态、覆盖全部790个可训练张量后，完整状态SHA256与新构建初始模型一致。引用检查点中的旧可训练张量全部被替换，不作为新模型初始化来源。该增量文件仅是初始状态存储测试，未包含训练得到的新参数。

因此无需为每组重复存储1.4GB的完整冻结骨干。后续训练终点仍须进行同样的完整重建校验，实际优化器和最终文件大小尚未测量；不删除或覆盖任何历史文件。

## 6. 后续固定范围

配置已记录在`next_training_protocol.json`：S原单图与M多图均值各1911次更新、seed0、SGD学习率0.001、动量0.95、权重衰减0.0001、原warmup/cosine和损失权重不变，沿用fit488与平衡936行。两组CFP、锚点、增强协议、记录顺序和有效记录批量须一致。

本轮只准备并核验前向入口，没有执行正式配对训练驱动。下一阶段运行时还须核对每组同初始化、数据轨迹和学习率轨迹，并在非有限、梯度丢失、冻结项变化或重建失败时停止，不能自行重试或改变预算。

122条留出记录仍是已反复使用的开发数据，患者级独立性未知。即使下一步训练改善开发指标，也不能直接宣称已补救历史Test退化或取得独立泛化提升。先判断多图是否值得参与原EI学习，再决定是否重建MSRA和其他模块，不自动追加新模块。

## 7. 产物与执行证据

- `verified_download/completed.json`：真实执行完成回执。
- `verified_download/forward_equivalence.json`：11项逐值比较。
- `verified_download/training_batch_manifest.json`：实际训练记录、候选路径和锚点。
- `verified_download/gradient_paths.csv`：70行真实梯度统计。
- `verified_download/memory_and_runtime.csv`：实际显存与预检耗时。
- `verified_download/initial_trainable_delta.pt`：仅初始参数的重建验证文件。
- `protocol_locked.json`、输入与远程回执清单：固定范围和来源SHA256。
- `verified_download/process.log`：实际原始执行日志。

最终结论：**训练接口与零更新预检通过，可以准备运行一次固定配对训练；本轮未启动训练，未获得新的效果结论。**
'''
with (HERE/'原EI多OCT完整训练接口零更新核验报告.md').open('x',encoding='utf-8') as f:f.write(report)
save('local_independent_verification.json',dict(remote_files_SHA256_pass=len(manifest),
     each_arm_nonzero_trainable_tensor_count=790,real_GPU_gradient_vector_bitwise_comparison='NOT_RUN',
     synthetic_CPU_gradient_vector_bitwise_comparison='PASS',formal_training_started=False,
     Test_access=False,decision='ENGINEERING_PREFLIGHT_PASS_ONLY'))
source_rows=[]
for n,h in proto['input_SHA256'].items():source_rows.append(dict(scope='server_original_input',path=n,SHA256=h))
for n,e in manifest.items():source_rows.append(dict(scope='server_output_verified_local',path=n,SHA256=e['SHA256']))
for name,h in proto['new_code_SHA256'].items():
    assert sha(HERE/name)==h
    source_rows.append(dict(scope='new_local_and_server_code',path=name,SHA256=h))
with (HERE/'输入与产物来源SHA256.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,list(source_rows[0]));w.writeheader();w.writerows(source_rows)
lines=[f'{sha(p)}  {p.relative_to(HERE).as_posix()}' for p in sorted(HERE.rglob('*')) if p.is_file() and p.name!='SHA256SUMS.txt']
with (HERE/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
print(json.dumps(dict(status='PASS_AND_REPORTED',output_directory=str(HERE),verified_files=len(manifest),all_manifest_entries=len(lines))))
