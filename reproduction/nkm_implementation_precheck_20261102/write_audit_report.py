"""Assemble audited observations; does not import torch or perform model calls."""
from pathlib import Path
import csv,json,hashlib,datetime
O=Path(__file__).resolve().parent;R=O/'runtime'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def put(name,text):
    with (O/name).open('x',encoding='utf-8') as f:f.write(text)
def jput(name,obj):put(name,json.dumps(obj,ensure_ascii=False,indent=2))
def table(name,rows):
    with (O/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
c=read(R/'completed.json');v=read(O/'independent_numeric_review.json');p=read(R/'padding_diagnostic.json');s=read(R/'serialization_diagnostic.json');protocol=read(O/'protocol.json')
rows=list(csv.DictReader((R/'shape_and_inverse_tests.csv').open(encoding='utf-8-sig')))
def maxcase(dtype,key):return max(float(a[key]) for a in rows if a['dtype']==dtype and a[key])
gradient=v['gradient_groups'];table('gradient_summary.csv',[{**a,'exact_zero_tensors':json.dumps(a['exact_zero_tensors'])} for a in gradient])
manifest=read(O/'input_manifest.json')
table('source_SHA256.csv',[dict(path=f,sha256=h,unchanged_after=True,role=('author_source' if 'author_source' in f else 'protected_input_or_audit_script')) for f,h in manifest.items()])
author=O/'author_source/utils/modelutils.py'
report=f'''# NKM实际实现零训练审计

完成时间：{c['time']}。结论：**768维与可微性通过；作者原码直接接入/训练为 NO-GO。** 未训练、未接入EI、未修改作者代码；下一步应先单独修复工程问题并复核，是否修复需另行指令。本轮已停止。

## 1. 实际来源与调用链

- 官方实现：Neuralized Kolmogorov Mean，QUANNs仓库；固定提交 `{c['source_commit']}`。
- [作者固定版本源码](https://github.com/tomastokar/Quasi-Arithmetic-Neural-Networks/blob/{c['source_commit']}/utils/modelutils.py)。本地逐字节来源：`{author}`，SHA256 `{manifest[str(author)]}`。
- `MLP` 第6—18行：带偏置线性层和ReLU；`RevNetBlock` 第21—67行：随机通道二分、F/G加性耦合及显式逆；`RevNet` 第70—88行：顺序正变换、逆序逆变换；`NKM` 第91—101行：psi→屏蔽无效位置→沿实例维平均→psi逆变换。
- 只执行以上四个原始AST类定义，未运行作者训练入口，也未导入其数据集/第三方训练依赖。`datautils.py`第27—62行的真实collate会将变长集合补齐到批次最长长度，证实padding问题与作者使用方式相关。

无补齐或全部位置有效时，作者计算：

`NKM(h_1,...,h_K) = psi^(-1)((1/K) sum psi(h_i))`。

它在可学习坐标系中平均，再映射回768维，**不是对每张OCT学习一个标量注意力权重**，与ABMIL的运算形式不同。这种技术差异不等于适用性、增益或原创性已成立。

## 2. 固定配置与768维接口

作者默认 `NKM(input_dim=768, num_blocks=2, psi_dims=[128])`；未扫描宽度、层数或初始化。

- 输入 `[B,K,768]`，布尔mask `[B,K]`，输出 `[B,768]`。768为偶数，每个耦合半支384维，实际形状通过。
- 合成测试 `(B,K)=(1,1),(4,1),(4,2),(4,3),(4,5),(4,6)`，FP32/FP64各6种，输出全部有限。
- 本地PyTorch `{c['torch_version']}`，CPU，4线程；核心探针耗时 `{c['seconds']:.6f}`秒。此时间**不是GPU训练耗时或EI完整推理耗时**。
- 作者核心只需PyTorch；审计文件读写另用NumPy和标准库。未安装包、未下载权重，无额外预训练需求。本次未实测CUDA/BF16/FP16及训练后可逆数值稳定性。

## 3. 可逆误差与单图恒等

| 检查 | FP32最大绝对误差 | FP64最大绝对误差 |
|---|---:|---:|
| psi逆(psi(x))与x | {maxcase('torch.float32','inverse_max_abs'):.12g} | {maxcase('torch.float64','inverse_max_abs'):.12g} |
| psi(psi逆(x))与x | {maxcase('torch.float32','reverse_inverse_max_abs'):.12g} | {maxcase('torch.float64','reverse_inverse_max_abs'):.12g} |
| K=1输出与原输入 | {maxcase('torch.float32','singleton_identity_max_abs'):.12g} | {maxcase('torch.float64','singleton_identity_max_abs'):.12g} |
| 实例倒序后的输出变化 | {maxcase('torch.float32','permutation_max_abs'):.12g} | {maxcase('torch.float64','permutation_max_abs'):.12g} |

可逆及单图恒等在数学上成立；浮点实测**不是逐位完全相等**。若未来要求K=1输出严格逐值不动，应在独立适配层直接旁路，此处未实施。

对历史真实缓存134条768维CLS，FP64可逆误差 `{c['real_inverse_FP64_max_abs']:.12g}`；42条单图记录恒等误差最大 `{c['real_singleton_identity_FP64_max_abs']:.12g}`。

以上误差来自有限输入范围及固定随机初始状态，不保证所有输入、精度和训练状态都同样稳定。

## 4. 参数量：实际为395,264

每个F/G为384→128→384，参数为 `384*128+128 +128*384+384 =98,816`；两块、每块F/G两支：`98,816*2*2=395,264`。

实际16个可训练参数张量、0个冻结参数张量、0个注册buffer；随机拆分mask存在但未注册。参数明细见`runtime/parameter_counts.csv`。它约为ABMIL的49,280参数的8.02倍，不能直接称为相同成本替代。

## 5. 梯度检查

- 768维合成K=1/K=3，FP32/FP64；历史真实特征K=1/K=2，FP64。所有参数梯度均存在且有限；多图有非零参数梯度，合成输入梯度也存在有限。
- 真实多图K=2固定标签无关目标的总参数梯度范数为 `{next(a['parameter_gradient_norm'] for a in gradient if a['source']=='real_val_features_label_free' and a['K']==2):.12g}`。
- K=1理论上输出与psi参数无关，所以参数梯度应为零。FP64真实K=1总范数 `{next(a['parameter_gradient_norm'] for a in gradient if a['source']=='real_val_features_label_free' and a['K']==1):.12g}` 是浮点抵消量级；部分张量严格为零。**不得把该残余当有效学习信号，也不得将K=1零梯度判为接口故障。**
- 小型8维、相同作者耦合结构的输入及全部参数有限差分`gradcheck`通过。此项不是768维全部参数的逐元素数值差分；768维检查是解析梯度存在/有限性检查。
- 使用`autograd.grad`计算梯度，但无优化器、无训练步、无权重更新；未计算分类损失、未读取标签用于梯度目标，未验证EI下游任务损失的完整梯度链。梯度通畅不代表能提升分类结果。

## 6. 两个已实测的直接接入阻断

### 6.1 mask分母错误，混合长度批次破坏结果

作者将无效位置置零后执行`mean(dim=1)`，分母是补齐长度L，不是真实实例数K：`psi逆(sum有效psi(h)/L)`。这不是变长集合要求的`psi逆(sum有效psi(h)/K)`。

- 合成K=[1,3]、补齐到L=6：与独立逐记录输出最大差 `{p['max_abs_vs_unpadded']:.12g}`；其中单图误差 `{p['row1_singleton_max_abs']:.12g}`。
- 同一79条历史记录补齐到6，与逐记录无补齐计算的最大差 `{c['real_padded_vs_ragged_max_abs']:.12g}`。
- **仅作为算术参考**，按有效K除后与逐记录结果最大差 `{c['real_valid_count_reference_vs_ragged_max_abs']:.12g}`。未修改/交付修复版模块。
- 全false mask未被作者代码拒绝，输出为psi逆(0)，实测范数 `{p['all_invalid_output_norm']:.12g}`；未来包装须拒绝空集合。

这说明直接复制作者NKM+padding会使记录的结果依赖同批其他记录的候选数量。无补齐逐记录或相同K分组避免分母问题，但仍须处理下面的序列化问题。

### 6.2 随机拆分mask未保存在state_dict

`RevNetBlock.mask`为普通Tensor属性，既非参数也非buffer。以不同种子重新构造同结构，再`strict=True`加载同一state_dict：无missing/unexpected keys，但两块mask分别有 `{s['different_split_mask_elements']}` 个位置不同，合成同一输入输出最大差 `{s['reload_output_max_abs']:.12g}`。

问题限定于**重新构造对象后只加载state_dict**；本轮未测整对象pickle，不宣称所有保存方式都会失效。未来应注册持久buffer或明确保存/恢复mask。本轮未修改作者实现；设备迁移行为也未做GPU实测。

## 7. 默认初始化不保留均值基线

作者F/G默认随机初始化，psi非恒等。多图NKM初始输出与算术均值不等，FP32合成最大差 `{maxcase('torch.float32','default_vs_arithmetic_mean_max_abs'):.12g}`。

因此，即使接口维度相同，也不能声称它在第0步复现现有均值池化分类结果。若以后要求恒等psi初始化，必须独立设计并验证梯度可启动、均值等价和参数保存，而非默认为作者已有功能；本轮未实现该改动。

## 8. 真实缓存来源和限制

- 使用`{protocol['val_features']}`；SHA256 `{manifest[protocol['val_features']]}`，shape `[134,768]`，79唯一ID、offset `[80]`，逐记录数量与offset一致、全部有限。
- 来源是2026-10-25布局一致性运行，其checkpoint SHA `{c['real_feature_checkpoint']}`；本次复核缓存与已有服务器SHA回执一致。
- 2026-10-31组件缓存来自**不同检查点**，只读取ID/count进行记录排列核对，不读取其特征/logits并入NKM。旧特征不冒充当前更新权重的特征。
- 本轮不加载EI模型、分类头或当前服务器检查点，不评价mAP/Accuracy，不读取原图；不据此证明当前EI集成成功或增益。标签数组未解码用于本轮诊断。
- 本轮只证明局部算子在历史真实尺度CLS上能够运算/求梯度。79例反复开发、患者映射未解决等限制不因本核验消失。

## 9. 独立复核和保护

NumPy独立实现小型fixture的MLP/正逆耦合/均值，输出与PyTorch差 `{v['output_max_abs_error']:.12g}`，逆误差 `{v['inverse_max_abs_error']:.12g}`。没有重复训练或运行EI。所有17个受保护输入前后SHA一致，含作者源码、EI源码、MSRA源码和读取缓存。

未产生训练检查点；`small_numeric_fixture.npz`只含随机初始化的小型合成算术复核数据，不是候选模型。前期一次UTF8文件按系统GBK读取产生元数据脚本错误，保留在执行说明；原文件未变，正式探针第一次执行成功，无训练失败或自动重试。

## 10. 最终决策

| 项目 | 判定 |
|---|---|
| 原作者768维输入输出 | PASS |
| 有效集合可逆及单图数学恒等 | PASS，浮点非逐位恒等 |
| 多图梯度 | PASS，单图理论无参数学习信号 |
| 默认参数量 | 395,264，已实测 |
| 原码变长补齐 | FAIL |
| state_dict持久化随机mask | FAIL |
| 默认多图均值初始等价 | FAIL |
| CUDA/BF16、当前EI端到端等价、分类收益 | NOT_RUN |

**NO-GO直接训练/接入；候选数学机制不因此被证明无效。** 若后续继续，最低限度是隔离工程修复与零训练复测：有效计数分母、持久mask、K=1严格旁路，以及明确是否要求均值等价初始化。仅修复bug并不构成论文创新。本轮不自动执行任何修复或新实验，也不推进其他模块。
'''
put('NKM实际实现零训练审计报告.md',report)
jput('execution_log.json',dict(completed=c['time'],primary_command='CUDA_VISIBLE_DEVICES=""; D:/python/python.exe probe_author_nkm.py',primary_exit=0,primary_seconds=c['seconds'],independent_command='D:/python/python.exe independent_numpy_review.py',independent_exit=0,assembly_command='D:/python/python.exe write_audit_report.py',source_fetch='Small official source files only, pinned commit and per-file URLs in author_manifest.json/additional_author_manifest.json',preliminary_error='One metadata-reader UnicodeDecodeError from implicit GBK read of UTF8 source; corrected explicit UTF8 before probe execution. No model failure or retraining.',read_inputs=list(manifest),read_receipts=['author_manifest.json','additional_author_manifest.json','repository_tree.json','protocol.json','input_manifest.json','pre_execution_review.json'],runtime_artifacts=[str(f.relative_to(O)) for f in sorted(R.iterdir()) if f.is_file()],EI_forward=0,GPU_tasks=0,optimizer_steps=0,classification_metrics=False,other_modules_advanced=False,stop_reason='Local audit complete; direct-copy padding and serialization blockers; no repair/training authorized in this turn'))
jput('completion_and_serial_review.json',dict(state='COMPLETED_WITH_BLOCKERS',reviewer='main agent serial',source_review='PASS author source hash pinned; 20261025 cache receipt verified; later checkpoint only ID/count alignment, no feature mixing',logic_review='PASS distinguish exact algebra and floating error; single-instance zero learning signal; padding and state_dict counterexamples reproducible; no classification claim',unsupported_information_review='PASS no GPU/BF16/training gain/innovation claim; full EI gradient and current feature equivalence NOT_RUN',independent_numeric_review='PASS NumPy fixture replay and parameter sum',direct_integration='NO_GO',training='NOT_RUN',original_files_unchanged=True,other_modules_advanced=False,stopped=True))
files=[f for f in O.rglob('*') if f.is_file() and f.name!='SHA256SUMS.txt']
put('SHA256SUMS.txt','\n'.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(O).as_posix()}' for f in sorted(files))+'\n'+'\n# Protected original inputs\n'+'\n'.join(f'{h}  {f}' for f,h in manifest.items())+'\n')
print('Report, gradient summary, source manifest, execution log, serial self-audit and SHA256SUMS written without overwrite.')
