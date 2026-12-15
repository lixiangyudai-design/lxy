"""File-only report assembly; no model execution or classification metrics."""
from pathlib import Path
from datetime import datetime,timezone
import json,csv,hashlib
H=Path(__file__).resolve().parent;V=H/'verified_download'
def read(n):return json.loads((V/n).read_text(encoding='utf-8'))
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
d=read('diagnosis_result.json');f=read('precision_fix_result.json');first=read('first_failure.json')
assert d['cases']==41 and d['original_violation_cases']==9
assert f['status']=='ISOLATED_FP32_INPUT_FORWARD_INTERFACE_PASS' and f['real_cases']==41
with (V/'precision_fix_cases.csv').open(encoding='utf-8-sig') as x:rows=list(csv.DictReader(x))
assert len(rows)==44 and all(float(r['error'])<=1e-6 for r in rows)
assert max(float(r['error']) for r in rows)==f['max_attention_sum_error']
save('local_fix_recalculation.json',dict(rows=44,real=41,synthetic=3,all_same_threshold_pass=True,reported_max_verified=True))
npcheck=json.loads((H/'numpy_independent_recalculation.json').read_text())
report=f'''# DSMIL注意力归一化数值定位与独立精度修正

## Material Passport

- 日期：2026-11-08；单主智能体串行执行。
- 结论：**原CPU FP32路径的归一化误差已复现并定位；独立精度修正版通过固定范围的CPU前向接口检查。没有训练效果结论。**
- 原EI、均值池化、第二模块、原路由、原作者源码和旧失败记录均保留。
- 实际只用既有Patch缓存做CPU前向；未重跑EI、未反向、未创建优化器、未访问Test、未计算分类指标。

## 1. 原失败重现与具体样本

严格复用原先相同的随机种子0、4个CPU线程、作者固定提交80465ed534ac49b5e550833da56c27936f0b9440及原先选定的输入顺序。每划分按OCT候选数量分组取首条记录，仅以候选数和原顺序选择；不读取标签用于选择，不搜索样本。每图1024×768个上下文化Patch构成一个bag。

覆盖验证5条记录的21个图像bag、训练5条记录的20个图像bag，共41个真实输入；不是41个独立患者，也不是全体610+79记录的DSMIL推理。

首次失败位于验证集原索引{first['index']}，模态{first['modality']}，该记录有{first['candidate_count']}张OCT，输入顺序编号{first['order']}（0起）。

完整记录ID：`{first['record_id']}`。

原FP32列和：{first['original_mass_fp32']}。
最大偏差：{first['original_error_fp32']:.17g}；原预设门槛1e-6，故确实不通过。
将原权重改用FP64求和后偏差仍为{first['original_error_fp64']:.17g}，说明偏差已经存在于Softmax产生的FP32权重中，不能仅靠更精确求和消除。

该输入的Softmax前分数范围为{first['score_min']:.8g}至{first['score_max']:.8g}，全部有限，没有观察到溢出或巨大分数。权重与同分数FP64参考的逐项最大差约{first['original_vs_ref64_max_abs']:.8g}，很多很小的同向偏差累计成超过1e-6的列质量偏差。

## 2. 固定数学参照结果

没有更换输入特征、学习参数、温度、类别、样本或验收阈值。对完全相同的Softmax输入分数进行精度及布局诊断：

| 计算方式 | 41个真实输入最大列和误差 |
|---|---:|
| 作者原FP32 Softmax，FP32求和 | {d['max_original_error_fp32']:.17g} |
| 原FP32权重，FP64求和 | {d['max_original_error_sum_fp64']:.17g} |
| 同分数FP64 Softmax，FP64求和 | {d['max_ref64_error']:.17g} |
| FP64 Softmax后转回FP32，FP32求和 | {d['max_ref64_cast32_error']:.17g} |
| 等价转置连续布局，FP32 Softmax及求和 | {d['max_layout_control_fp32_error']:.17g} |

原实现共9/41个输入超出既定1e-6门槛，其中验证4个、训练5个。独立NumPy以相同保存分数计算稳定FP64 Softmax，与Torch FP64参考的最大差为{npcheck['max_difference_to_torch_FP64']:.17g}。

证据支持：**本次失败来自该环境中原FP32归一化计算路径的数值误差，而非1024×768接口维度冲突。** 布局也会影响FP32结果；没有进一步剖析PyTorch底层内核，不能把原因精确归于某一条机器指令。运行环境Torch {d['torch_version']}，CPU，4线程；不能外推所有版本、设备或精度。

## 3. 最小修正及同标准复核

新文件precision_safe_dsmil.py仅在独立子类中改为：

```python
A = torch.softmax(scores, dim=0, dtype=torch.float64).to(scores.dtype)
```

其余实例分类、关键实例选择、查询映射、除sqrt(128)、Softmax归一化轴、特征聚合和最终读出不变。严格加载原随机初始化的同一组参数，参数仍为130312，没有新增学习参数。原作者文件、原EI和历史失败文件没有修改。

修正使用更高精度计算同一数学归一化，不是调整或重新归一化疾病概率，也不是更换疾病分类规则。输出注意力仍为FP32。

| 检查 | 实际结果 |
|---|---|
| 原先41个真实图像bag | 全部通过原1e-6门槛 |
| 合成1、7、1024实例 | 全部通过形状、有限性、列和检查 |
| 最大列和误差 | {f['max_attention_sum_error']:.17g} |
| 相同输入重复前向 | 全部逐值一致 |
| 实例分类分数 | 与作者原实现逐值相同 |
| 修正注意力与FP64数学参考转回FP32 | 全部逐值相同 |
| 单实例聚合 | 权重严格为1，四份聚合特征均等于该实例 |
| 合成输入实例重排 | 按原预设浮点标准通过 |
| 参数与缓冲区 | 前后未变，与原作者参数相同 |

修正版bag logits与原作者浮点输出的最大绝对差为{f['max_original_to_fixed_bag_logit_difference']:.17g}。因此不能宣称修正版全部输出与原作者逐值相同；实例分数相同和bag分数略有舍入差异必须区分。没有计算预测类别是否变化或任何分类指标。

## 4. 当前框架保持情况

本轮完全没有加载原EI模型或调用其前向，只读取上一轮已核验的完整Patch。既有均值池化、中心化中位数校正、原分类头和原路由不接收DSMIL输出，没有更改。已有原基线输出仍保持上一轮已验证的版本；本轮没有重新评价它。

既有Patch文件、元数据及作者源码在本轮前后SHA256均匹配。没有重新提取5.20GiB缓存；本机仅下载数值诊断、小型注意力数组、CSV及回执。全部原失败证据保留。

## 5. 可以与不可以得出的结论

**可以：** 768维完整Patch可以作为DSMIL输入；在CPU FP32输入下，采用独立精度修正的聚合器通过本轮固定范围的前向接口检查。上次停止的具体数值阻断已解除。

**不可以：** 尚未验证梯度、GPU或BF16接口、训练稳定性、超过CLS的新增信息、PCV/wet纠错、并入最终输出后的基线等价性、临床病灶定位或独立泛化。接口通过不等于模块有效，精度修正也不是新的研究创新。

因此决策为：**接口可用，可进入受控读出实验的方案评审；本轮不自动训练、不并联融合、不改变前两个模块。** 后续最有价值的问题是类别关键实例机制能否超过相同输入下取消关键选择的对照及CLS读出，而不是继续微调归一化阈值。

所有文件保存于独立目录，旧报告不更正覆盖；本报告补充解释旧失败。执行后停止，服务器保持开启。
'''
with (H/'DSMIL数值定位与精度修正报告.md').open('x',encoding='utf-8') as x:x.write(report)
save('completion_status.json',dict(completed=datetime.now(timezone.utc).isoformat(),status='NUMERICAL_CAUSE_REPRODUCED_PRECISION_FIX_INTERFACE_PASS',training='NOT_RUN',decision='CPU_FORWARD_INTERFACE_READY_FOR_CONTROLLED_DESIGN_REVIEW',original_threshold_unchanged=True,original_author_source_unchanged=True,original_mean_and_module2_unchanged=True,EI_rerun=False,Test=False,stop=True))
print('Report and local independent numerical checks saved.')
