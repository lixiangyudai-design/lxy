"""Local file-only verification and factual failure report. No torch or metrics."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,hashlib,csv
import numpy as np
H=Path(__file__).resolve().parent;V=H/'verified_download';R=H.parent/'ei_raw_patch_region_probe_20261108'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
c=read(V/'file_audit_after_failure.json');failure=read(V/'failed.json');exit=read(V/'pipeline_exit.json');hashes=read(V/'export_SHA256.json')
assert c['status']=='RAW_PATCH_FILES_VERIFIED_INTERFACE_FAILED' and exit['exit_code']==1
rows=[]
for split,n in [('train',610),('val',79)]:
 file=V/f'{split}_metadata.npz';assert sha(file)==hashes[file.name]
 with np.load(file,allow_pickle=False) as z,np.load(R/f'{split}_baseline_reference.npz',allow_pickle=False) as ref:
  assert len(z['ids'])==n
  for k in ref.files:assert np.array_equal(z[k],ref[k]),split+'/'+k
  for i,rid in enumerate(z['ids']):
   rows.append(dict(split=split,index=i,record_id=str(rid),label=int(z['labels'][i]),OCT_candidates=int(z['counts'][i]),OCT_offset_start=int(z['offsets'][i]),OCT_offset_stop=int(z['offsets'][i+1]),patches_per_image=1024,channels=768,baseline_arrays_exact=True))
with (H/'record_patch_input_inventory.csv').open('x',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
save('local_independent_verification.json',dict(train_and_val_metadata_hashes_verified=True,all_baseline_arrays_exact_again=True,record_rows=len(rows),large_raw_features_downloaded=False,large_raw_features_qualification='Remote independent file hashes/shapes/all-value finite scan; local metadata verified',candidate_forward_retried=False,new_classification_metrics=False))
done=datetime.fromtimestamp(exit['unix'],timezone(timedelta(hours=8))).isoformat()
text=f'''# 完整Patch输入与DSMIL隔离接口核验

## Material Passport

- 执行结束：{done}；主智能体独立串行。
- 状态：**完整Patch输入核验通过；真实DSMIL接口触发预定数值检查，未完整通过。停止，不训练。**
- 服务器33346；均值池化、第二模块及最终预测路径均保留，DSMIL没有接入最终预测。

## 1. 实际完成的输入与基线核验

本轮冻结原EI，仅导出第二阶段最后Transformer和原norm之后的完整Patch。每图原序列1030个令牌，取索引5至1028的1024个768维Patch；排除CLS、4个register和末尾INT。原计算使用BF16，保存为无额外量化损失的FP32数组。

| 划分 | 记录 | 实际CFP图像 | OCT候选图像 | 每图Patch |
|---|---:|---:|---:|---|
| 训练 | 610 | 610 | 952 | 1024×768 |
| 验证 | 79 | 79 | 134 | 1024×768 |

CFP采用实际评估路径选择的一张图像；不把记录内所有CFP候选都算作已导出。训练OCT候选数覆盖1至5，验证覆盖1、2、3、4、6。完整记录ID、候选路径与offset已对齐。

GPU提取阶段约110.57秒完成全部610及79例，原CLS、分支分数、均值分数、原路由及第二模块校正后的最终分数逐值匹配已有缓存。后续独立文件核验和本机元数据复核再次比较全部原数组。没有重新计算分类指标，也没有保存DSMIL分类结果用于评价。

四份完整Patch数组保留在服务器本任务目录，合计约5.20GiB，未下载至本机。每个文件均独立检查shape、FP32类型、全量有限性及SHA256，见verified_download/file_audit_after_failure.json和export_SHA256.json。元数据及小文件已下载。

## 2. DSMIL实际检查范围及失败位置

只在CPU建立作者固定提交80465ed534ac49b5e550833da56c27936f0b9440的聚合器，输入维度768、4类；参数数目130312的断言已通过。全部参数冻结，eval和inference_mode；没有优化器、反向或参数更新。

按预定顺序先执行1、7、1024实例的合成输入形状、有限性、注意力列和及实例重排检查，再进入真实Patch循环。执行轨迹证明已到真实循环，但逐项数值列表只在全部通过后才写盘，故合成检查的具体误差值及真实样本通过数量没有留下独立回执，不能补填。

真实输入按每个划分的候选数分组取首条记录，未按标签、预测或效果挑选；每张图像是独立bag，没有混合跨记录Patch。

**实际停止：export_and_probe.py第129行，真实Patch注意力权重每列之和与1的最大绝对误差不超过1e-6的断言未通过。**

- 失败阶段：{failure['stage']}。
- 总运行耗时约{failure['seconds']:.2f}秒，流水线exit=1；实际Python已退出。
- 出错的具体记录、模态和误差值：**UNKNOWN_NOT_SAVED**。断言未带数值且详细列表尚未落盘，这是本次日志设计不足。
- 失败前执行了该次输出形状和有限性断言；不代表所有真实输入均通过。
- FP32 Softmax及长向量求和的数值累加差异是可能解释，**未证实**；没有具体误差，不能断言只是舍入误差，也不能判定作者算法存在缺陷。
- 没有修改阈值、重跑前向、重新提取或启动训练。

这不是分类效果实验，不能据此说DSMIL无效或不能识别PCV。

## 3. 保护当前两模块的证据

1. 均值池化、原分类头、中心化中位数校正和原路由均沿用原路径；新的DSMIL只读取复制到CPU的Patch。
2. 训练和验证全部基线数组分别通过服务器与本机独立逐值核验；既有最终预测不变。
3. 原源码及原检查点文件在失败后独立SHA256复核未变。
4. 原模型内存state前后相等、所有eval和grad为None的断言在进入CPU阶段前已通过；但独立frozen_state.json在后续失败前尚未写出，**不冒充存在该回执**。原模型state来源为277f569862b5e079fd1a30dd8a56e43e0881f03149339fd3ce5fadc780e6f8dc。
5. 无训练、无Test访问、无新分类指标，无DSMIL输出融合。

## 4. 决策及下一步边界

| 项目 | 结论 |
|---|---|
| 完整Patch输入、记录/候选/offset | PASS，缓存可保留复用 |
| 原均值池化及第二模块输出 | PASS，全部逐值复现 |
| 原源码/检查点文件保护 | PASS，事后哈希一致 |
| DSMIL结构参数核对 | 130312断言通过；完整接口回执未生成 |
| 真实DSMIL前向检查 | FAILED_PRESET_CHECK |
| 新信息是否超过CLS | NOT_RUN |
| 分类收益、是否解决PCV/wet混淆 | NOT_RUN |
| 训练 | NO-GO，本轮不启动 |

如果以后继续，最低成本的下一项只应是针对已缓存输入查清数值检查：先补足具体样本和误差记录，核对累加精度与检查依据，再决定接口能否通过。无需重新运行EI或导出完整Patch。该项不在本轮自动执行，更不能跳到训练或依验证标签选Patch。

接口通过本身不能证明新增判别信息、第三创新成立或独立泛化。已有79例反复开发、122例上游训练暴露、dry仅19条及患者映射缺失的限制保持。

本轮结束，现场与失败日志保留，服务器保持开启。
'''
with (H/'完整Patch输入与DSMIL隔离接口核验报告.md').open('x',encoding='utf-8') as f:f.write(text)
print(json.dumps(dict(status='FILE_EXPORT_VERIFIED_INTERFACE_FAILED',ended=done,report=str(H/'完整Patch输入与DSMIL隔离接口核验报告.md')),ensure_ascii=False))
