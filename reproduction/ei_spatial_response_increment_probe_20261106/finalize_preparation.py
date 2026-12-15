"""Record preparation, static checks and explicit missing real-experiment status."""
from pathlib import Path
import ast,hashlib,json
from datetime import datetime,timezone,timedelta
from spatial_response import unit
H=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)

def main():
 python_files=sorted(H.glob('*.py'))
 for p in python_files:ast.parse(p.read_text(encoding='utf-8'),filename=str(p))
 payload=read(H/'payload_SHA256.json');assert all(sha(H/n)==d for n,d in payload.items())
 protocol=read(H/'fixed_probe_protocol.json');assert len(protocol['new_arms'])==2 and protocol['optimizer']['steps']==200
 source=read(H/'input_manifest.json')
 for n in ['train_baseline_reference.npz','val_baseline_reference.npz','reference_live_outputs.npz','train_previous_local.npz','val_previous_local.npz']:
  expected=next(d for p,d in source.items() if p.endswith('/'+n));assert sha(H/n)==expected,n
 ck=protocol['reuse_CLS_and_local_controls'];assert sha(ck['path'])==ck['sha256'] and sha(ck['predictions'])==ck['predictions_sha256']
 synthetic=unit();assert synthetic['status']=='SYNTHETIC_PASS_ONLY' and synthetic['parameter_updates']==0
 assert not (H/'probe_started.json').exists() and not (H/'verified_download').exists()
 stamp=datetime.now(timezone(timedelta(hours=8))).isoformat()
 save('preparation_complete.json',dict(time=stamp,state='WAITING_SERVER_REAL_EXPERIMENT_NOT_RUN',
  user_latest_constraint='目前没有服务器',network_last_observation='33346 connection refused',
  static_python_AST='PASS',source_payload_SHA='PASS',historical_reference_SHA='PASS',synthetic_tests=synthetic,
  real_EI_forwards=0,real_feature_maps='NOT_AVAILABLE',real_data_head_fits=0,parameter_updates=0,classification_metrics='NOT_RUN',
  existing_CLS_controls='Pinned for reuse; no retraining or new79endpoint evaluation',
  source_review='PASS for preparation only: known frozen same-state capture adapted;actual source maps still missing',
  logic_review='PASS: descriptor differs for equal mean/cov distributions;same histogram shuffled control;new arms match6516params;original classifier untouched at zero init',
  unsupported_claim_review='PASS: no real-data efficacy,new lesion evidence,independent generalization or module novelty asserted',
  no_Test=True,no_gpu_tasks=True,no_automation=True,server_power_actions=0,
  next='Await usable server,verify exact sources/state/resources,run one frozen map capture,then only two fixedCPUdiagnostic heads if capture passes;stop on failed gate'))
 report=f'''# 空间邻接读出的固定验证准备

时间：{stamp}。**状态：准备完成，等待服务器；真实验证未运行。** 用户已说明目前没有服务器。没有真实模型前向、真实数据读出拟合或新分类结果。

## 唯一待检验问题

同一图像内部，不同类别方向响应在相邻Patch间的联合变化，是否能在当前CLS和均值/协方差统计之外提供额外类别区分依据？

原EI、INT、MSRA和Transformer已经处理空间信息。本任务不声称原框架忽略空间，也不声称当前误判由空间信息丢失引起。拟增加的是显式邻接统计读出；是否补充了现有CLS中未被有效利用的信息，必须由对照判断。

## 与上轮的具体差别

上一轮只保存每模态4个均值与10个协方差值，打乱同一图像的Patch排列后这些量不变。新增统计为最终归一化Patch在冻结原fc四个方向上的水平、垂直邻接交叉乘积：每方向16值、每模态32值、两模态64值。OCT依旧对同一记录全部有效候选等权汇总，单图同样适用。

每图先去空间均值，用一个全图RMS消除整体幅度，数值下限1e-12仅保护常量输入。没有使用标签选Patch、选切片、设阈值或确定位置。投影方向原本只在CLS上训练，因此这些统计不是已校准的病灶概率，也不代表已确认的解剖关系。

## 最小固定对照

| 条件 | 诊断读出参数 | 本轮拟合 |
|---|---:|---|
| 当前冻结基线 | 原模型保留 | 不更新 |
| 已有CLS读出 | 6148 | 复用旧端点，不重训 |
| 已有CLS＋均值/协方差 | 6260 | 复用旧端点，不重训 |
| CLS＋旧统计＋原排列邻接 | 6516 | 固定200次CPU更新 |
| CLS＋旧统计＋打乱排列邻接 | 6516 | 固定200次CPU更新 |

打乱只作用于新读出的图内Patch排列，同一位置的4维向量整体移动，保持每图全部Patch取值及其均值/协方差分布。原EI不会接收打乱输入，原70/79基线不变。排列由固定种子、数据集合和整数来源序号确定，与标签无关。

两组新读出均从零权重开始，起点逐值保留原输出。沿用同一488条拟合、122条内部开发记录、fit-only归一化、类别平衡交叉熵、Adam学习率0.001和200次全批更新，无中间选点、无参数搜索、无新种子。当前上游模型使用过全部610记录，122只能称内部开发，不能称OOF或患者级独立评价。

## 什么结果才支持继续

原排列读出的正确数与Macro-F1必须同时严格超过冻结基线、旧CLS、旧统计及打乱对照，并保护基线mAP、mS2和各类别召回。只增加参数、只改善概率或排序、或只比某一个弱对照好，均不算证明新增纠错。

内部条件未通过，就停止，不计算训练后候选79例结果。只有通过后，才一次性比较冻结基线、复用旧CLS/旧统计及两个新端点在79例上的结果；继续保护mAP、mS2和各类召回，正确数和F1需超过所有固定对照。这仍是反复使用开发数据上的探索，不构成显著性、患者独立泛化或临床有效证据。

## 目前实际完成了什么

- 独立邻接统计、图内打乱、真实冻结提取与CPU读出脚本已准备并通过Python语法检查；输入小缓存和原控制端点的SHA已核对。
- 合成张量检查通过：均值、协方差和Patch取值分布相同的排列可以具有不同邻接统计；图内打乱可复现且保留Patch向量；单图可用，常量输入有限；零初始化保持基线，合成读出梯度有限非零。没有创建优化器或更新参数。
- 合成结果只证明统计的数学性质与代码连接，**不证明疾病分类增益，也不证明EI空间信息不足**。
- 缺少当前模型的完整4×32×32投影响应图。现有28值统计不能逆推出这些图，不能拿旧缓存伪造真实对照。probe_spatial.py默认仅报告缺失依赖，不会自动拟合。

服务器恢复后只需一次必要冻结提取，输出610条训练、79条验证的CFP及全部OCT投影图，并逐值核对原输出与旧28值。1775张视图的FP32响应图原始容量为{protocol['new_maps_storage']['FP32_uncompressed_bytes']/2**20:.3f}MiB，不需要下载大模型或保存完整768维Patch。此前同模型冻结提取实测{protocol['historical_cost']['previous_same_state_frozen_export_seconds']:.3f}秒；本次新增提取的真实耗时与费用仍UNKNOWN。

## 恢复入口与停止点

1. 获得可用服务器后先核对路径、模型/源码SHA、原state及GPU占用，不重启、不打断其他任务。
2. 只向新任务目录上传payload，使用launcher.py调用extract_frozen_maps.py；任一原输出、CLS、旧统计或冻结状态不匹配即停止。
3. 提取通过后下载新小缓存与回执。probe_spatial.py默认是依赖状态检查；明确执行--fit才运行上述两组200次CPU拟合。
4. 保存独立复核和逐样本取舍，未通过条件不延长、不换种子、不新增结构。

本轮到准备阶段停止，等待服务器资源。没有新增科学性能结论，没有把这个统计读出认定为第三模块。
'''
 with (H/'准备说明与固定验证方案.md').open('x',encoding='utf-8') as f:f.write(report)
 with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for p in sorted(H.iterdir()):
   if p.is_file() and p.name!='SHA256SUMS.txt':f.write(f'{sha(p)}  {p.name}\n')
 print(json.dumps(dict(status='PREPARATION_COMPLETE_ONLY',real_experiment='NOT_RUN',parameter_updates=0,report=str(H/'准备说明与固定验证方案.md')),ensure_ascii=False))

if __name__=='__main__':main()
