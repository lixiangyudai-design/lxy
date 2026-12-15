"""Finalize the completed synthetic-only review; do not run the real model."""
from pathlib import Path
import json,csv,hashlib,datetime,collections
import torch
from detail_view_interface import plan_crops

H=Path(__file__).resolve().parent;R=H.parent
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
def text(n,v):
 with (H/n).open('x',encoding='utf-8') as f:f.write(v)
probe=json.loads((H/'synthetic_checks.json').read_text(encoding='utf-8'))
assert len(probe['checks'])==16 and all(t['state']=='PASS' for t in probe['checks'])
pins=json.loads((H/'input_SHA256.json').read_text(encoding='utf-8'))
for p,sha in pins.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha
metadata=json.loads(Path(next(p for p in pins if p.endswith('candidate_image_manifest.json'))).read_text(encoding='utf-8'))
records=json.loads(Path(next(p for p in pins if p.endswith('authorized_records.json'))).read_text(encoding='utf-8'))
work=json.loads((H/'metadata_workload_summary.json').read_text(encoding='utf-8'))

# Source-specific prefix contract counterexample, not an encoder execution.
token_indices=torch.arange(1030)
correct=token_indices[5:1029];wrong=token_indices[6:]
assert len(wrong)==len(correct)==1024
assert wrong[0]==6 and wrong[-1]==1029 and correct[0]==5 and correct[-1]==1028
save('S2_special_token_counterexample.json',dict(scope='synthetic token indices only',
 correct_patch_range=[5,1029],true_prefix=5,tail_INT_index=1029,
 num_prefix5_remaining=1025,remaining_square=False,
 forced_num_prefix6_remaining=1024,remaining_square_but_semantically_wrong=True,
 forced6_drops_first_patch=True,forced6_includes_tail_INT=True,
 action='Do not force prefix6 to make square; separate tailINT explicitly'))

# Future smoke selection: one training example per existing shape, no labels.
selected={}
for rec in records:
 if rec['split']!='train':continue
 for image_index,path in enumerate(sorted(rec['OCT_paths'])):
  shape=tuple(metadata[path]['decoded_shape'][:2])
  if shape in selected:continue
  boxes=plan_crops(*shape)
  selected[shape]=dict(split='train',record_id=rec['record_id'],OCT_image_index=image_index,
    OCT_path=path,height=shape[0],width=shape[1],local_views_per_arm=len(boxes),
    paired_local_views=2*len(boxes),basis='First formal training record/image for this shape in existing authorized list; labels ignored',
    state='NOT_RUN')
assert len(selected)==8
cases=list(selected.values())
save('future_training_smoke_selection_NOT_RUN.json',dict(cases=cases,
 image_cases=8,unique_records=len({r['record_id'] for r in cases}),
 local_views_two_arms=sum(r['paired_local_views'] for r in cases),
 original_baseline_forward_cost='UNKNOWN; exact cached baseline linkage must be checked',
 real_image_reads=0,real_model_forwards=0,automatic_execution=False))

report=r'''# OCT原提供细节视图：零训练接口审查

## Material Passport

本轮为原提供OCT局部视图与448退化视图的接口审查。只读已有train/val元数据、已知源码及前轮固定S²源码；像素与token实验均为CPU合成输入。没有读取真实图像、运行EI/骨干/分类头、创建优化器、反向、训练或访问Test。未连接服务器。

## 结论

**非方形成对视图、像素预处理与记录级INT对应的独立合成接口通过；真实EI接口和原基线逐值复现仍NOT_RUN。允许提交一次小规模冻结真实样本核验，不进入训练。**

这不是完整S²移植，也不是已经有效的第三模块。作者S²的方形输入、前缀布局和通道拼接不能原样套进EI。当前独立脚本只准备和核验成对视图及特征导出契约，未实现新的聚合、分类器、loss或门控。

## 1. 原框架接口已确认到哪一步

|项目|实际源码/既有证据|本轮含义|
|---|---|---|
|模型图像输入|ei_fusion.py:94–101，两模态字典，每模态[B,I,3,448,448]|保留原全局路径，不能直接替换为S²的单路[B,3,H,W]函数|
|OCT的INT来源|第一阶段CFP CLS经projs_cls['1_0']，输出[B,1,768]|原记录上下文固定，局部视图只改变第二阶段OCT输入|
|INT位置|ei_fusion.py:154–162实际cat([图token,prompt])；MSRA同样保留尾部prompt|**INT在尾部，不是prefix**|
|真实历史末层布局|DSMIL核验报告与export_and_probe.py:27–30，1030×768|CLS索引0，register1:5，Patch5:1029，INT1029|
|MSRA位置|smsa_patch_adapter.py:68–89，最后Transformer block前只改Patch|保持原调用，不增加MSRA层，也不改变其输入1024Patch要求|
|原均值/稳健读出|已有controlled_readout、collect_bags及当前第二模块|不将局部视图当新OCT候选，不覆盖原CLS或改原头/路由|

末层布局来自已核验历史运行及其实际导出代码，不是本轮加载权重重新测量。未来真实核验仍须在同一模型上重新断言布局、状态哈希和基线。

## 2. S²特殊token问题的明确反例

作者S²把num_prefix_token指定数量从开头取走，再把剩余序列当平方空间网格。EI共1030个token：

- 设置真实前缀5后，剩1025，包含1024Patch与尾部INT，不能reshape32×32。
- 为强行凑平方而设前缀6，虽剩1024，却会删除第一个Patch，并把尾部INT放进空间网格；形状正确而语义错误。

用合成token索引已验证这个反例，见S2_special_token_counterexample.json。**不能靠调num_prefix_token强行通过。** 本轮明确只导出CLS和Patch切片，prefix与尾部INT分别保留，不执行原S²空间重拼与通道拼接。

## 3. 本轮固定的非方形坐标规则

这是用于接口审查的一套规则，不是根据疾病标签或效果选择的最优方案：

1. 同一张原提供图像高H、宽W，方形视图边长s=min(448,H,W)。
2. 行列按s步长推进，最后一行/列锚定边缘，保证整张图覆盖；边缘重叠明确记录，不偷偷删除边界、不补零、不把原长方形整体挤成方形。
3. 对当前13张496×384的OCT，用384方形视图，再在两组中同样放到448；这是放大，不能称增加原生信息。
4. 原图组B与退化组C使用完全相同的坐标。C先执行原448整体resize和clip，再映回原H×W坐标系，因此包含两次插值；B/C差异不能不经验证直接解释为病灶细节。
5. 每个局部视图采用原EI评估像素流程，最终FP32、contiguous、[3,448,448]。原全局448路径不改变。

当前八种真实尺寸（仅读已有清单）每张图的局部视图数为：

|H×W|局部视图数/每组|
|---|---:|
|496×384|2|
|496×512|4|
|496×768|4|
|496×1024|6|
|496×1536|8|
|650×512|4|
|650×1024|6|
|885×512|4|

部分边缘视图高度重叠；这可能产生冗余和明显计算开销，不是假装每个视图都是独立病例。未因开销较大再改网格或选择有利区域。

## 4. 16项合成/元数据检查与1项token反例

- 八种实际尺寸加448×448与224×224两种边界尺寸：共10项几何/像素检查，覆盖完整、坐标不越界、B/C输出形状与dtype相同。
- 原EI预处理：从真实Geo/Color/OurAug和BaseDataset.aug_img源码AST提取像素函数，对合成输入比较；全部在转FP32/contiguous后逐值相同。未实例化数据集、未读取原图。
- 坐标仅依赖尺寸，不使用标签、置信度或注意力：1项。
- 合成常量图原图/退化图一致、结果有限：1项。
- 混合记录、不同候选图数、不同视图数和条件的批次，按record_id获取同一INT提示：1项。回调是明确的fake encoder，只制造标记token，未调用真实模型。
- 错误token长度拒绝：1项。
- CLS/register/Patch/尾部INT正确分离且输入不变：1项。
- 全689条正式记录的元数据视图计划：1项。
- 额外token反例单独保存：证明“prefix6凑平方”会发生语义错误，不混充为真实模型验证。

全部合成检查通过，不等于原EI等价性通过。没有计算新的mAP、Accuracy或预测类别。

## 5. 层级与INT配对

新接口保留record_id、原OCT图像索引、crop索引和B/C条件。不得将所有crop直接扁平化为原第二模块的OCT候选：否则长图或裁剪较多的图像会被赋予更大权重，改变已有第二模块语义。

合成调度接受[b,1,3,448,448]与按明确record_id重复的[b,1,768]提示，返回逐视图CLS/patch形状及完整来源。它不是实际EI encoder；未来宜复用已有原生冻结前向/锚定钩子：第一阶段OCT保持原排序首图，CFP不变，全部INT投影保持基线，只改变第二阶段OCT视图，不手工拼A/B不同上下文的特征。

新增视图不进入原分类头、路由或中位数读出，所有原基线输出应走原路径。独立导出的[V,768]只是特征资源，尚无新聚合和分类设计。

## 6. 从元数据算出的工作量，不是实测GPU耗时

|集合|唯一记录|原OCT图像|每组局部视图|B/C两组局部视图|
|---|---:|---:|---:|---:|
|train|610|952|4074|8148|
|val|79|134|554|1108|
|合计|689|1086|4628|9256|

以上均为未来计划的图像编码项数，不是已执行前向次数、独立病例数或新增训练量；并行批处理调用次数也不等于9256。原基线复现、第一阶段与CFP上下文等开销还未计入；因此真实GPU时间、显存、FPS均UNKNOWN。

不直接全量提取。下一次最小真实接口核验可先从正式train中每种尺寸取第一个记录/图像，坐标和筛选不使用标签；8个图像案例、两组共76个局部视图，具体清单在future_training_smoke_selection_NOT_RUN.json。清单仅计划，未读取这些图像、未执行冻结前向，更不启动训练。

## 7. 真实阶段仍缺什么、何时停止

以下均NOT_RUN：

1. 活服务器上的当前EI+MSRA+第二模块检查点SHA及模型参数/缓冲区状态前后比较。
2. 同记录、同布局、同精度的原448基线logits、原CLS与INT提示逐值复现。
3. 76个真实局部视图的原生第二阶段冻结导出和记录/提示一致性。
4. 原图与退化图是否产生可区分且有用的疾病信息；目前合成像素差异不能回答。
5. 任何新读出拟合、额外净纠错、类别保护、独立泛化。

未来前3项任一失败即停，不通过放宽误差、伪造prefix或跨上下文拼接继续。不在本轮挑选新尺度、门控或损失；局部新特征若后续不能超过退化视图及全局匹配对照，就不据此开发第三模块。

## 最终处置

目前结论是**合成接口可行，真实模型尚未核验，训练仍NO-GO**。原两个模块继续保留；不修改历史源码或检查点，不运行原S²模型代码、不安装einops，不访问Test。S²-inspired细节视图适配不宣称完整复现S²，也不宣称独立创新已经成立。
'''
text('OCT细节视图零训练接口审查报告.md',report)
now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
save('review_1_sources.json',dict(state='PASS',time=now,basis='Existing train/val-only manifest and689formalrecords; sourceAST pixel reference; historical1030token receipt; alloriginalfilehashes unchanged'))
save('review_2_logic.json',dict(state='PASS',time=now,basis='Synthetic compatibility distinct from realEI; preserves record-image-crop hierarchy; avoids tailINT/prefix confusion; counts distinct from actual execution'))
save('review_3_unverified.json',dict(state='PASS_WITH_LIMITS',time=now,unverified=['RealEI equivalent baseline','Live model hash','Real feature distinction','Classification increment','Runtime GPU cost','Clinical/independent generalization','Original innovation']))
save('execution_log.json',dict(completed=now,
 commands=['D:/python/python.exe audit_interface.py','D:/python/python.exe finalize_review.py'],
 original_source_reads=list(pins),synthetic_checks=16,extra_token_index_case=1,
 actual_real_image_reads=0,actual_EI_forwards=0,actual_GPU_tasks=0,optimizer_created=False,
 backward=False,training_updates=0,Test=False,server_operations=False,
 new_installs=False,original_files_unchanged=True,
 actual_synthetic_elapsed_seconds=probe['elapsed_seconds'],
 failed_checks=[],stop='Synthetic interface completed; no realmodel ortraining executed'))
save('completion_status.json',dict(state='COMPLETED_SYNTHETIC_INTERFACE_AUDIT',completed=now,
 source_static='PASS',synthetic='PASS_16_CHECKS_PLUS_TOKEN_COUNTEREXAMPLE',
 real_EI_baseline_equivalence='NOT_RUN',real_feature_export='NOT_RUN',classification='NOT_RUN',
 decision='READY_FOR_SMALL_FROZEN_REAL_INTERFACE_REVIEW_ONLY',training='NO_GO',
 new_learned_parameters=0,automatic_next=False,server_keep_on=True))
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
 for p in sorted(H.iterdir()):
  if p.is_file() and p.name!='SHA256SUMS.txt':f.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n')
print(json.dumps(dict(state='REVIEW_SAVED',real_cases_planned=len(cases),smoke_views_planned=sum(r['paired_local_views'] for r in cases),
 actual_real_forwards=0,training=False,report=str(H/'OCT细节视图零训练接口审查报告.md')),ensure_ascii=True))
