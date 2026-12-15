"""Read-only source/metadata/literature synthesis. No image or model execution."""
from pathlib import Path
import json, csv, hashlib, datetime

H=Path(__file__).resolve().parent; R=H.parent; ROOT=R.parent
READ={}
def read(p):
 b=p.read_bytes();READ[str(p)]=hashlib.sha256(b).hexdigest();return b
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
def text(n,v):
 with (H/n).open('x',encoding='utf-8') as f:f.write(v)
def csvsave(n,v):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(v[0]));w.writeheader();w.writerows(v)

meta=json.loads(read(H/'existing_image_resolution_metadata.json'))
original=json.loads(read(Path(meta['source'])))
assert hashlib.sha256(Path(meta['source']).read_bytes()).hexdigest()==meta['SHA256']
assert sum(k.startswith('oct/') for k in original)==1086
for v in original.values():
 assert {r['split'] for r in v['references']} <= {'train','val'}

historical=[
 ('ei_local_response_probe_20261106/局部响应增量判别信息检验报告.md','原fc四类方向均值与协方差','没有超过CLS和打乱统计的专属分类收益','不重复这28值方案'),
 ('ei_spatial_response_increment_probe_20261106/空间邻接读出验证报告_20261108.md','固定类别方向的空间邻接','原排列未胜打乱对照','不重复低阶邻接统计'),
 ('ei_raw_patch_region_probe_20261108/原始Patch读出对照报告.md','最终768维Patch四分区均值','未超过重复全局均值对照，类别保护未通过','不把特征分区重命名后重跑'),
 ('cmsa_single_screen_20261105/CMSA单组短程训练审计报告.md','CMSA局部跨模态交互','纠正1例、新错1例，净0，未过保护','不直接再加泛化交叉注意力'),
 ('lmf_mlp_paired_screen_20261104/LMF与MLP单组对照审计报告.md','CLS低秩双线性融合','LMF与相近MLP均未过原基线保护','不重复CLS乘积头'),
 ('ei_patch_response_distribution_audit_20261109/Patch响应分布与双流纠错审计报告.md','响应分布决定双流可靠性','独有组各1例，描述范围重叠，证据不足','不按分布统计自动做门控'),
 ('pct_correct_preservation_run_20261109/PCT正确样本保护单组实验报告.md','正确样本KL保护','训练KL降低但负向翻转增加','不继续给当前max分支叠保护损失'),
 ('elodi_ldi_formula_code_audit_20261109/ELODI_LDI公式与代码审查报告.md','LDI输出约束','接口可接，仍软约束；单教师可退化为输出增量正则','不当作新增判别信息'),
]
histrows=[]
for p,method,fact,decision in historical:
 path=R/p;read(path);histrows.append(dict(method=method,evidence=fact,decision=decision,path=str(path),SHA256=READ[str(path)]))
csvsave('历史方向与排除依据.csv',histrows)
for p in ['nets/ei_fusion.py','data/dataset.py','data/augmentation.py','data/geometric_transformer.py','reproduction/smsa_patch_adapter.py',
          'reproduction/ei_oct_multi_instance_zero_train_20261025/protocol.json',
          'reproduction/ei_oct_multi_instance_zero_train_20261025/input_verification_summary.json',
          'reproduction/ei_dsmil_patch_interface_20261108/protocol.json',
          'reproduction/pct_correct_preservation_run_20261109/input_pins.json']:
 read(ROOT/p)
sources=json.loads(read(H/'author_sources.json'))
for s in sources:
 assert s['state']=='FETCHED'
 assert hashlib.sha256(read(Path(s['path']))).hexdigest()==s['sha256']
verify=json.loads(read(H/'author_source_verification.json'));assert verify['source_git_blobs']=='PASS'

candidates=[
 dict(rank=1,direction='原提供OCT图像的细节保持、多尺度局部视图',reference='S2-Wrapper, When Do We Not Need Larger Vision Models?, ECCV2024',paper='https://arxiv.org/html/2403.13043v2',code='https://github.com/bfshi/scaling_on_scales',new_information='在448整体缩放前提取的局部视图；可能保留原提供图像被下采样弱化的像素细节',actual_evidence='既有train/val元数据OCT1086张，多种非方形且大于448尺寸；当前输入8x1x3x448x448；数据增强明确resize',unproven='没有证明丢失内容与疾病错分有关，没有新前向或分类收益',compatibility='作者master只支持方形；多尺度拼接升维；必须单独审查INT上下文及prefix，不可一行替换原EI',decision='唯一优先：GO_TO_SOURCE_AND_INTERFACE_REVIEW_ONLY；训练NO-GO'),
 dict(rank=2,direction='原始Patch通道关系的二阶读出',reference='RiemGCP, ICLR2025；GCP基础机制更早已有',paper='https://arxiv.org/abs/2407.10484',code='https://github.com/GitZH-Chen/RiemGCP',new_information='不经原四分类投影的通道联合变化，可覆盖其零空间方向',actual_evidence='线性投影下Cov(HW)=W^T Cov(H)W，不等同完整通道协方差；只是表达能力差异',unproven='原始高维协方差是否有额外疾病信息；小样本和归一化风险；四类方向协方差已有失败',compatibility='原代码BCHW且含BN/ReLU/FP64及矩阵平方根；不能照搬旧超参或认为GCP新创',decision='备选，不与S2同时推进'),
 dict(rank=3,direction='只更换协方差矩阵求解器',reference='Halley-SVD, NeurIPS2025',paper='https://proceedings.neurips.cc/paper_files/paper/2025/file/1292cf2ff215e3c857c34c32336413a5-Paper-Conference.pdf',code='NOT_VERIFIED_public_supplementary_code',new_information='没有新增输入信息，主要改善已有GCP归一化的优化稳定性',actual_evidence='作者论文讨论iSQRT-COV与SVD稳定性及谱过度平坦化',unproven='当前EI尚未有GCP数值瓶颈，缺问题对应性',compatibility='非当前必要组件',decision='排除，不因2025新论文就引入'),
]
csvsave('候选方向排序.csv',candidates)

report=r'''# 第三模块新增判别信息来源筛查

## Material Passport

本轮只读取本地源码、已有报告、已有图像尺寸元数据和作者论文/公开源码。不读原图，不重新扫描图像目录，不运行模型前向、特征提取、反向或训练；未访问Test，未连接服务器。新目录与历史实验分离。

## 决策

**只优先保留一个研究入口：OCT原提供图像的细节保持与多尺度局部视图，参考S²-Wrapper（ECCV2024）。** 这是进入源码/接口审查的候选，不是已有效的第三模块；本轮不批准训练。

当前真实证据支持的是“现有流程把较大、非方形的OCT统一变成448×448”，而不是“这就是PCV/wet错分根因”。更大的图像未必包含额外有效光学细节，分辨率差异也可能只是重采样；只有未来的同位置退化对照能检验它的判别价值。

## 1. 不再重复什么

历史矩阵见同目录CSV。原fc四类方向的均值/协方差、固定邻接、四分区768维Patch、CLS低秩乘积、CMSA、响应分布门控、max/mean补充读出及正确样本KL等都有结果或明确证据缺口。它们的失败不能证明所有局部信息无用，也不能允许换个名字继续同一试验。

尤其要区分：原四个类别方向的响应协方差已经做过，不得再泛称“我们还没试过二阶统计”；真正不同的通道协方差最多作为备选，仍需证明超过已有投影统计与参数匹配对照。

## 2. 当前流程中哪个信息入口尚值得检查

`data/dataset.py`读取图像后调用aug_img；`data/augmentation.py:79–83`按size_w/size_h统一resize；`geometric_transformer.py:8–16`通过cv2.resize实现。权威输入核验回执记录两模态形状[8,1,3,448,448]。没有根据目录名称猜尺寸。

读取的是2026-10-25既有`candidate_image_manifest.json`，其每个文件的引用split均限定train/val；未读取任何新图像或重算图像哈希。这里的“原图”仅指**数据集所提供文件的尺寸**，不是已验证的原始扫描仪物理分辨率。

|文件类型|唯一图像文件数|已记录尺寸H×W×C与数量|
|---|---:|---|
|当前引用CFP|690|448×448×3：690|
|当前引用OCT|1086|496×768：347；496×512：457；496×1024：32；496×1536：61；496×384：13；650×512：146；885×512：29；650×1024：1；均3通道|

这些是文件数，不是患者数，也不是独立训练样本数。正式记录仍为610唯一训练记录和79开发记录；有一条训练记录包含两张CFP候选，因此文件数与记录数不必相等。没有从文件名推断患者/眼别/就诊关系。

当前MSRA在缩放后的Patch表征上增强；第二模块在不同OCT候选的既有读出之间进行稳健处理。二者都不能保证恢复预处理已经弱化或丢弃的细节。上一次“原始Patch分区”使用的是已经经过448输入编码的末层特征，并不是从原提供图像重新提取较细视图。

因此拟检验的问题是：**在全局448视图不变的条件下，原提供OCT的局部视图是否包含超过“448缩图再放大的局部视图”的增量判别信息？**

这比继续拟合相同四类分数的可靠性或叠加保护loss更直接，但尚未证明答案为是。

## 3. 可借鉴的真实方法：S²-Wrapper

论文：When Do We Not Need Larger Vision Models?，ECCV2024。作者代码commit：`9c008a37540e761f53574b488979db6e49a64312`。

原文3.1节：多个输入尺度，较大尺度拆成模型常规尺寸的子图，共享冻结编码器提取；将子图特征拼回空间图，再平均到相同空间尺寸，沿通道拼接。不是学习一个“更聪明的Softmax权重”。

一个重要限定：作者主实验为公平比较模型规模，故意从低分辨图像插值得到高分辨尺度，**不引入额外高分辨率输入信息**；作者另建议实际应用尽可能直接使用可用高分辨图。我们拟检验原提供OCT细节的方向属于这一应用适配，不应把作者“纯插值也可能有效”的结果写成“已证明MMC-AMD原始细节有效”。

原论文明确不声称多尺度特征提取本身是新创。直接搬用S²亦不能作为我们的原创贡献。若后续有研究价值，须来自EI双阶段INT上下文下的明确适配和有增量信息证据的受控设计，而非起新简称。

## 4. 作者代码审查，为什么不能直接一行接入EI

- `S2_s2wrapper_core.py:15–16`要求方形输入；此固定master不能直接接收多数非方形OCT。不能悄悄改变纵横比、补零或裁掉边缘再称无损适配；这些规则必须在后续明确。
- `:28–33`多尺度插值、split、模型前向；提取同一编码器时不自动保持EI的CFP/OCT配对与INT提示。
- `:34–38`prefix和空间token分开；必须据真实CLS/register/INT布局处理。不能把全部前缀误当Patch。代码按平方网格恢复，接口审查要用已核验真实网格。
- `:43–52`沿通道拼接。双尺度768维会成为1536维，不能直接塞入原Linear768→4或原1536→2路由；要保留现有基线路径，在独立诊断接口验证新增描述，不能替换原头后把退化归于输入信息。
- `S2_s2wrapper_utils.py:12–19`按(nh,nw,B)布局将视图放到批次维。INT提示和记录ID必须按相同顺序重复；本项目有过布局错误，不能忽略这一风险。
- 原实现为函数，不含新增可训练权重；依赖torch、einops。当前本机解释器没有einops，未安装；服务器环境本轮未查。没有测试运行作者模型代码。

所以接口状态是**静态机制可借鉴，但完整EI兼容性NOT_VERIFIED**。原代码不能原样包住EIFusion：EIFusion需要双模态字典、五维多图与跨模态上下文，而作者接口是四维图像到token/map的单编码器函数。

## 5. 与现有两个模块的分工

|部分|处理对象|当前/拟议作用|
|---|---|---|
|MSRA|448输入编码后的Patch|现有空间表征增强，保持|
|第二模块稳健读出|同记录多张OCT的输出|减少跨图异常读出的影响，保持|
|拟议第三方向|每一张OCT的全局与更细局部输入视图|检验当前448全局编码前是否弱化了可用细节；尚未实施|

它不依赖OCT切片顺序对应解剖位置，不假设相邻文件有扫描距离，不要求病灶框或医生额外标注，也不要求CFP/OCT像素配准。但并非没有代价：更多视图会增加冻结前向、缓存、推理延迟；局部图可能缺失全局结构或遭遇尺度偏移，可能增加误报。不能承诺只涨不降。

## 6. 最小可证伪验证草案：先验证信息，不直接造模块

以下全部NOT_RUN，未选择视图数量、分辨率网格、训练系数、阈值或预算。

1. 保留当前全局448基线、MSRA、INT、第二模块、原分类头和原路由，不触动历史模型。
2. B：从数据集原提供图像按预先固定、与标签无关的相同坐标规则生成局部视图。
3. C：先按当前流程缩成448，再映射回同一原图坐标系，以与B相同的坐标、数量、最终编码尺寸生成视图。C保留放大、视图数量与计算形式，但不恢复已被448下采样弱化的像素信息。
4. B/C用同一冻结编码路径和相同INT上下文；新读出若以后获准拟合，必须相同参数、初始化、划分、损失、预算。不用真实类别选区域，不能把每个crop当独立患者或当然包含疾病的实例。
5. 首先核验原448基线逐值复现和配对布局；只做这一步的冻结前向也需另行开始，本轮未执行。
6. B要超过C和只用全局的匹配读出，且有额外净纠错、无被忽略的dry/PCV损害，才支持原提供细节值得进一步研究。若B/C相同或C更好，只能说明放大视角或读出变化，不能证明高分辨细节是收益来源。
7. 若B只提升AP但类别不变，仍仅报告排序改善；若新增分支伤害原正确样本，不以平均分数上涨接受。

已有448末层Patch缓存**不能代替**B的原提供细节提取。未来需要冻结编码器前向，但不需要新骨干或下载新预训练权重。实际新增GPU时间、显存、整体推理FPS、融合接口参数量均UNKNOWN；S²函数本身0参数不等于整套适配0参数/0成本。不能直接用上一轮小头26秒估计新视图提取成本。

这不是独立泛化协议：79例已反复开发、122只对读出留出而上游见过610、dry训练记录仅19唯一、患者身份映射未知。即使信息筛查成功，也不能取代独立评价。

## 7. 备选与排除

**备选：未经原四分类投影的Patch通道二阶关系。** RiemGCP（ICLR2025）提供公开代码，但其主要贡献是矩阵归一化/黎曼分类器解释，不是2025首创协方差池化。若原投影矩阵为W，四类响应协方差只覆盖WᵀCov(H)W；原始通道协方差可以覆盖不同方向，因此与已有28值不严格等价。但数学不等价并不证明有新疾病信息。

作者代码`RiemGCP_src_representation_MPNCOV.py:32–80`接受BCHW，支持输入通道设置、可选1×1降维+BN+ReLU、协方差、矩阵平方根及上三角向量；直接照搬同时带入多个非线性/统计操作。协方差核心强制double并显式创建N×N中心化矩阵；平方根通过trace归一化，零/近零谱需要另审。高维统计、小样本拟合及已有协方差负结果使它暂列第二，不与S²同时推进。本轮不运行它，不拟合降维。

Halley-SVD（NeurIPS2025）主要解决已有GCP训练的谱归一化数值/优化问题；本项目还未发现这种故障，且其补充源码本轮未核实，排除为优先模块。多层特征融合虽可能不同，但本轮没有合格病例证据和匹配缓存，不额外推荐成第三候选。

## 最终回答

当前有一处更具体、可区分的信息来源：**在原提供OCT统一缩成448之前，是否存在值得保留的局部细节。** 我们有尺寸与预处理源码证据，却没有“这种细节解决分类错误”的证据；因此只推荐下一步审查原提供视图与448退化视图的冻结接口，不启动训练。

若原图细节不比同位置退化视图提供额外纠错，则停止这一方向，不通过换网格、挑区域、改尺度追逐79例。保留前两模块，不复活max/PCT/LDI补救路线。

公开来源：
- S²论文（ECCV2024）：https://arxiv.org/html/2403.13043v2 ，尤其3.1节。
- S²作者代码：https://github.com/bfshi/scaling_on_scales ，固定commit见author_sources.json。
- RiemGCP论文（ICLR2025）：https://arxiv.org/abs/2407.10484
- RiemGCP代码：https://github.com/GitZH-Chen/RiemGCP
- Halley-SVD（NeurIPS2025）：https://proceedings.neurips.cc/paper_files/paper/2025/hash/1292cf2ff215e3c857c34c32336413a5-Abstract-Conference.html
'''
text('新增判别信息方向筛查报告.md',report)
text('下一步与停止条件_未执行.md',r'''# 唯一优先方向与未执行边界

优先：参考S²-Wrapper，审查原提供OCT局部视图与448缩放后同位置退化视图的成对接口。

本轮已做：源码、历史反例、train/val已有尺寸清单、公开论文和固定作者代码审查。
本轮未做：原图读取、GPU/模型前向、特征提取、训练、反向、参数/网格/阈值拟合、Test。

后续若获准：先确认原448基线逐值复现、INT上下文重复顺序、prefix布局、视图坐标一致、非方形处理规则、原头维度不变。任一不清楚即停，不以任意插值/拼接掩盖接口问题。

信息价值须由原提供视图胜过同位置448退化视图和只看全局的匹配读出来支持，同时完整披露新增错误。没有专属纠错即不把局部细节包装成创新收益。不并行推进通道协方差或其他模块，不自动训练。
''')
for p,sha in READ.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha,p
csvsave('实际读取来源SHA256.csv',[dict(path=p,sha256=s) for p,s in READ.items()])
now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
save('review_1_sources.json',dict(state='PASS',basis='Source bytes and author git blobs pinned; existing image metadata only train/val; no new raw image reads',time=now))
save('review_2_logic.json',dict(state='PASS',basis='Metadata compression opportunity distinct from disease-information evidence; S2 original interpolation study distinct from proposed source-file-detail adaptation; old covariance failure disclosed',time=now))
save('review_3_unverified.json',dict(state='PASS_WITH_LIMITS',unverified=['Useful pathology details lost by448','Current errors caused by resize','EI S2 runtime compatibility','GPU cost','Classification benefit','Original contribution','Patient-independent generalization'],time=now))
save('execution_log.json',dict(completed=now,scope='local static source + prior metadata + targeted public literature',
 actual_inputs=list(READ),new_raw_image_reads=0,image_directory_scans=0,new_image_hashes=0,
 server_operations=False,model_forwards=0,training_updates=0,backward=False,Test=False,
 candidate_config_selected=False,dependencies_installed=False,
 sources_fetched=len(sources),author_git_blobs_verified=True,
 access_limits=['ECCV PDF web extraction rejected14.3MB; arXiv v2 full HTML section3.1 accessed instead','OpenReview TMLR candidate browser challenge; not admitted as verified candidate','Halley supplemental code not verified'],
 audit_script_corrections=['First URL path splitter dropped subdirectories during blob check; fixed URL parsing and all7 blobs verified; source files unchanged'],
 missing_lookups=['DSMIL export_protocol.json absent; actual protocol.json/input_manifest.json read instead','Guessed old full-stream completion path absent; no claim derived from it'],
 next='STOP; source-and-interface review only if next task begins'))
save('completion_status.json',dict(state='COMPLETED_SEARCH_ONLY',time=now,
 primary='OCT source-file detail views inspired by S2',bottleneck='HYPOTHESIS_NOT_CONFIRMED',
 interface='NOT_RUNTIME_VERIFIED',decision='GO_TO_INTERFACE_REVIEW_ONLY',
 automatic_training=False,automatic_next=False,server_keep_on=True))
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
 for p in sorted(H.iterdir()):
  if p.is_file() and p.name!='SHA256SUMS.txt':f.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n')
print(json.dumps(dict(state='SEARCH_SAVED',report=str(H/'新增判别信息方向筛查报告.md'),primary='S2-inspired source-OCT detail views',train=False),ensure_ascii=True))
