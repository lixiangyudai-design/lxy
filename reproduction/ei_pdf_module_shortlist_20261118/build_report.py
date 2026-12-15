"""Catalogue screening plus one author-code-backed candidate; no EI training."""
from pathlib import Path
import json,csv,hashlib
H=Path(__file__).resolve().parent;R=H.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,s):
    with (H/n).open('x',encoding='utf-8') as f:f.write(s)
def save(n,v):write(n,json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False))
def table(n,rows):
    with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

names45=['SENet','CBAM','ECA','CoordAttention','SimAM','ACmix','Axial_attention','CoTAttention','TripletAttention','S2Attention','DilateFormer','DANet','EMA','SeaFormer','CoTAttention','EMSA','ExternalAttention','PAM/Pyraformer','SAFM','EfficientAdditiveAttention/SwiftFormer','GAM','PSA/EPSANet','HaloAttention','ViP','SKAttention','UFO','ASPP','ShuffleAttention','ResNeSt','Partnet/ParNet','CloAttention','BiFormer','STViT','EMO','AFT','CrissCrossAttention','A2Attention','FcaNet','Temporal_conv','ScConv','PartialConv','DilatedConv','DeformableConv','SnakeConv','DepthwiseSeparableConv']
pages45=[1,4,8,11,16,18,25,43,47,52,57,63,73,77,84,88,94,97,106,110,114,118,122,131,136,140,145,149,154,159,162,169,196,204,216,219,223,227,234,238,245,248,253,263,281]
names20=['SENet','ECA','SQR','HAT','ASFF','CoordAttention','FAN','SimAM','FocusedLinearAttention','TripletAttention','SAN-SAW','EMA','GAM','BAM','CoTAttention','MobileViT','ShuffleAttention','S2Attention','ParNet','CoordAttention']
pages20=[2,3,4,5,6,7,8,9,10,12,13,14,15,16,17,18,19,20,21,22]
notes={
'FcaNet':('优先1：进入最小适配评审','固定DCT非DC摘要再生成通道门控；可与DC-only同参数对照，问题可证伪。','AUTHOR_CODE_AND_SYNTHETIC_768_PASS'),
'ECA':('备用：低容量通道参照','作者版本GAP加无bias一维卷积；参数很少，但不引入显式非DC空间摘要。','AUTHOR_CODE_STATIC_VERIFIED'),
'SAN-SAW':('保留研究思路，非首轮','类别语义对齐与白化贴近泛化问题，但原任务为像素级分割，需要重设计图像分类监督。','AUTHOR_PAPER_AND_REPO_VERIFIED_NOT_ADAPTED'),
'ASFF':('保留融合思路，非首轮','原方法融合检测金字塔，不是CFP/OCT正确性；需要解决跨模态语义和空间对应，不直接移植。','AUTHOR_PAPER_AND_REPO_VERIFIED_NOT_ADAPTED'),
'SENet':('作为匹配对照','DC/GAP通道摘要；不是单独创新；优先用DC-only Fca实现以匹配尺度和容量。','CATALOGUE_SCREEN'),
'CoordAttention':('非优先：历史功能重叠','方向空间编码与旧MSRA轴向注意力有功能重叠，当前不同时推进。','CATALOGUE_SCREEN'),
'SimAM':('参数免费参考','可作简单注意力参照，已有方法；当前不与主候选同时展开。','CATALOGUE_SCREEN'),
'ExternalAttention':('非优先：额外共享记忆','需要验证记忆是否带来新判别能力，不能将共享参数直接当可靠性或疾病原型。','CATALOGUE_SCREEN'),
'SQR':('非优先：任务链路不同','原为查询检测器的级联训练，不是当前EI的轻量附加层。','CATALOGUE_SCREEN'),
'HAT':('非优先：改造较大','原为超分辨率网络，不能把完整架构视作分类即插即用层。','CATALOGUE_SCREEN'),
'PAM/Pyraformer':('非优先：任务不同','时序预测金字塔注意力，没有可靠OCT检查顺序/时间映射，不把文件排序当时间。','CATALOGUE_SCREEN'),
'Temporal_conv':('非优先：缺乏时间语义','记录的候选OCT不具已核实时间序列语义。','CATALOGUE_SCREEN'),
'SnakeConv':('非优先：几何先验不同','针对管状结构分割；本轮主要是PCV/wet类别混淆，不能默认等同血管拓扑缺失。','CATALOGUE_SCREEN'),
'BiFormer':('非优先：稀疏路由改造较大','区域/令牌计算路由不等于模态可靠性，先不改变预训练骨干注意力。','CATALOGUE_SCREEN'),
'STViT':('非优先：重排特征结构','超令牌聚合需要空间接口和额外验证，优先级低于单一明确频率摘要对照。','CATALOGUE_SCREEN'),
'CrissCrossAttention':('需纠正文献对应','材料条目标题为CrissCross却列CrossFormer论文，不能直接相信其来源对应。','CATALOGUE_INCONSISTENCY'),
'S2Attention':('非优先且说明需纠正','20条目材料将视觉空间位移MLP误写成LLM上下文方法；45条目另给视觉解释。','CATALOGUE_INCONSISTENCY'),
'ScConv':('非优先：不要由冗余名称推断病因','空间/通道重构思路不证明当前共同错误由冗余造成，代码仍需独立梯度审查。','CATALOGUE_SCREEN'),
'PartialConv':('效率组件备用','部分通道卷积主要是效率取舍，不是已证实的额外疾病判别信息。','CATALOGUE_SCREEN'),
'DepthwiseSeparableConv':('工程组件','可降低卷积成本；不能单独把普通算子当病例可靠性模块。','CATALOGUE_SCREEN')}
rows=[]
for doc,names,pages in [('20个无痛涨点模块.pdf',names20,pages20),('45个通用注意力模块.pdf',names45,pages45)]:
    for idx,(name,page) in enumerate(zip(names,pages),1):
        status,why,verified=notes.get(name,('暂不并行推进','属于空间/上下文/尺度特征增强或骨干注意力变体；可适配不等于必须试跑，本轮优先一个可清楚做机制对照的候选。','CATALOGUE_SCREEN_ONLY'))
        rows.append(dict(document=doc,item=idx,PDF_page=page,module=name,decision=status,reason=why,verification=verified,EI_training='NOT_RUN'))
assert len(rows)==65
table('65条目初筛.csv',rows)
probe=read(H/'fcanet_cpu_probe.json');author=read(H/'author_code_manifest.json');sources=read(H/'source_manifest.json')
assert probe['trainable_parameters_top1']==probe['trainable_parameters_top16']==73728
assert probe['proposed_identity_initialization']['top1_bitwise_identity'] and probe['proposed_identity_initialization']['top16_bitwise_identity']
save('候选决策.json',dict(status='GO_TO_ONE_MINIMAL_INTEGRATION_REVIEW_NOT_TRAINING',priority='FcaNet-derived multispectral channel gating',
    scientific_status='testable hypothesis, not proven EI bottleneck or independent innovation',
    original_author_module_verified=True,synthetic_CPU_768_pass=True,EI_integration='NOT_RUN',BF16='NOT_RUN',gradients='NOT_RUN',
    main_control='DC-only top1 vs author default top16, same MLP, initialization, data and fixed budget',
    original_backbone_updates=False,keep_original_INT=True,keep_original_heads=True,keep_native_router_recomputation=True,keep_OCT_instance_mean=True,
    current_baseline='new390 original EI plus all-OCT mean, no MSRA',train_authorized_in_this_task=False))
report=f'''# 两份PDF模块筛选与FcaNet最小适配建议

## Material Passport

2026-11-18。状态：完成筛选并提出一个可试候选；没有启动EI训练。范围：20条目材料22页、45条目材料283页，共65个条目（不是65个独立原创方法，包含重复）。全文文本提取并按条目说明初筛；优先候选另核对作者论文和源码，未声称65个方法都完成源码运行复现。用PDF技能渲染并查看FcaNet与ASFF相关页面。

## 1. 本轮决策：选FcaNet，不把尚未证明有效当作不值得验证

**推荐唯一优先候选：借鉴FcaNet的固定多频率摘要，生成OCT Patch通道权重，进入最小EI接入评审。** 它是2021年已有方法的适配起点，不是新发表模块，也不是已经成立的第三创新点。

候选筛选需要可检验的理由，不必预先证明一定提升；已有错误只能提供问题线索。本次不将“没有临床病灶标注/尚未证明频率不足”直接当作禁止实验的理由，而是将它作为必须由匹配对照回答的假设。

待检验问题是：**在保留当前INT、原头、原路由与多OCT均值的条件下，显式加入非DC空间频率摘要驱动的通道调制，能否带来DC摘要做不到的分类增量，并减少PCV/wet混淆？** 没有预设高频就是病灶或低频就是背景，也不宣称EI目前完全没有利用频率信息。

与继续扩大CLS读出不同，这次在最终CLS产生之前改变信息进入CLS的方式；与只做多OCT权重不同，它能作用于单张OCT，因此也有机会影响当前那10条单OCT错误，而非受K=1聚合恒等限制。这是适用范围上的区别，不是纠错保证。

## 2. 为什么优先它

|候选|优先程度|理由|
|---|---|---|
|FcaNet|第一，进入一项最小接入评审|新增显式非DC空间摘要；作者实现很小；可构造同容量DC对照，收益来源容易区分|
|ECA|低容量备用，不同时推进|作者版本核大小3只有3个卷积参数，但仍从GAP生成摘要，研究信息增量不如多频对照清楚|
|SAN/SAW|保留思路，非首项|贴近类别分离与泛化问题，原任务是语义分割，图像级适配需要重设计监督和统计|
|ASFF|保留融合思想，非首项|原任务是多尺度检测金字塔；CFP/OCT空间位置不天然对应，且不直接处理病例正确性|
|BiFormer、STViT、CoT等|暂不并行推进|可能有用，但骨干交互改造较大，当前先选择变量更清楚的一项|

这不是因为通用注意力都无效，而是一次只验证一个新信息来源，避免同时换骨干、池化、损失和路由。

## 3. 原论文和源码真实做了什么

[FcaNet原论文，ICCV2021](https://openaccess.thecvf.com/content/ICCV2021/html/Qin_FcaNet_Frequency_Channel_Attention_Networks_ICCV_2021_paper.html)从通道描述压缩角度提出多频通道注意力，说明GAP与DC频率成分的关系。这里借鉴的是该信息摘要机制，不借用其ImageNet提升数字预测MMC-AMD收益。

[作者源码](https://github.com/cfzd/FcaNet/blob/{author['commit']}/model/layer.py)已固定commit `{author['commit']}`、SHA256 `{author['SHA256']}`；只下载4778字节模块和许可证，无模型权重。核心输入为[B,C,H,W]，通道分组各取一个固定DCT系数，再由两层MLP产生每通道权重。top16表示通道被分成16组、每组对应一个频率，**不是每个通道都提取16个频率**。

资料45条目第228页将它写成FFT→IFFT重建，和作者实现不符；真正使用的是固定DCT摘要，输出仍是被通道权重调制的空间图，没有逆变换流程。资料第232页将DCT weight作为普通Tensor，而作者使用register_buffer；实际实现以作者版为准，防止设备/状态管理错误。

材料20条目第20页还将S2-MLPv2视觉方法与LLM方法混写，45条目36号的CrissCross标题与CrossFormer论文也不对应。因此资料用于发现候选，技术结论以原论文/源码为准。

ECA的[作者代码](https://github.com/BangguWu/ECANet/blob/master/models/eca_module.py)保留GAP，之后使用无bias的一维卷积；不是绕过GAP。SAN/SAW的[CVPR2022论文](https://openaccess.thecvf.com/content/CVPR2022/html/Peng_Semantic-Aware_Domain_Generalized_Segmentation_CVPR_2022_paper.html)和[作者仓库](https://github.com/leolyj/SAN-SAW)已确认其像素级语义分割任务；本轮未运行其代码。ASFF的[作者论文](https://arxiv.org/abs/1911.09516)与[仓库](https://github.com/GOATmessi8/ASFF)确认其金字塔融合任务，未把它等同于EI输出层可靠性。

## 4. 已实际完成的CPU小核验

仅使用确定性合成张量，没载入任何真实病例、原EI、分类头或标签；没有反向或优化器。

|检查|实际结果|
|---|---|
|作者模块输入/输出|{probe['input_shape']}→{probe['output_shape']}，有限，CPU FP32|
|top1与top16可训练参数|均为73728，已实例化计数|
|固定DCT buffer|786432个FP32元素，3145728字节；不是可训练参数|
|DC摘要与32×GAP关系|本组合成输入最大差{probe['DC_sqrt_HW_times_GAP_max_error']}|
|相同GAP、不同非DC成分的合成输入|GAP/DC描述变化0，top16描述变化{probe['synthetic_same_GAP_test']['top16_descriptor_max_change']:.6f}|
|拟议恒等初始化|末层Linear置0，gate改为2×sigmoid，top1/top16均逐值输出原合成输入|
|额外依赖/预训练|仅已有torch及math；模块不需要额外预训练权重|

合成例只证明这两种描述在数学上不同，不能证明差异对应疾病或会提升指标。原作者模块本来不是恒等初始化；2×sigmoid加零末层是本次拟议的隔离适配，未更改作者源码、EI或历史模型。实际EI全链路逐值等价、CUDA BF16和梯度仍为NOT_RUN。

## 5. 与EI的具体接入方式：保留多OCT均值

当前基线是新390上游的原EI加多OCT均值，不自动重新挂回MSRA。拟议仅在第二阶段OCT分支最后一个Transformer block之前，对1024个真实Patch执行：

`[B*K,1024,768] → [B*K,768,32,32] → DCT摘要+通道门控 → 原Patch排列`

原CLS、register与INT token保留；再让原最后Transformer block和norm自然更新CLS。之后沿用每张OCT的CLS、全部OCT的原均值、原OCT分类头及原路由，重新计算路由输入与输出。CFP和第一阶段INT逻辑保持不变。

**两种均值不能混淆：**这里DCT/DC对比的是一张OCT内部H×W的空间摘要；原多OCT均值是在K张图像之间求均值，仍然保留。这个候选不是替换第二模块的bag聚合，也不假设OCT文件顺序代表解剖位置。

当前[B,768] CLS缓存不能变回真实Patch图；若后续执行，需要当前检查点对应的末块前令牌。旧610模型的完整Patch缓存不能拿来替代。可以冻结并缓存前段，再训练门控并保留末块的输入梯度，骨干权重仍冻结；不必从头重训EI。

训练损失先沿用原第二阶段OCT辅助分类监督。原ei_fusion.py的out_scores.detach使融合CE无法沿原路径回传到该模块，不能宣称已经通过融合目标训练，也不为接入而删除detach。前段冻结缓存可以无梯度，新增门控至末块/分类头的路径必须在训练时保留自动微分；只冻结参数不能把这段整个放入inference_mode。零末层时首层初始梯度为0是正常链式结果，不能重复把它误判为梯度断路。

## 6. 最小且能解释机制的下一项

建议只做一对固定对照，不同时加其他模块：

- **DC-only**：所有通道都使用作者top1对应的DC摘要，等价于带已知比例的GAP；
- **Multi-frequency**：采用作者默认top16，保持相同两层MLP、73728参数、初始权重、归一化规则、训练成员、样本顺序、损失和短程预算。

二者都采用上面已在合成张量验证的恒等初始化。直接使用DCT top1比随意换成原始GAP更清楚，因为可以避免额外的DC/GAP数值尺度差异混入实验。不要搜索top2/top4/top8等多个频率集合。

先完成两项必要EI门槛：初始化复现原基线；原辅助损失对门控末层有有限非零梯度且原参数/缓冲区不变。通过后才正式固定一次短程训练；具体优化器、步数、显存和GPU时间尚未在本轮启动或测量，不能用本次CPU {probe['seconds']:.3f}秒推算真实训练成本。

评价必须同时比较原基线、DC-only和多频版，完整披露Macro-F1、mAP、准确数、逐类召回和纠错/新增错误。若多频不能超过同容量DC对照，就不能将收益归因非DC摘要；若PCV改善却损害dry/wet，不能只报告总数；若只提升排序，限定为排序改善。

训练只使用新390训练成员。97只作预先固定终点的开发评价，不用于选频率或追加训练；122和Test继续不访问。390原本全对、dry仅12条，以及97已多次开发且dry仅3条，都是实际限制，不能把一次通过描述为独立泛化或临床有效。

## 7. 与旧方案及原创性的关系

旧MSRA主要生成位置相关的两轴空间权重；本候选用DCT摘要生成全空间共享的通道权重。普通SE/DC门控已有，新增价值必须由“同样门控头，仅摘要不同”的实验支持；不能将73728个参数本身当创新。

FcaNet是成熟已有方法。是否形成论文中的独立贡献，还取决于针对EI问题的适配差异、匹配消融及训练外结果。当前明确推进的是**一个值得验证的技术假设**，不是先给它起新名字，也不是承诺涨点。这次筛选不再以尚未证明有效为由把全部候选排除，但仍保留可证伪对照。

本轮结论：**GO_TO_MINIMAL_INTEGRATION_REVIEW**。作者模块768接口及隔离恒等初始化通过；真实EI接入/梯度/BF16未执行；未训练任何模型。完成后停止，没有自动启动下一项。
'''
write('两份PDF候选筛选与FcaNet适配建议.md',report)
save('execution_log.json',dict(status='COMPLETE_ONE_CANDIDATE_SELECTED_NO_EI_TRAINING',PDF_pages=[22,283],catalogue_entries=65,
    all_entries_scope='catalogue and description screening; author-code deep check concentrated on priority candidate',
    rendered_pages={'45个通用注意力模块.pdf':[8,227,228,231],'20个无痛涨点模块.pdf':[6,13]},
    author_code_commit=author['commit'],author_code_SHA256=author['SHA256'],author_CPU_module_instantiated=True,
    synthetic_CPU_test=True,original_EI_loaded=False,real_images_or_features_read=False,backward=False,optimizer=False,
    training=False,GPU=False,server_access=False,Test=False,large_download=False,new_dependency_installed=False,
    limits=['BF16 not run','EI initialization equivalence not run','gradients not run','no performance claim']))
for s in sources:assert sha(Path(s['path']))==s['SHA256']
assert sha(Path(author['local_path']))==author['SHA256']
manifest=[]
for q in sorted(H.rglob('*')):
    if q.is_file() and q.name!='SHA256SUMS.txt':manifest.append(f'{sha(q)}  {q.relative_to(H)}')
for q in sources:manifest.append(f"{q['SHA256']}  {q['path']}")
write('SHA256SUMS.txt','\n'.join(manifest)+'\n')
print(json.dumps(dict(status='COMPLETE_ONE_PRIORITY_CANDIDATE',candidate='FcaNet',report=str(H/'两份PDF候选筛选与FcaNet适配建议.md')),ensure_ascii=True))
