"""Assemble evidence and independently check the saved diagnostic tables."""
from pathlib import Path
import csv,json,hashlib
H=Path(__file__).resolve().parent;R=H.parent;READ={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csvrows(p):
    READ[str(p)]=sha(p)
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def getj(p):READ[str(p)]=sha(p);return json.loads(p.read_text(encoding='utf-8-sig'))
def savej(p,d):
    with p.open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
stage=csvrows(H/'stage_metrics.csv');classes=csvrows(H/'stage_class_metrics.csv');effects=csvrows(H/'stage_corrections_and_harms.csv')
selection=csvrows(H/'M3_fixed_endpoint_selection_diagnostics.csv');weights=csvrows(H/'R2_actual_supervision_class_weights.csv')
composition=csvrows(H/'accuracy_gap_algebraic_decomposition.csv');coverage=csvrows(H/'route_feasibility_upper_bound_only.csv')
formal=csvrows(R/'ei_formal_Test_fixed8_20261116/results/complete_metrics.csv');maxdiff=0.
for name,arm in [('EI_single','M000'),('MSRA_single','M100'),('M2_median','M110'),('M3_final','M111')]:
    x=next(t for t in stage if t['subset']=='Test79' and t['stage']==name);y=next(t for t in formal if t['arm']==arm)
    for a,b in [('correct','correct'),('accuracy','accuracy'),('mAP','mAP'),('mAUC','mAUC'),('Macro_F1','F1'),('mS2','mS2')]:
        diff=abs(float(x[a])-float(y[b]));maxdiff=max(maxdiff,diff);assert diff<1e-14,(name,a,diff)
sel={x['subset']:x for x in selection};assert sel['Test79']['final_changed_labels_vs_anchor']=='0'
assert sel['internal122']['RAW_helpful']=='6' and sel['Test79']['RAW_helpful']=='1'
assert next(t for t in weights if t['class_name']=='dry_amd')['preference_rows']=='0'
mi=next(t for t in stage if t['subset']=='Test79' and t['stage']=='MSRA_mean');assert mi['correct']=='67'
mat=[
 ('工程/指标错配','当前核验不支持','冻结8组已逐值重放、源码和权重锁定、正式Test独立复算一致','不能据此排除所有未知数据标注或临床配对问题'),
 ('仅因类别数量比例不同','不能单独解释','固定内部逐类召回后，改用Test比例会使完整方案Accuracy增加0.5531个百分点','代数分解不是因果贡献；内部dry仅4例估计不稳定'),
 ('上游训练内暴露与反复开发','已证实风险来源','内部122已被EI/MSRA训练；该内部集和dev79多轮用于开发','无法从两个终点快照量化参数过拟合和选模偏差各占多少'),
 ('MSRA在不同病例的收益不稳定','当前样本支持','内部wet正确36到50；Test wet13到14，同时PCV20到19','不等于证明空间注意力无用，不能断言病灶或设备根因'),
 ('均值池化完全失效','与当前Test诊断不符','MSRA单图66到均值67，纠正1例无新增错误','这是阶段事后分解，不能按Test重新选主方案'),
 ('中位数可能削弱稀疏强响应','当前个案有精确分数证据','一例wet的OCT均值wet-PCV间隔0.53125，被修正为负值；整体67到66','不能证明强响应就是病灶，也不能判定所有中位数修正有害'),
 ('模块三选择监督没有dry覆盖','已证实','109条偏好中wet90、PCV19、dry0；实际权重wet81.51%、PCV18.49%、dry0','与Test dry失误对应，但未做受控训练反事实来证明唯一因果'),
 ('候选修正缺少覆盖能力','当前固定端点支持','内部锚点错误11例中候选可纠正6例；Test错误13例中只能纠正1例','仅限当前冻结锚点/候选，不能推出原特征没有信息'),
 ('全局模态权重表达上限','精确实数线性融合检查支持','内部基线错误12例中10例存在可行权重，Test13例中仅3例存在','仅检查可行性，不选择/保存最优权重；上界不可部署'),
 ('末端选择器导致全部新增分类错误','当前Test反证','末端最终预测逐例等于锚点，dry新增错误发生在锚点阶段','选择器仍漏掉一个候选纠错，并改变排序'),
 ('分类正确性监督与排序目标不一致','源码及当前输出支持','仅对非零正确性gain监督；Test切换10例均不改变类别，但锚点到最终mAP下降0.3133个百分点','不能保证加入某新损失就能改善，不能用Test调阈值'),
 ('硬件/临床/患者因素','尚不能判断','缺少可靠患者映射、设备/来源分层和病灶标注','不从文件名或CLS相似度推断患者或病灶'),
]
with (H/'原因证据矩阵.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['假设','当前判断','证据','边界']);w.writerows(mat)
fallacies=[
 ('Simpson/composition','CHECKED','已做类别比例与类内召回代数分解；不能仅以总体Accuracy解释所有类别'),
 ('Ecological inference','CHECKED','以记录为单位，不把OCT图像数、偏好条目数视为患者数'),
 ('Selection bias','FLAGGED','109监督仅来源于特定一对一胜负记录，非训练池全体代表样本'),
 ('Collider conditioning','CAUTION','训练条件为两端恰有一个正确，可能产生选择性样本；不作因果推断'),
 ('Base rates','CHECKED','报告4/19 dry、58/20 wet等实际支持，AP随样本组成可变'),
 ('Regression to mean','CAUTION','历史高开发分反复筛选；未用此后验诊断估计独立显著性'),
 ('Survivorship','CHECKED','全部610、dev79、Test79按可用阶段保留；缺失阶段标NOT_AVAILABLE'),
 ('Multiple comparisons','CHECKED','完整分解所有阶段、收益及损害；没有新增p值或显著性筛选'),
 ('Forking paths','FLAGGED','分析为看到Test后的事后诊断，不是预注册确认性新实验'),
 ('Correlation vs causation','CHECKED','分数变更可精确归属函数阶段；历史训练因果尚未分离'),
 ('Reverse causality','CHECKED','Test错误不能解释为造成先前训练，亦不用于构造后续规则'),
]
savej(H/'统计解释自审.json',dict(coverage='11/11 checked',items=[dict(item=a,status=b,note=c) for a,b,c in fallacies],new_significance_tests=0,new_confidence_intervals=0,clinical_or_patient_independence_claim=False))
def count(sub,s):return next(x for x in stage if x['subset']==sub and x['stage']==s)['correct']
table=['|阶段|拟合488|内部122|开发验证79|正式Test79|','|---|---:|---:|---:|---:|']
names={'EI_single':'原EI单图','MSRA_single':'EI加MSRA单图','MSRA_mean':'再做多OCT均值','M2_median':'再做中位数修正','M3_anchor':'第三模块锚点','M3_RAW':'第三模块RAW候选','M3_final':'最终动作选择'}
for s,n in names.items():
    vals=[]
    for sub in ['fit488','internal122','dev79','Test79']:
        rr=[x for x in stage if x['subset']==sub and x['stage']==s];vals.append(rr[0]['correct'] if rr else 'NOT_AVAILABLE')
    table.append('|'+n+'|'+'|'.join(vals)+'|')
report='''# EI开发与Test差距：只读原因定位报告

## Material Passport

Verification Status: ANALYZED。复用已保存的同版本权威缓存、固定模型输出及实际训练偏好，不加载或执行神经网络，不反向、不拟合、不搜索参数、不重新运行Test。报告是Test后的事后诊断，不能冒充新独立确认实验。所有记录保留正式完整路径组；不由文件名推断患者、眼别或病灶。

## 核心结论

当前差距不能只归结为“过拟合”。已定位到四个可复核环节：内部评价对dry和wet的表现较乐观；中位数修正抹掉本次均值收益；第三模块的有效训练偏好没有dry覆盖且可纠错候选覆盖显著减少；末端选择没有新增Test分类纠错，却改变了概率排序并降低mAP。训练参数过拟合和反复开发偏差仍是合理解释，但尚未量化其历史因果贡献。

需要修正之前笼统表述：**均值池化本次Test并非完全没收益，单图66到均值67；完整第二模块66是后续中位数修正又损失1例。** 69/79对应开发集均值，完整第二模块开发集为70/79。

## 1. 完整逐阶段正确数

%s

这四列不是同一批样本。内部122出自正式训练池，上游EI和MSRA已见过它；开发79不进行参数梯度更新，但多轮参与方案开发；Test79是另一批记录，早期原EI已评价过该集合。当前M3在开发79的固定版本输出没有出现在本次可信来源中，标NOT_AVAILABLE，没有重新生成。

## 2. 类别比例不足以解释主要差距

内部类别支持31/4/29/58，Test为20/19/20/20。若仅把内部完整方案的逐类召回保持不变，换成Test类别比例，预计Accuracy是95.6351%%，比内部95.0820%%还略高。实际Test83.5443%%。

采用内部召回作为基准的恒等式分解为：类别比例项+0.5531个百分点，类内召回变化项−12.0908个百分点，合计−11.5377个百分点。这是数学标准化，不是新的模型权重或因果贡献。它表明不能把退化主要解释成“dry在Test更多”。真正变化还包括同一类别病例上的分类能力；PCV在Test反而更好，不能笼统说整个Test都更难。

完整方案内部到Test的Macro-F1下降约13.0611个百分点，其中dry贡献−6.25个百分点，wet贡献约−6.2288个百分点，PCV约−0.5823个百分点，no_amd为0。

内部第三模块的Macro-F1提升约7.8955个百分点，其中5个百分点来自dry的F1从80%%升到100%%；这不是新增dry纠错，而是纠正两例误报dry的wet后，4例真实dry对应的Precision由66.67%%升到100%%。少量假阳性变化对这个小类别的指标影响很大。该内部4例不能充分验证新病例上的dry保护能力。

## 3. MSRA的收益并未按同样幅度迁移

内部原EI到MSRA：wet正确36/58到50/58，PCV27/29到25/29，净增加12例。Test同样比较：wet13/20到14/20，PCV20/20到19/20，净增加0例。它呈现相似的类别取舍，但收益幅度不同，不能认为所有疾病都获得增强。

在第二模块输入的经过INT交互的分支分数中，内部dry的CFP、OCT均4/4正确；Test分别9/19、13/19。内部wet的CFP为43/58，Test为9/20。两分支原始正确性及互补结构已不同。它们是跨模态交互后的分支，不能称相互独立的单模态证据。这些事实支持表征/读出在新记录上的可靠性变化，但不能从缓存确定是设备、病灶尺度、标签质量还是训练过拟合所致。

## 4. 第二模块：中位数压低了一条有效分类响应

Test均值相对MSRA单图纠正1例、无新增错误，66到67；中位数相对均值纠正0例、新增1例错误，67到66。

唯一变化记录为完整路径组`cfp-448x448/f-w-28254-r.jpg,oct/o-w-28254-r_000.jpg oct/o-w-28254-r_002.jpg oct/o-w-28254-r_001.jpg`，真实wet。排序后的3张OCT在原头中的wet−PCV分数差依次为+2.59375、−1.015625、−0.03125。它们并非一致支持同一类别。

原生OCT均值读出wet−PCV为+0.53125，中位数修正后约−0.015625；原路由的OCT权重为0.9959299，最终融合间隔从+0.537355变为−0.007294，因而wet被判为PCV。

这是分数层面可精确复算的失效：等权均值保留的一条强wet响应被稳健修正压低。它不证明该图像包含真实病灶，也不证明强响应总是可靠，更不能据这一例创建删图或加权规则。当前无参数中位数不是通过梯度训练过拟合，但其选择来自反复开发的小样本，仍有方法选择偏差风险。

## 5. 第三模块：须分开锚点、候选和末端选择

### 5.1 锚点已经带来收益和损害

Test第二模块66到锚点66，纠正上述wet病例，同时把`cfp-448x448/f-d-16662366.jpg,oct/o-d-16662366.jpg`从dry推为wet。后者原真类边际仅+0.001242，锚点后为−0.007722。另有一例dry从误判PCV变为误判wet，仍然错误。

所以本次新增dry错误发生在锚点修正层，不应全部归责末端选择头。安全缩放只使用拟合集原正确样本约束，训练内安全不是新病例安全保证。

### 5.2 原有监督缺少真正需要保护/纠错的dry记录

实际109条R2偏好中：wet90条、PCV19条、dry0、no_amd0。按真实保存的权重求和，wet占81.5089%%、PCV18.4911%%，dry为0。这不是根据条目数量猜损失权重。

偏好目标只取锚点和候选恰有一个正确的记录；拟合来源的15例dry在两端都正确，所以被排除，纯CFP/OCT补充动作也没有产生dry偏好。主任务曾使用平衡采样，不代表第三模块派生监督也覆盖四类。

Test上恰好有胜负差异的两个端点案例都是dry：27662-r可由候选纠正，5508-l采用候选则会变错。两者选择分数均小于固定0边界（−0.175103与−0.200890），最终都保留锚点。这种支持覆盖缺口与失败对应，但尚无受控训练对照证明它是唯一根因；不得伪造dry偏好或在Test上调边界。

### 5.3 主要问题还包括候选根本没有提供额外正确输出

内部锚点111/122，候选相对它有6例帮助、6例损害；选择器采纳5例帮助、0例损害，达到116。

Test锚点66/79，候选相对它只有1例帮助、1例损害；选择器都未采纳，最终仍66。其余12例是当前锚点和候选均错误。即使知道真实标签、每例都从这两个端点选对，理想上界也只有67/79；这只是不可部署的上界，不能当新方法成绩。内部同一上界为117/122。

进一步用已有两路分数做精确实数线性不等式检查：内部第二模块12例错误中，10例存在某个逐例模态权重可使真类获胜；Test13例错误中只有3例存在，10例在当前全局两模态线性融合形式下不可达。该检查没有选择或保存最优权重，也没有生成新预测。它说明固定路由修正面对的错误类型已改变，不能靠更好的选择器保证补救全部错误；也不能推出CLS/Patch没有其他判别信息。

### 5.4 末端选择只改变概率，没有分类纠错，还降低排序

Test最终逐条预测类别与锚点完全相同。末端虽然在10例采用候选，但这10例锚点与候选预测类别都一致（8例都正确、2例都错误）。因此末端本次没有新增分类纠错。

锚点mAP为93.8300%%，最终93.5168%%，下降0.3133个百分点。dry AP下降1.1405个百分点、wet AP下降0.7052个百分点，PCV AP提高0.5926个百分点，no_amd不变。训练目标对正确性gain为0的同类预测不构造胜负监督，推理却允许在这些记录上切换，分类正确性目标不会直接约束所有概率排序变化。这是明确的监督目标覆盖缺口，不能仅靠“9参数很少”保证不退化。

仅在两条Test胜负案例上算得选择分数AUC=1，但样本只有2条且两者都未越过0，既不能说排序完全失效，也不能宣称可靠性估计已泛化。严禁据此寻找Test最优阈值。

## 6. 已确认和仍未知的原因

**已确认的具体失效环节：** 中位数抵消均值的1例净纠错；第三模块监督没有dry偏好；锚点越过一个新dry的微小边界；固定候选纠错覆盖缩小；最终无分类收益的概率切换损害排序；内部评估含上游训练暴露及少数类小样本敏感性。

**合理但未被因果分离的解释：** 参数对训练病例适配过强，反复选择方案对开发样本适配，病例/来源特征分布不同，以及错误条件筛选导致元监督代表性不足。无法据当前终点输出给这些因素分配精确因果比例。

**不支持的简单归因：** 测试程序把权重改坏、全部因为类别数量比例、均值池化完全没用、末端选择器造成所有dry翻转、少参数就不会过拟合。已有正式评价的逐值核验和参数哈希没有支持实现错配。

患者关系、设备来源、病灶标注和标签质量不足，不能推断病理机制。没有训练反事实、独立多种子复核或完整历史参数轨迹，不能宣称已查明唯一训练根因。

## 7. 停止与后续边界

本次诊断解释失效发生在哪里，不产生新模型。不重设Test阈值，不按这些病例修改路由或中位数，不挑选有利Test子集。均值阶段的细分是事后诊断，不能改写成此前固定的最终胜出方案。

若另行开展下一版研究，开发侧首先需要真实训练外分支输出及有效dry纠错/保护监督的实际覆盖核验；不能把15例全被上游学过的dry“都正确”当可靠性训练充分。仅重训末端头或加Dropout不能保证补上这些缺口。任何新版本应回训练/开发制定规则，并另安排不受本次Test反馈影响的评价，当前Test只能保留为已使用的诊断证据。本轮到此停止。

## 交付与核验

完整阶段指标、类别与候选数分组、逐记录翻转、109监督分解、固定端点选择、线性可达性上界、逐图原生分数及来源SHA均为CSV。正式Test主要阶段指标与既有正式结果最大复算差为%.3g。统计解释11/11类风险已检查；不计算新的显著性或患者置信区间。新模型前向0、反向0、参数更新0、阈值搜索0，旧文件哈希未变。
'''%('\n'.join(table),maxdiff)
with (H/'开发与Test差距原因定位报告.md').open('x',encoding='utf-8') as f:f.write(report)
savej(H/'独立数值复核.json',dict(state='ANALYZED_SAVED_CACHE_DIAGNOSTIC_COMPLETE',formal_metric_max_difference=maxdiff,
    critical_findings_checked=['Test mean67 median66','Test anchor and final labels identical','R2 dry preferences0','Test fixed endpoint union only67',
      'Internal route feasibility10of12 vs Test3of13','class proportion term not responsible for full accuracy drop'],
    new_forward=0,new_training=0,threshold_search=0,causal_uniqueness='NOT_ESTABLISHED'))
with (H/'report_source_SHA256.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['path','SHA256_before','SHA256_after','unchanged']);w.writeheader()
    for p,h in READ.items():assert sha(p)==h;w.writerow(dict(path=p,SHA256_before=h,SHA256_after=sha(p),unchanged=True))
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for p in sorted(H.iterdir()):
        if p.is_file() and p.name!='SHA256SUMS.txt':f.write(sha(p)+'  '+p.name+'\n')
print(json.dumps(dict(state='COMPLETE',metric_check_max_difference=maxdiff,new_forward=0,new_training=0,report=str(H/'开发与Test差距原因定位报告.md')),ensure_ascii=True))
