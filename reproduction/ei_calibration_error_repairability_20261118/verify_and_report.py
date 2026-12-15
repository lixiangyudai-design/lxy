"""Strengthen the scalar-convex-score limit; write a descriptive decision report."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,obj):
    with (H/name).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(name,rows):
    with (H/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
s=read(H/'summary.json');manifest=read(H/'source_manifest.json')
for p,h in manifest['input_SHA256'].items():assert sha(Path(p))==h
path=R/'reproduction/ei_correction_calibration_protocol_20261118/verified_download/calibration97_outputs.npz'
z=dict(np.load(path,allow_pickle=False));names=manifest['class_order'];certificates=[]
with (H/'全部97条证据与可修正性.csv').open(encoding='utf-8-sig') as f:records=list(csv.DictReader(f))
assert [r['record_id'] for r in records]==z['ids'].tolist()
for i,y in enumerate(z['labels']):
    a,b=map(int,z['offsets'][i:i+2]);vectors=np.vstack([z['CFP'][i],z['OCT_mean'][i],z['per_image_scores'][a:b]]).astype(np.float64)
    rivals=[];gaps=[]
    for j in range(4):
        if j==y:continue
        gap=float((vectors[:,j]-vectors[:,y]).min())
        if gap>0:rivals.append(names[j]);gaps.append(gap)
    certificates.append(dict(record_id=z['ids'][i],true_class=names[y],K=int(z['counts'][i]),mean_correct=bool(z['mean'][i].argmax()==y),
        common_rival_for_CFP_mean_and_all_OCT=bool(rivals),rivals=json.dumps(rivals),minimum_rival_advantage=json.dumps(gaps),
        scope='for each rival: every stored vector has score_rival>score_true; applies to shared nonnegative convex weights only'))
    if rivals:
        assert z['mean'][i].argmax()!=y
        assert records[i]['repairability_bucket']=='NO_ROOM_IN_TESTED_PAIR_OR_SINGLE_INSTANCE_SCORE_FAMILIES'
        assert records[i]['two_branch_mix_feasible']=='False'
all_common=[r for r in certificates if r['common_rival_for_CFP_mean_and_all_OCT']]
assert len(all_common)==12
original_limit=[r['record_id'] for r in records if r['repairability_bucket']=='NO_ROOM_IN_TESTED_PAIR_OR_SINGLE_INSTANCE_SCORE_FAMILIES']
assert set(original_limit)=={r['record_id'] for r in all_common}
table('共同竞争类凸组合界.csv',certificates)
with (H/'正确错误与单多图对照.csv').open(encoding='utf-8-sig') as f:stats=list(csv.DictReader(f))
correct_multi=next(r for r in stats if r['group']=='correct' and r['scope']=='multi_OCT')
error_multi=next(r for r in stats if r['group']=='error' and r['scope']=='multi_OCT')
special=[r for r in records if r['repairability_bucket']=='MEAN_PAIR_INFEASIBLE_SOME_INSTANCE_SCORE_ROOM']
save('independent_bound_verification.json',dict(state='PASS',source_hashes_unchanged=True,original_mean_fusion_replay=True,
    exact_input_strict_common_rival_certificates=12,certificates_cover_all_remaining12=True,
    nonlinear_feature_models_not_ruled_out=True,class_specific_different_weight_vectors_not_ruled_out=True,
    no_optimization_or_fitted_weight=True,Test=False,development=False))
report=f'''# 97条校准记录：错误可修正空间审查

日期：2026-11-18。状态：**分析完成；不批准新模块训练。**

只读取新390训练链路产生的97条校准缓存及来源回执。原EI无MSRA、INT/头/路由均原样。检查点SHA256为`{s['checkpoint_SHA256']}`；缓存ID、标签、offset、路径及分支融合均已核验。原分数加权式逐值复现，最大差0。没有读取122开发或Test，也没有新模型前向、反向或参数更新。

## 1. 20条错误分成三种情况

|情况|数量|实际证据|可以支持什么|
|---|---:|---|---|
|两路完整分数存在事后可修正空间|5|真类能在两路分数线段上成为最高类；全部属于至少一路当前分类正确的病例|分支融合有局部机会，但不是已学会可靠性|
|均值两路无法修正，个别OCT仍有正确类别证据|3|3条均有单图OCT真类top1；其中只有1条在固定均值路由下用该图分数可改对|仅支持少量实例证据被当前读出掩盖的现象；不能自动批准聚合模块|
|现有CFP、均值OCT及全部单图分数被共同竞争类压过|12|每条存在同一错误类别，其分数在所有这些向量中都严格高于真类|各类别共享同一组非负凸组合权重时，任何这类重加权都不能修复|

5+3+12=20。15条两路均错中，没有一条能仅在当前CFP与均值OCT两向量之间混合改对；其中3条属于第二组，12条属于第三组。

两向量可行性通过原始logits的线性不等式求交判断，使用精确有理数及原argmax的最低索引并列规则。没有扫描λ网格、拟合权重或输出可部署的逐病例权重。

第三组还有更强的共同竞争类证明：若对每一个已有分数向量v都有v[r]>v[y]，则任意共享非负系数且总和为1的混合仍满足s[r]>s[y]。12条均满足这一条件，详见`共同竞争类凸组合界.csv`。

**适用边界：**这个证明不排除不同类别使用不同权重、带负系数的变换、重新训练分类头、非线性读出或改变特征。尤其不能声称已经证明原始图像/CLS缺少疾病信息。它排除的是一类普通共享凸加权修复，不是所有模型。

## 2. 3条实例证据案例

'''
for r in special:
    report+=f"- `{r['record_id']}`：真类{r['true_class']}，K={r['K']}，均值判为{r['mean_prediction']}；逐图OCT预测{r['OCT_instance_predictions']}；固定均值路由存在改对图像={r['fixed_mean_route_any_instance_true_top1']}。\n"
report+='''
每张OCT四类logits、概率、真类与最强竞争类边际，以及所有77条正确记录的相同字段均已保存。固定路由的逐图融合是缓存算术反事实，不是原模型换图后的完整前向；真实原路由可能随新聚合特征改变。

## 3. 与正确记录对照

'''
report+=f"多OCT错误记录中，{error_multi['instance_disagreement']}/{error_multi['N']}条有逐图预测分歧；多OCT正确记录中也有{correct_multi['instance_disagreement']}/{correct_multi['N']}条存在同样分歧。\n\n"
report+='''
分歧在本组错误中更常见只是描述性观察，样本数、真实类别分布和候选数量均不同。它不是可靠的删图/降权依据；不能按本批标签设阈值，也不能据CLS或分类头分数证明病灶定位。

20条错误中10条只有一张OCT，另外10条为多图。坚持单图恒等的跨OCT关系模块不可能修改这10条单图错误。即使允许事后知道标签选择现有单图，20条中也只有7条存在OCT单图真类top1；固定当前均值路由后仅2条能由某个现有单图分数改对。

因此，候选关系或实例模块的潜在空间不能由“有多图”或“出现分歧”直接推定，更不能把12条共同竞争类错误全部交给一个普通权重头。

## 4. 最值得研究的问题与当前决策

最具体的主问题是：**当前原分类读出在一批PCV/wet等病例上形成了跨模态、跨候选一致的错误类别优势，单纯共享加权无法改变其排序。**

仍须区分：原特征是否已经包含尚未被原线性头利用的区分信息，还是确实需要改变特征学习。现有四类分数本身不能回答这个问题。不能直接将“共同错误”归因于特征不足、标签错误、病灶缺失或梯度冲突。

5条分支机会以及3条实例机会都是真实观察，但样本量不足以证明一个复杂可靠性或关系模块可泛化。当前不批准R²T、另一套门控或继续训练旧聚合。

如果继续，下一项应先设计**同源、同容量、同监督的特征读出检验**，判断原CLS或原Patch是否能在不依赖真值挑病例的条件下提供额外区分；必须先明确它与已有失败读出的新信息和新数据区别，不能把旧实验重新命名。本轮不自动实施。

## 5. 证据限制与交付

97条仅对这条新390上游为参数训练外记录，并非研究者全新独立评价；患者身份映射未知，dry仅3条。所有可修正性使用真值作事后判断，是机会界，不是部署成绩，不报告“oracle模型”准确率。

交付包含全部97条与152张OCT的可复核CSV、20条错误明细、逐类/分组统计、共同竞争类证明和输入哈希。原文件未变；本轮到此停止，没有拟合选择器或读取Test。
'''
with (H/'校准错误可修正空间审查报告.md').open('x',encoding='utf-8') as f:f.write(report)
files=[p for p in H.iterdir() if p.is_file()]
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for p in files:f.write(sha(p)+'  '+str(p)+'\n')
print(json.dumps(dict(status='COMPLETE_STOPPED',pair_room=5,instance_room=3,common_rival_limit=12,training=False),ensure_ascii=False))
