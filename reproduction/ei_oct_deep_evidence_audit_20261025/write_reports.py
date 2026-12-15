"""No-training audit report builder. No new candidate or fitted rule."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv,hashlib,json
import numpy as np
T=Path(__file__).resolve().parent;R=T.parents[1];P=R/'reproduction/ei_oct_redundancy_complementarity_audit_20261025';S=R/'reproduction/ei_oct_multi_instance_zero_train_20261025/layout_consistent_run'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def table(n):return list(csv.DictReader((T/n).open(encoding='utf-8-sig',newline='')))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def md(n,s):
 with (T/n).open('x',encoding='utf-8') as f:f.write(s)
def csvsave(n,rows):
 with (T/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
s=read(T/'evidence_summary.json');records=table('逐记录类别证据.csv');views=table('逐图类别分数.csv');err=table('错误变化明细.csv');decomp=table('OCT分数与最终路由变化分解.csv');ld=table('逐图移除分数与路由分解.csv')
v=np.load(S/'val_per_OCT_CLS.npz',allow_pickle=False);w=np.load(T/'readout_state.npz',allow_pickle=False);cfp=np.load(P/'reproduced_validation.npz',allow_pickle=False)['cfp_cls'];nat=np.load(T/'native_val_components.npz',allow_pickle=False)
classes=['no_amd','dry_amd','pcv','wet_amd'];ix={str(rid):i for i,rid in enumerate(v['ids'])};bounds=[]
for rr in [r for r in records if r['split']=='val']:
 i=ix[rr['record_id']];y=int(v['labels'][i]);competitor=classes.index(rr['diagnostic_competitor']);a,b=map(int,v['offsets'][i:i+2]);q=v['features'][a:b].astype(float)@w['oct_W'].astype(float).T+w['oct_b'].astype(float);c=cfp[i].astype(float)@w['cfp_W'].astype(float).T+w['cfp_b'].astype(float);d=q[:,y]-q[:,competitor];cm=float(c[y]-c[competitor])
 bounds.append(dict(record_id=rr['record_id'],true_class=classes[y],K=int(rr['K']),mean_prediction=rr['mean_prediction'],competitor=classes[competitor],OCT_per_view_affine_margin=json.dumps(d.tolist()),OCT_max_affine_margin=float(d.max()),CFP_affine_margin=cm,strict_shared_competitor_dominates_true=bool(d.max()<0 and cm<0),scope='posthoc fixed-head convex bound in real affine arithmetic; not an inference rule or clinical attribution'))
csvsave('凸组合边界核验.csv',bounds)
wrong=s['wrong_records'];changed=s['changed_records'];focus={r['record_id'] for r in wrong+changed+s['LOO_changed_records']}
appendix='# 重点与全部错误记录逐例附录\n\n覆盖全部10条均值错误、3条纠正及所有LOO变类记录的并集；并集外的记录也完整保留在79行错误变化明细及689行逐记录CSV中。OCT分数是模态头分数，EI分数另经原路由。所有第一阶段OCT固定排序首张。\n\n'
for er in err:
 if er['record_id'] not in focus:continue
 rr=next(r for r in records if r['split']=='val' and r['record_id']==er['record_id']);dd=next(d for d in decomp if d['record_id']==er['record_id']);related=[r for r in views if r['split']=='val' and r['record_id']==er['record_id']]
 appendix+=f"## {er['record_id'].split(',')[0]}\n\n完整正式记录ID：\n\n`{er['record_id']}`\n\n真实类`{er['true_class']}`，K={er['K']}；单图`{er['single_prediction']}`→均值`{er['mean_prediction']}`，ABMIL`{er['ABMIL_prediction']}`。CFP头`{er['CFP_prediction']}`，均值OCT头`{er['mean_OCT_prediction']}`；均值OCT路由={float(rr['route_OCT_weight']):.6f}。\n\n"
 appendix+='| 排序索引/完整OCT路径 | OCT logits [no,dry,pcv,wet] | OCT预测 | 固定其余上下文的EI预测 |\n|---|---|---|---|\n'
 for row in related:appendix+=f"|{row['sorted_index']} / {row['OCT_path']}|[{', '.join(f'{float(row[f"OCT_native_logit_{c}"]):.6f}' for c in range(4))}]|{row['OCT_prediction']}|{row['context_fixed_EI_prediction']}|\n"
 appendix+=f"\n真类对固定主要错误类`{rr['diagnostic_competitor']}`的逐图OCT边际范围[{float(rr['true_vs_competitor_min']):.6f}, {float(rr['true_vs_competitor_max']):.6f}]；CFP边际{float(rr['CFP_true_vs_competitor']):.6f}。实数仿射凸组合阻碍：{er['affine_convex_barrier']}。\n\n"
 lo=json.loads(er['LOO_results'])
 if lo:
  appendix+='| 移除OCT完整路径 | LOO最终预测 | 最终四类logits | 真类概率 |\n|---|---|---|---:|\n'
  for row in lo:appendix+=f"|{row['removed_path']}|{row['prediction']}|{row['final_logits']}|{row['true_prob']:.6f}|\n"
 else:appendix+='K=1，无逐图移除（不能移除唯一图像后定义均值）；未补造LOO结果。\n'
 appendix+=f"\n单图→均值的真类—固定错误类边际变化：OCT分数项{float(dd['OCT_score_component']):+.6f}，路由项{float(dd['route_component']):+.6f}，浮点残差{float(dd['roundoff_residual']):+.3e}。这是按固定计算次序的算术分解，换分解次序会重分配交互项，不是训练因果证明。\n\n直接观察：{er['explanation']}。\n\n不能确认：哪张图有真实病灶/噪声、哪条标签或患者映射可靠、独立样本上是否复现。\n\n"
md('重点记录逐例附录.md',appendix)
stat='| 数据/多图状态 | N | OCT top1分歧 | 真类—主要错误类方向翻转 |\n|---|---:|---:|---:|\n'
for r in s['conflict_stats']:
 if r['group']=='multi' and r['mean_final_state']!='all':stat+=f"|{r['split']} / {r['mean_final_state']}|{r['N']}|{r['top1_disagreement_records']}/{r['N']} ({100*r['top1_disagreement_rate']:.2f}%)|{r['true_comp_sign_conflict_records']}/{r['N']}|\n"
wrongtab='| 正式CFP定位名（完整ID见附录/CSV） | K | 真类→均值 | OCT逐图预测 | CFP头 | 真类对主要错误类翻转 | 凸组合阻碍 |\n|---|---:|---|---|---|---|---|\n'
for e in wrong:wrongtab+=f"|{e['record_id'].split(',')[0].split('/')[-1]}|{e['K']}|{e['true_class']}→{e['mean_prediction']}|{e['OCT_per_view_predictions']}|{e['CFP_prediction']}|{e['true_vs_competitor_sign_conflict']}|{e['affine_convex_barrier']}|\n"
four='| 记录 | 单图→均值 | OCT分数变化项 | 路由变化项 |\n|---|---|---:|---:|\n'
for e in changed:four+=f"|{e['record_id'].split(',')[0].split('/')[-1]}|{e['single_prediction']}→{e['mean_prediction']}|{e['OCT_score_component']:+.6f}|{e['route_component']:+.6f}|\n"
md('EI多OCT均值池化深层瓶颈审计报告.md',f'''# EI多OCT均值池化深层瓶颈审计报告

## Material Passport

- 类型：零训练源码、缓存类别证据与冻结读出审计；状态：`VERIFIED`（来源、数学/数值核验、缓存读出复现）。
- 决策：**NO-GO：当前不开发“类别证据冲突校正模块”；保留均值池化。** 局部存在可观察的等权证据折中问题，但尚无仅凭推理信息选择正确修正方向的可靠依据。
- 产生时间：{datetime.now(timezone(timedelta(hours=8))).isoformat()}。
- 骨干网络前向0、训练0、反向0、参数更新0；未读取Test或改历史源码、模型、预测和报告。只从原检查点CPU导出六个既有张量，再对既有CLS做原分类头/路由的冻结算术。复用认证桥接仅按原机制追加连接收据，不属于修改实验结果。
- 所有79例都是反复用于开发的验证记录；训练统计是已参与模型拟合的记录统计，不是折外结果；患者级独立性未核实。

## 1. 真实调用链与均值到底解决什么

`data/dataset.py`190–215行：每个模态从同条正式记录的路径组取图，训练随机取1张，验证排序取首张，因此原实际I=1。`nets/ei_fusion.py`64–130行：第一阶段两模态特征经INT投影送入另一模态第二阶段；MSRA在第二阶段最后一个Transformer block前修改patch，之后backbone.norm再提CLS。源码本就支持实例均值，但原加载策略没有把整组OCT送进去。

当前权威均值运行保留原第一阶段OCT首图、CFP、INT、MSRA与原分类头，仅聚合第二阶段全部OCT post-norm CLS。因此它解决的是**第二阶段原来仅利用排序首张、其他OCT未进入分类证据的问题**，不是提出了一个新的均值算子，也不是已经解决所有输入上下文偏差。

以缓存中的post-norm CLS为h_i，h̄=Σh_i/K；原OCT分类头确为带偏置的`nn.Linear(768,4)`：

`o(h̄)=W_O h̄+b_O = (1/K)Σ(W_O h_i+b_O)`。

这里的h_i已经包含Transformer、MSRA、逐图LayerNorm及固定CFP第一阶段提示的非线性结果。**聚合后、OCT分类头前没有额外LayerNorm/GELU/BN；OCT头本身也没有Softmax。** 不能把均值移到编码器或逐图LayerNorm之前。

另一路`c=W_C h_C+b_C`。原最终路由为：

`g=Softmax(W_R concat(h_C,h̄)+b_R)`；`z=g_C c+g_O o(h̄)`；最终概率`p=Softmax(z)`。

因此OCT头的线性等式成立，但**最终EI的路由权重也随h̄变化，不能将“最终EI逐图logits求均值”或“逐图概率求均值”当成当前均值池化。** `route_feature.detach()`及`out_scores.detach()`影响训练梯度，不会取消这些前向数值依赖。

### 实测等式与数值精度

689条正式唯一记录全部核验：用原float32权重、缓存CLS转float64做仿射计算，`o(mean(h))−mean(o(h))`最大绝对误差 **{s['linear_identity']['float64_max_abs']:.3e}**，符合有限精度求和误差。

原实际BF16执行会先量化Linear操作数/结果，故不保证逐位交换：79条val中，原BF16“均值特征过头”与“逐图BF16头分数平均”最大差 **0.03125**，但OCT头argmax无变化（0/79）。这不是发现了隐藏非线性层，而是量化/求和顺序差异。所有归因与最终预测均使用原native路径，不把浮点参考替代历史结果。

本轮以缓存和六个原张量复核原CUDA BF16读出：79例单图、79例均值及已有92次LOO最终logits**逐值相等，最大差0**。未运行任何编码器。CPU FP32/FP64及CPU BF16参考不能逐值复现原GPU算术，其差异保留在`readout_numerical_probe.json`，未用其产出新的模型成绩或放宽native复现标准。

## 2. 来源、对齐及ABMIL控制

仅使用`ei_oct_multi_instance_zero_train_20261025/layout_consistent_run`权威预测/特征，未用任务根目录首轮布局不一致输出。训练610条、952个CLS，val79条、134个CLS；offset差=K、ID/标签/类顺序与正式anno逐一相等，记录ID不重叠。bag内路径为字典序，尤其5684/4699/5791等不能按anno中书写顺序索引。

原检查点SHA256：`7f5acc62ba2a152b600c1a0c3513d041ba98f77b0b4fe9aeb515c9586ab38dc5`。六个张量的shape/dtype/逐张量SHA与此前1522状态张量清单对应项一致；CPU导出前后检查点SHA不变。新读出权重仅35KB文件，不下载大模型。

均值与ABMIL使用同一个冻结检查点、post-norm CLS接入点、相同CFP/第一阶段/原head/route与val布局。ABMIL的不同之处是49,280参数的`768→64→1`标量实例打分、Tanh及包内Softmax；每张图只有一个标量权重，四类共享。初始化零末层严格复现均值；训练147步后79例类别仍与均值一致。

**另一个必须披露的训练事实：** `screen.py`的`loss_for`明确只用原第二阶段OCT头的CE训练池化参数；原最终融合路径保留detach，不是以最终融合CE直接优化新池化。其他EI参数冻结。它是既有协议，不是程序错误；本轮没有改梯度或训练目标。不能把这一次极短训练无新增纠错当作所有ABMIL均无效的证明。

原始结果复算口径继续为Softmax概率mAP/mAUC及Macro P/R/F1：单图90.8931/96.1359、67/79；均值94.3380/97.6360、69/79；ABMIL94.3568/97.6572、69/79。均值纠正3例、新增1例，ABMIL无新纠错。完整历史分组指标保留为输入，不用新精度读出替换旧指标。

## 3. 逐图类别证据：先区分三种“分歧”

`逐图类别分数.csv`共有1086行（训练952＋验证134），保存每张原CLS经原OCT头产生的四类native logits、相应Softmax、预测类、top2间隔、完整路径/记录ID/索引与feature SHA。验证部分另外保存固定第一阶段/CFP的原EI读出，明确区别OCT模态头预测与最终EI预测。训练CFP CLS未缓存，相关最终逐图EI字段标为NOT_SAVED，不冒充存在。

`逐记录类别证据.csv`689行记录：逐图投票、各类别logit最小/最大/标准差、减去各图四类均值后的分数波动、6对类别的相对排序翻转、以及真类相对固定主要错误类的边际。真类和“真类—竞争类”字段只用于事后诊断；不是推理输入或训练规则。

- **A：top1相同、强度不同。** 可能仍有非top1类别排序变化；不能因分数有差异便称为互相冲突。
- **B：top1不同。** 是推理可观察的分歧，但可能只是PCV与wet两种错误答案之间的分歧。
- **更针对性的事后检查：真类与主要错误类的边际是否在实例间正负翻转。** 这才说明包中至少存在对该二类边界方向相反的证据；仍不能说明哪个实例在未知标签时更可靠。

{stat}

验证37条多图中10条top1分歧：其中4条最终错、6条最终对。5条多图错误有4条分歧（80%），32条多图正确有6条分歧（18.75%），存在描述性关联；但把“有分歧”当作错误指示时，10条中仍有6条原本正确。不能把这一观察直接变成自动修正规则，也没有进行阈值拟合或显著性检验。

更关键的是5条多图错误只有2条真类—主要错误类方向翻转；另外3条没有包含能超过该错误类的真类证据。训练同样可见错误包分歧较多，但它们是训练内预测，并不能替代独立复核。

## 4. 全部错误、纠正和新增错误

均值10条错误中，**5条K=1**，根本不存在多实例等权或图间冲突；另5条K>1才可能涉及聚合。全部10条如下，不只挑选4713一例。

{wrongtab}

完整记录ID、各张四类分数、均值/ABMIL/CFP/OCT头、LOO输出和解释在`重点记录逐例附录.md`逐例给出；它覆盖全部错误、3条纠正及所有LOO变类记录的并集。`错误变化明细.csv`完整79行，不只输出重点或有利案例；预测不变的记录也保留。

### 两种真正不同的多图错误

**4699-r、4713-l：存在可用但被折中的局部真类证据。** 4699的逐图OCT预测按排序为[wet,PCV,PCV]，PCV−wet边际从−5.628906到+1.156250；两个PCV票并不能压过另一张更强wet分数，均值最终仍wet，CFP也wet。4713两张为[PCV,wet]，PCV−wet边际+0.343750与−1.437500，均值OCT边际−0.562500；CFP头虽然PCV正确，原路由仍判wet。它们支持等权证据折中有局部损失，但没有给出标签未知时该信谁的可靠依据。

**5354-l、5791-l、5804：聚合前固定头已经缺乏对关键错误类的正向真类证据。** 5354两个实例都PCV；5791在PCV/wet间分歧，但真dry对PCV的边际在所有图都负；5804在wet/PCV间分歧，但真dry对wet的边际也全部负。不能把后两者的“不同疾病票”误写成“已有正确dry证据被平均压掉”。

### 对普通注意力池化的一个可复核边界

固定真类y及一个错误类r。如果每个实例的原仿射OCT头都满足`o_i[y]−o_i[r]<0`，且固定CFP头也满足`c[y]−c[r]<0`，则任何非负、和为1、四类共享的实例权重，再经过非负的原模态路由，都不能使y超过r（实数仿射算术）。因为各个负边际的凸组合仍为负。**这不是在搜索或拟合最优权重，只是检验已有分数的符号约束。**

5条多图错误中3条（5354/5791/5804）满足该充分条件；全部79例中另有1条K1错误满足。具体原float64仿射边际与CFP边际见`凸组合边界核验.csv`，没有近似代替native成绩。此边界不证明疾病本身不可识别，只约束**当前固定特征/分类头＋普通凸加权**，也不禁止更换表示或分类边界后出现不同结果。

### 3条纠正并不是“没有分歧”的样本

5141-l、5342-r的逐图OCT预测都是[PCV,wet]，均值改对wet；5684是[wet,PCV,PCV]，均值改对PCV。它们同样有分歧。尤其5684与4699具有相同投票模式但均值结果一对一错，说明“检测到分歧/多数票”不足以给出可靠的统一修正方向。本轮没有把投票另立为新候选或计算择优投票成绩。

## 5. 区分OCT证据变化与最终路由变化

从单图0到均值1，CFP头分数c固定，原生路由g和OCT头分数o可变。对四类完整保存以下按固定顺序的算术分解：

`Δz = g_O,0 (o_1−o_0) + (g_C,1−g_C,0)c + (g_O,1−g_O,0)o_1 + 浮点残差`。

第一项为固定旧路由的OCT分数项，后两项合为路由项。逐记录选取同一真类—固定错误类对分解边际，不在变化前后偷换竞争类。79条的最大分数重构残差为{s['decomposition_max_roundoff']:.3e}。此分解依赖先改OCT分数、后改路由的次序，是算术记账，不证明训练因果或唯一归因。

{four}

在这4条改变正误的记录中，OCT分数项决定主要变化方向，路由项不能简单概括为“自适应路由帮助选择好图”；5684的路由项甚至与纠正方向相反。92次LOO的同类分解全部另存，没有选择性汇报。

全79例均值OCT路由均值0.950966、中位0.979977、范围0.520984–0.999170；CFP头50/79正确，OCT均值头68/79，最终69/79。高OCT权重与OCT较强的总体成绩相容，不能直接称为错误门控。存在CFP正确而OCT/最终错误的案例（4713、4671、4722），但这不足以支持降低所有样本的OCT权重。原`prior_gaps`是训练路由目标设计，不是本轮自动发现的bug，也没有改它。

## 6. 四种瓶颈的证据矩阵

| 假设 | 支持证据 | 反例/不支持 | 未确认事项 | 是否值得下一轮模块训练 |
|---|---|---|---|---|
| 等权聚合削弱有效证据 | 4699/4713的真类边际正负并存；移除特定图可纠正；均值本身也纠正3例 | 5条错误K1无聚合；3条多图错误落入固定头凸组合阻碍；移除也让3条正确变错 | 未知标签时选对图的可靠指标 | 当前不值得直接训练；只承认局部现象 |
| 类别证据冲突 | 错误多图4/5 top1分歧；训练也有描述性关联 | 正确多图6/32也分歧；只有2/5错误真类方向翻转；其余是错误类间分歧 | 能否从冲突推断可靠修正方向/独立复现 | NO-GO冲突校正模块 |
| 第一阶段首图上下文限制 | 源码确认OCT首图影响CFP第二阶段INT；本轮固定它 | 未对第一阶段其他候选做干预，不能量化其利弊 | 改第一阶段后CFP、route及OCT间关系是否改变 | 仅列缺口；本轮不扩展骨干前向 |
| 数据/样本限制 | train仅19条唯一dry、重复平衡；训练有相同图像；val仅79多轮开发；患者映射不明 | val未发现完全重复图像；不能断言患者泄漏或重复导致错误 | 独立患者/眼/检查映射、实例质量/病灶证据、未开发评价集 | 应先补证据，不靠新结构规避 |

重复图像、跨记录同图和病例独立性不是一回事；CLS差异不等于病灶互补，相似度高也不等于有害。训练统计使用610条唯一记录而非1168个平衡行；没有把重复行计成新病例。

## 7. 新模块可行性与技术差异：为什么NO-GO

普通ABMIL的实数形式仍是`Σ a_i o_i,c`，a_i非负归一化且四类共享。若只是换一个打分MLP、再加一个分支但最后仍做这种标量凸加权，其可表达范围没有绕过上述边际阻碍，不能把它命名为新的“冲突校正”便认为解决了问题。

真正按类别改变分数或改变分类边界，数学上可以超出普通ABMIL的共享权重限制；但这也引入类别校准/新增读出能力，与原分类头/路由功能重叠。**目前没有证据说明仅凭推理时的实例logits、分歧或原CFP分数，就能可靠决定向哪一类修正、何时应保持均值。** 对“有冲突就改”这一思路，6条原正确分歧包本身就是必须保护的反例。保留默认均值要求可靠的触发依据，而这正是缺失项，不能用一个零初始化门控代替证据。

因此不设计新的复杂公式、不给人为参数向量、不拟合四类权重/阈值、不实现新模块。不能把真类、已知纠错名单或此次凸组合阻碍标记输入未来推理。

| 方案/接入点 | 新增参数 | 新增训练 | 状态与风险 |
|---|---:|---|---|
| 保留第二阶段post-norm CLS均值 | 0 | 0 | 当前最简单、已复现的候选；不声称新MIL理论 |
| 既有ABMIL同接口 | 49,280 | 已有147步，本轮0 | 无新增纠错，原协议优化OCT辅助CE；不追加 |
| 新的类别证据冲突校正 | NOT_DESIGNED / UNKNOWN | NOT_RUN；成本UNKNOWN | 可靠触发/修正方向缺证据，未形成可审查结构，不编造参数量或GPU耗时 |
| 标签驱动删图/权重/阈值/择优子集 | 不适用 | 禁止 | 将开发标签写入规则，不能作为方案 |

如果未来证据补齐，接入候选仍须清楚区分是在norm后池化、OCT头后改分数，还是最终route后改分数；后三者影响原分类语义和校准不同。本轮没有授权任何实现，也不预设哪一种更优。不能仅凭“参数少、零初始化、默认等于均值”证明会保护召回或泛化。

## 8. 新颖性阶段的停止门槛

第三阶段未得到可识别的可靠修正规则，因此**第四阶段新一轮定向新颖性检索标为NOT_RUN**，不为填满报告而先选择一篇论文再倒推问题。此前已核实的MM-MIL/LAF等资料仅作为既有实例注意力已有先例的背景，不宣称本轮重新完成所有全文审查，也不据此拼接新模块。本轮没有提出一个可声称原创的方法。

技术差异可讨论不等于创新性成立。共享标量权重仍是普通ABMIL类；按类/按分支修正是更大方法空间，但需同时满足可靠依据、可训练数据、对照和独立评价，当前均不充分。

## 9. 最终五问

1. **最值得研究的具体问题：** 固定头下，不同实例有时给出强度不均的相反真类证据（4699/4713），有时却根本没有真类对关键错误类的正证据（5354/5791/5804）。应先区分“证据选择失败”与“已有表示/分类边界不支持真类”，不能统称冗余或冲突。
2. **是否真实瓶颈：** 两条记录的局部等权折中现象有可复核数值证据；“它是均值错误的统一、可泛化根因”证据不足。5条K1错误、3条凸组合阻碍和6条正确分歧包限制了这一解释。
3. **能否用与ABMIL不同的模块解决：** 数学上改变类别分数/分类边界可能有更大表达能力，但当前无法证明可靠推理依据或实际可解性，不能承诺一个模块解决这些异质错误。
4. **最小最有依据方案：** 当前只有保留均值（0参数、0新增训练）有足够依据。新模块参数/成本不估造，不执行训练。
5. **缺什么、为什么停止：** 缺少未参与反复开发的数据、可信患者关联、可用于判断实例可靠性/病灶的证据，以及能在不知道真类时保住6条正确分歧包并纠错的可复核规律。没有这些，再加类别门控极易把当前79例当校准集反复追指标，不能形成可靠创新结论。

最终：**NO-GO新模块开发；保留均值池化。** 所有诊断产物和失败/精度说明保留，服务器保持开启。本轮结束，等待用户下一步指令。
''')
md('执行日志.md','''# 执行日志

本任务所有新增文件仅写入`reproduction/ei_oct_deep_evidence_audit_20261025`（本地及服务器同名独立目录），未覆盖历史资产。无子智能体。

1. 只读检查指定EI、数据加载器、MSRA、均值/ABMIL接入代码及既有缓存/移除结果。对已知资产目录作局部文件清单查询，未扫描原图或整个项目；本地`fusion_gradient_repair_20261021`不存在，仅使用已核实服务器引用。
2. 旧SSH会话失效；端口可达。复用已授权RejectPolicy/主机密钥桥接，用户在隐藏窗口认证后连接。密码未写入任务/磁盘/日志，未在聊天接收。
3. 实际命令：服务器`venv/bin/python reproduction/ei_oct_deep_evidence_audit_20261025/export_readout_cpu.py`。map_location=cpu、weights_only、mmap读取已知完整checkpoint，只导出6个既有张量；前后SHA一致，torch.cuda未初始化，model_forward_calls=0。
4. 本地纯算术CPU FP64/FP32/BF16精度检查保存`readout_numerical_probe.json`。它们不完全等于原CUDA BF16输出，未用于替代历史成绩、未放宽复现标准。
5. 实际命令：服务器`venv/bin/python reproduction/ei_oct_deep_evidence_audit_20261025/cached_readout_probe.py > .../readout_probe.log 2>&1`。仅在缓存上调用3个原Linear和原Softmax/加权；没有构建或运行编码器。单图、均值79例及原92条LOO均逐值复现后才输出逐图原读出。输入哈希及张量身份检查先通过；无optimizer/backward/参数更新。该脚本运行约3秒（桥接实测含启动），不是新模块训练耗时估计。
6. 小型NPZ/回执下载并核对SHA。发现本新读出manifest在创建时把自身空文件的哈希列入（不是权威缓存错误）；第一次本地分析在校验该条时停止，未写数值CSV。原manifest保留，确认唯一问题是自引用后只排除该自条目，其余负载及全部历史manifest独立核验通过。记录`manifest_self_reference_audit.json`，不隐藏、不称为训练失败。
7. 实际命令：`D:/python/python.exe -X utf8 reproduction/ei_oct_deep_evidence_audit_20261025/analyze_evidence.py`。完整689条记录、1086个实例、79条结果与92条既有干预，未拟合新规则。产生CSV与`evidence_summary.json`。
8. 实际命令：`D:/python/python.exe -X utf8 reproduction/ei_oct_deep_evidence_audit_20261025/write_reports.py`。按数据证据作NO-GO，未启动新颖性检索/新模块/训练，未读取Test。最终信源→逻辑→未证实信息终审及产物SHA另存。

输入文件及SHA见`输入来源与SHA256.csv`与`actual_input_files_SHA256.json`；后者为本分析显式读取的科研文件，不冒充操作系统/解释器所有库文件的全量访问追踪。真实标签只用于事后分组/边际检查，不参与原读出或新规则拟合。
''')
matrix=[dict(hypothesis='equal_weight_evidence_loss',support='4699/4713 mixed-sign true-vs-competitor margins; selected LOO corrects',counter='5K1 errors and3 multi convex barriers; LOO also harms3 correct',unknown='inference-time reliable direction of correction',decision='NO_GO_NEW_MODULE'),dict(hypothesis='class_evidence_conflict',support='4/5 wrong multi vs6/32 correct multi have OCT top1 disagreement',counter='only2/5 wrong multi have true-competitor mixed signs;6 correct conflict bags',unknown='out-of-development reproducibility and reliability cue',decision='DESCRIPTIVE_ASSOCIATION_NOT_SUFFICIENT'),dict(hypothesis='stage1_context',support='source fixes sorted-first OCT feeding CFP INT; exact previous controls',counter='no stage1 intervention performed',unknown='new CFP features under other stage1 OCT unavailable',decision='NOT_RUN_NO_BACKBONE_EXPANSION'),dict(hypothesis='data_and_samples',support='19 unique dry train; repeated balance; exact duplicate train images; patient mapping unknown',counter='no exact duplicate val images; no proven patient leakage',unknown='patient/eye/visit mapping, lesion/quality annotations, independent records',decision='EVIDENCE_GAP_BEFORE_STRUCTURE')]
csvsave('四类瓶颈证据矩阵.csv',matrix)
files=read(T/'actual_input_files_SHA256.json');extras=[T/'readout_numerical_probe.json',T/'source_and_scope_review.json',T/'manifest_self_reference_audit.json',P/'literature_method_audit.md']
for p in extras:files[str(p)]=sha(p)
rows=[dict(path=p,SHA256=h,role='actual local scientific input or retained receipt') for p,h in files.items()]
rec=read(T/'head_export_receipt.json');rows.append(dict(path=rec['checkpoint'],SHA256=rec['checkpoint_SHA256_before'],role='server full checkpoint CPU read before/after; not downloaded'))
csvsave('输入来源与SHA256.csv',rows)
print(json.dumps(dict(report='EI多OCT均值池化深层瓶颈审计报告.md',records=len(records),per_view_scores=len(views),validation_rows=len(err),case_appendix_records=len(focus),decision='NO_GO_NEW_MODULE'),ensure_ascii=False))
