"""Build final evidence-based reports; no inference or learning."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv,hashlib,json
import numpy as np
T=Path(__file__).resolve().parent;R=T.parents[1];TZ=timezone(timedelta(hours=8))
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def md(n,s):
 with (T/n).open('x',encoding='utf-8') as f:f.write(s)
def js(n,d):
 with (T/n).open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2)
def wc(n,rows):
 with (T/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
s=read(T/'numeric_audit_summary.json');protocol=read(T/'protocol.json');done=s['frozen_receipt']
rows=list(csv.DictReader((T/'逐记录特征相似度.csv').open(encoding='utf-8-sig')))
loo=list(csv.DictReader((T/'逐图移除贡献明细.csv').open(encoding='utf-8-sig')))
grouped=list(csv.DictReader((T/'逐记录移除敏感性.csv').open(encoding='utf-8-sig')))
begin=datetime.fromtimestamp(read(T/'started.json')['time_unix'],TZ).isoformat();end=datetime.fromtimestamp(done['time_unix'],TZ).isoformat()
names={'single':'EI＋MSRA 单图','mean':'多OCT均值','ABMIL147':'ABMIL147'}
tab='| 条件 | mAP% | mAUC% | mS2% | Macro P% | Macro R% | Macro F1% | Accuracy% | 正确数 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
for name,m in s['metrics'].items():
 tab+='|'+names[name]+'|'+'|'.join(f'{m[k]*100:.6f}' for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'])+f"|{round(m['accuracy']*79)}/79|\n"
focus='| CFP定位名（CSV以完整ID关联） | K | 平均cos | 原单图→均值 | 各次移除后：移除序号 / 预测 / 真类概率 / 概率边际 |\n|---|---:|---:|---|---|\n'
for r in s['focus_records']:
 rr=next(x for x in rows if x['split']=='val' and x['record_id']==r['record_id']);items=[]
 for q in loo:
  if q['record_id']==r['record_id']:items.append(f"{q['removed_sorted_index']} / {q['LOO_prediction']} / {float(q['LOO_true_prob']):.4f} / {float(q['LOO_prob_margin']):+.4f}")
 focus+=f"|{r['CFP_path'].split('/')[-1]}|{rr['K']}|{r['cosine']:.6f}|{rr['single_prediction']}→{rr['mean_prediction']}|{'；'.join(items)}|\n"
changed='| 正式记录的CFP定位名 | 真实类 | 移除OCT | 均值→移除后 | 真类概率变化 |\n|---|---|---|---|---:|\n'
for q in loo:
 if q['prediction_changes']=='True':changed+=f"|{q['record_id'].split(',')[0].split('/')[-1]}|{q['true_class']}|{q['removed_OCT_path']}|{q['mean_prediction']}→{q['LOO_prediction']}|{float(q['delta_LOO_minus_mean_true_prob']):+.6f}|\n"
delta={k:(s['metrics']['mean'][k]-s['metrics']['single'][k])*100 for k in ['mAP','mAUC','mS2','F1','accuracy']}
abdelta=(s['metrics']['ABMIL147']['mAP']-s['metrics']['mean']['mAP'])*100
md('EI多OCT冗余与互补性审计报告.md',f'''# EI多OCT冗余与互补性审计报告

## Material Passport

- 类型：冻结前向复现＋缓存只读诊断；状态：`VERIFIED`（数值复现和92次移除计算）。
- 主要决策：**保留多OCT均值池化；停止本轮ABMIL追加投入，暂不开发去冗余、跨模态引导或不确定性新模块。** 这是现有证据不足以支持新增结构的决定，不是证明所有这些方法均无效。
- 冻结诊断开始：{begin}；完成：{end}；实际运行{done['elapsed_seconds']:.3f}秒。报告生成：{datetime.now(TZ).isoformat()}。
- 原始79例开发验证集已多轮使用；以下均为探索性分析。没有独立泛化、显著性或临床有效性结论。
- 本轮训练更新0、反向传播0；未访问Test；未改历史源码/检查点/预测/划分；没有拟合权重、删图阈值或新增模块。

## 1. 来源、对齐和接口

权威缓存仅使用`reproduction/ei_oct_multi_instance_zero_train_20261025/layout_consistent_run/`。任务根目录首轮布局不一致的同名预测未使用；根目录`authorized_records.json`与图像哈希清单是两轮共享且经过核验的输入元数据，并非首轮预测。

| 集合 | 标注行数 | 唯一记录 | 单OCT | 多OCT | 逐图CLS形状 | offsets形状 | K分布 |
|---|---:|---:|---:|---:|---|---|---|
|train|1168|610|354|256|952×768|611|1:354，2:181，3:67，4:5，5:3|
|val|79|79|42|37|134×768|80|1:42，2:24，3:10，4:2，6:1|

两集合完整记录ID/标签逐一与正式anno对齐，记录ID不交叉；offset差等于K，首尾及768维有限性均通过。类别顺序`no_amd,dry_amd,pcv,wet_amd`。每个bag内特征按OCT路径字典序排列；不能按anno路径原顺序直接索引。例如5684的anno先写001，但缓存第0张是000。

本地缓存SHA256分别为train `91aaf7d2327f2f775d4d46f74ad5fb15c091a918adfb744f6234f059ae3aaf62`、val `e51606a7078c3002d72a89f15a29a852b416da10a42d20750c05f892c058cfcd`，均与此前服务器清单匹配。ABMIL第0/147步及来源回执也与其清单匹配。完整输入见`输入文件SHA256.csv`。

基准完整EI＋MSRA检查点SHA256为`{protocol['checkpoint_SHA256']}`。当前实际源码哈希与权威运行一致。`nets/ei_fusion.py`64–130行显示：第一阶段生成双向INT，第二阶段按图提特征，post-norm后实例均值，原模态Linear分类头，再由拼接CLS路由对模态分数加权。`data/dataset.py`当前实际每模态I=1，训练随机一张，验证排序首张。模型源码有实例均值并不代表原数据加载已使用多图。

逐图CLS来自同一冻结检查点、同一输入布局、同一第二阶段OCT `backbone.norm`输出[:,0]。额外图特征提取时，第一阶段OCT、CFP与INT固定，这一点复用此前逐批回执。本轮将缓存CLS均值注入该norm输出的CLS位置，随后运行**原完整EI下游路径**，包括原OCT分类头和原自适应route；没有用近似线性读出替代模型。

本轮先完成全部79例A/B复现，再启动LOO。单图与均值logits相对权威缓存最大差均为**0**，类别完全一致；42条单图记录A/B逐值相等。每次干预都核对第一阶段分数、两路INT投影、CFP CLS及CFP分类分数相等，原fc和route输入正确。容差为严格array_equal/torch.equal，未放宽标准。

**LOO含义限制：只移除第二阶段一个CLS；第一阶段仍保留原排序首张OCT，即使它在第二阶段被移除。** 因此不是把该图像从整个EI输入中删除，也不代表无该图像信息的临床决策。

## 2. 三组结果与类别取舍

{tab}

所有排序指标都来自同一个`single_label_metrics.py`对float64 Softmax概率的计算，P/R/F1为固定四类Macro。均值相对单图mAP {delta['mAP']:+.6f}、mAUC {delta['mAUC']:+.6f}、mS2 {delta['mS2']:+.6f}、F1 {delta['F1']:+.6f}、Accuracy {delta['accuracy']:+.6f}个百分点；纠正3例、新增1例错误，净增2例。

四类召回单图为100/80/85/73.684211%，均值与ABMIL为100/80/85/84.210526%。PCV召回总数保持17/20，但5684纠正与4713新增错误相互抵消，不能解释成PCV逐样本无变化。wet从14/19到16/19。完整混淆矩阵、逐类AP/AUC/P/R/F1见`三组及分组完整指标.csv`和`逐类指标.csv`。

42条单图记录三组均37/42；37条多图记录为30/37→32/37→32/37。多图子集没有no_amd阳性，故完整四类mAP/mAUC/mS2标为`NA_MISSING_CLASS`；不把缺失类别当成零或编造正常类召回。其余固定四类Macro和逐类指标显式标注口径。

ABMIL相对均值仅mAP {abdelta:+.6f}、mAUC +0.021186个百分点，79例预测类别完全相同，新增纠错0、新增错误0。已完成147步的验证多图权重最大偏离均匀值约0.003481；本轮没有再训练、重新挑点或调整初始化。因此当前没有足够实际增益支持继续投入ABMIL；也不能据此断言所有注意力池化都无效。

## 3. 冗余、相似性与信息差异

训练442个特征对cos范围0.318961–1.000000，中位0.779441，均值0.759679；验证81对范围0.522484–0.916420，中位0.760996，均值0.748901。全部293条多图记录都有不完全相同的CLS。分K及真实类别的分布见`相似度分组描述.csv`；同一记录多个特征对相关，442/81不是独立病例数。

完整重复图像、重复特征、高cos非重复已分开：此前文件字节/解码像素哈希发现**两组训练图像重复**，一组跨两个训练记录，另一组在4742-l同一K=3记录中（3张仅2个不同图像），该bag有1对逐值重复CLS。验证集没有bag内重复图像或重复CLS，也无已知train/val完全相同图像。跨记录相同图像仍可因固定的CFP/INT上下文而有不同CLS；不据此推断患者关系。

本轮使用此前实际图像哈希清单，不声称重新读取全部1776张图；新前向只读取正式val原单图输入，详细路径见`actual_read_files.json`。描述性表另列cos≥0.90且非完全重复的对数：训练19对、验证1对。0.90仅为显式的描述分箱，不用于移除、选权、训练或判断某图有害；连续值全部保留。

按**记录平均cos**，3条纠正记录为0.634590、0.668846、0.764634；1条新增错误为0.820529。29条始终正确的多图记录范围0.595603–0.895728，4条始终错误范围0.636233–0.830277。分布明显重叠，仅3/1条变化案例不足以建立稳定规律。多图val为dry12、PCV12、wet13、no_amd0；K与类别构成也不相同，不能把K/平均cos与准确率的描述性关系解释成因果。

这些结果支持“存在可观察的实例表示差异，并且额外OCT改变部分有效类别证据”；**不证明差异一定是病灶、不证明高相似必然无用、不证明低相似必然有用，也不证明冗余是均值错误的根因。**

## 4. 92次逐图移除：完整结果

37条多OCT记录全部完成，共92次干预。每次只移除1个实例，未拟合子集、权重或阈值。6次干预改变类别，涉及6条记录：2次把均值错误改对，3次使均值正确变错，1次错误类转为另一错误类。其余86次类别不变，但概率可以变化。92次不是92个独立样本，也没有将按真标签挑出的最佳删图结果汇总成一个候选模型成绩。

{changed}

`逐图移除贡献明细.csv`逐行保存完整ID、移除完整路径、保留路径组、四类logits/Softmax、真类得分、最强错误类、logit/prob边际及变化量，并与原单图/均值/ABMIL对照。最强竞争类别按每次输出独立重算，负边际意味着真类低于至少一个错误类。只有实际完成的92行，未填估算值。

### 四条预指定案例

{focus}

- **5141-l、5342-r**：K=2，第二阶段仅保留001时分别给wet概率0.8592、0.9342；第二阶段仅保留000时仍错为PCV，与原单图逐值相同。上述第一阶段都固定000。均值把两张不同方向的模型证据折中后改对。它们支持“额外视图有用”，但不是“两张单独都错、组合才对”的严格协同证明，也可能是原首图选择欠佳。
- **5684**：原000单张错；完整均值正确。移除任何一张后剩余两张仍判PCV，真类概率0.5958–0.7783。说明该例纠正并非只靠一张不可替代图像；本轮未额外对每张单独输入，不能断言三张都单独足够或存在唯一关键病灶。
- **4713-l**：000单张PCV概率0.6445且正确，001单张PCV概率0.2433且错；完整均值PCV概率0.4319而错为wet。移除001恢复正确；移除000则错误更强。可直接确认该上下文中两个实例的类别证据冲突，**不能据此称001为无效图像或患者层面的有害信息**。它们不完全重复，cos0.8205也在大量正确记录的区间内，不能据此证明去冗余能解决它。

此外4699-r移除000后PCV真类概率增加0.4870且纠正，XH1370539-r移除000后wet真类概率下降0.5943且变错，5791-l仍未判成dry。它们进一步说明移除方向存在取舍，不能用少数有利案例论证一个通用删图策略。

## 5. 方法来源和创新重叠

详见`literature_method_audit.md`。MM-MIL已在[原文式(4)–(7)](https://arxiv.org/html/2109.12307v1)研究CFP/OCT实例注意力；LAF的[原文](https://www.nature.com/articles/s41598-026-64770-8_reference.pdf)与[作者代码](https://github.com/DSAIL-SKKU/Lesion-Attentive-Fusion)已有切片打分Softmax加权。故“多OCT改成注意力”本身不能直接作为独立新机制。

AGDR-MIL的[作者代码](https://github.com/shuiguoc/AGDR-MIL)确有分级、相似度引导及低组遮蔽，但面向WSI，当前小K含单图还存在归一化/空组等适配问题；出版社完整方法公式不可访问，标为未完整核实。UD-MIL的[原出版条目](https://ieeexplore.ieee.org/document/9050843/)支持不确定性训练＋RNN方向，但全文公式和作者代码未取得，不虚构为已验证模块。

## 6. 六个决策问题的明确回答

1. **多OCT聚合有效的进一步证据：有，限于该冻结模型与重复使用的开发集。** 输入/接口完全复现，额外视图的类别证据能解释两条wet纠正和一条PCV纠正，整体净2例；并非独立泛化或真实病灶证明。
2. **均值有可重复的冗余处理缺陷：尚无充分证据。** 验证无重复图像/CLS，相似度与错误重叠；一个新增错误表现为方向冲突，不等同冗余。训练有真实重复只构成数据质量线索，不能自动迁移为验证错误解释。
3. **哪些案例解释了：** 四个预指定案例的局部计算响应都已量化；能解释“哪个实例移除改变模型证据”。没有解释真实病灶、噪声、患者关系或为什么训练学到该边界；578?等未读取新病例或图像的临床归因一律UNKNOWN。5791-l即使移除也仍错，说明并非所有错误都能用单张敏感性解决。
4. **ABMIL继续投入：不推荐当前路线追加预算。** 147步只得到微小排序差、无新纠错。这个判断仅针对已试固定设置。
5. **去冗余/跨模态/不确定性：本轮均不建议进入新模块训练。** B缺少稳定冗余—错误关联且原方法不直接兼容小K；C尚无经证实的跨模态对齐相似空间、实例级CFP引导可靠性或未开发记录上的稳定关联，CFP CLS本身已受原OCT INT影响，直接余弦不是独立可靠性；D缺少实例质量/可靠性与校准不确定性证据，最大Softmax不能替代。
6. **证据不足是否停止：是。** 保留均值池化作为当前工程候选，停止本轮新模块开发。它是启用原框架未实际使用的多图信息的有效适配观察，不能仅凭此宣称提出全新MIL机制。下一步如要重新考虑结构，先取得未参与当前反复开发的评价记录/可信患者关系，及独立的实例质量或病灶证据；不得用本次标签挑视图、训练新规则或承诺涨点。

## 7. 缺口、NOT_RUN与冻结证据

- `NOT_RUN`：新ABMIL训练、去冗余/跨模态/不确定性模块、Test、参数/阈值搜索、按真标签择优子集模型。
- `NOT_RUN`：新的训练集ABMIL logits（历史只保存注意力权重及val logits）；不冒充已评估训练预测改善。
- `NOT_RUN`：患者、眼别、就诊关联与病灶定位；没有可靠官方映射/病灶标注，未凭文件名推断。
- `NOT_VERIFIED`：AGDR完整原文公式/勘误、UD完整公式/作者实现、MM-MIL精确作者原始实现；LAF原文通过网页工具核实，PDF本地留存失败。
- 原1522个状态张量前后总哈希均`{done['state_SHA256_before']}`；参数/缓冲区不变、全部grad=None、全部eval；检查点与源文件哈希复核不变。CPU独立复核所有输出对齐、Softmax、边际、92个(i,j)集合和K=2剩原首图的逐值恒等。
- 单一探索种子/有限样本不支持均值SD、显著性、患者级独立泛化或论文创新性强断言。没有将92次相关干预当作扩大病例数，也没有把微小mAP变化等同新增纠错。

全部新产物仅在本独立目录，服务器诊断进程正常退出、exit=0；服务器保持开启。本轮到此停止。
'''.replace('578?等未读取新病例或图像的临床归因一律UNKNOWN。','未读取新病例或开展病灶核验，临床归因一律UNKNOWN。'))
md('模块候选比较与停止条件.md','''# 模块候选比较与停止条件

| 方向 | 实际支持 | 关键反证/缺口 | 决策 |
|---|---|---|---|
| A 保留均值 | 冻结全接口复现，67→69/79；3纠正1新增；多图32/37 | 开发集反复使用，患者关系未核实，不能证明新颖性 | 当前优先候选，不新增训练 |
| 继续ABMIL | mAP较均值+0.018769pp | 同79例类别完全相同，权重近均匀，未新增纠错 | 停止追加投入；不外推所有注意力均无效 |
| B 去冗余/AGDR思想 | 训练一条bag有重复；存在视图贡献差异 | 验证无完全重复，cos与错误区间重叠；小K分级/遮蔽不直接兼容；原文完整公式未核实 | 不进入实现/训练 |
| C 跨模态引导/MM-MIL思想 | CFP/OCT融合已有成熟方法先例 | 当前缺少可信实例可靠性关联、对齐空间及独立验证；与已发表机制高度重叠 | 不进入实现/训练 |
| D 不确定性/UD-MIL思想 | 文献提供可研究方向 | 本项目无校准可靠性/实例质量证据，UD完整公式代码未取得；Softmax置信度不等于可靠性 | 不进入实现/训练 |

当前具体问题应表述为“同一记录内的OCT产生不同、偶尔相互冲突的类别证据；原首图可能不是最有用的一张”，而不是已证实“高冗余导致错误”。LOO是有限输入扰动，不给出可部署选择规则。

恢复结构研究的最低证据：在未参与本轮筛查的记录上，预先固定的分析重复发现某一种可观测实例关系与错误有关；获得能检验该关系的质量/病灶或可靠性依据；明确与MM-MIL/LAF等的差异；明确患者独立性的证据边界。缺少这些条件时不以当前79例拟合规则，不再扫描视图子集、cos阈值或融合权重。

本报告不是下一项训练授权。用户审阅前保持停止，不启动任务。
''')
webnotes=[dict(method='MM-MIL',url='https://arxiv.org/html/2109.12307v1',verified='Original sections3.1-3.2 equations4-7',code='UNKNOWN exact author implementation'),dict(method='LAF',url='https://www.nature.com/articles/s41598-026-64770-8_reference.pdf',verified='Web PDF parser original pages8-9 formula and page18 repository link',local_PDF='NOT_FETCHED; failure retained'),dict(method='AGDR',url='https://www.sciencedirect.com/science/article/pii/S1746809426001801',verified='Author repository implementation and README; publisher returned403',full_formula='NOT_VERIFIED'),dict(method='UD-MIL',url='https://ieeexplore.ieee.org/document/9050843/',verified='Original publisher abstract and author institution record',full_formula_and_code='NOT_VERIFIED')]
js('literature_sources/web_primary_verification_notes.json',webnotes)
md('执行日志.md',f'''# 执行日志

任务目录：`{T.as_posix()}`。所有写入仅本新任务目录及服务器同名新目录，创建时检查不存在。主智能体串行执行，未调用子智能体。

1. 读取已知权威目录中的协议、源码、布局一致缓存、ABMIL回执；核对其SHA256，不重扫项目/原图目录。正式train/val anno仅各读取指定文件。
2. 本地对新`frozen_loo_probe.py`、`run_once.py`进行AST检查，无backward、step、train调用；按信源→逻辑→未证实信息顺序保存`launch_review.json`。32个输入SHA固定在`protocol.json`。
3. 已授权隐藏认证桥接保持RejectPolicy，连接40877；复用会话，无凭据写入任务文件。运行前GPU无计算进程。SFTP逐文件SHA验证上传新脚本/协议。
4. 实际远程启动命令：`nohup /root/autodl-tmp/ei_reproduction_20261017/venv/bin/python -u /root/autodl-tmp/ei_reproduction_20261017/code/reproduction/ei_oct_redundancy_complementarity_audit_20261025/run_once.py > <同目录>/launcher.log 2>&1 < /dev/null &`。launcher仅有限冻结前向普通脚本，不是训练任务或智能体。
5. 诊断开始{begin}，全部79例A/B逐值复现后才计算92次LOO；完成{end}，退出码0。pid4802已从/proc消失，末次GPU显存1MiB，无新GPU任务。未关机/重启。
6. 下载本新目录NPZ/JSON/log小文件，全部与新服务器`server_result_SHA256.json`匹配；没有下载大模型或图像。
7. 本地实际命令：`D:/python/python.exe -X utf8 reproduction/ei_oct_redundancy_complementarity_audit_20261025/analyze_cached_evidence.py`。读689条记录、523对特征、79条val三组预测、92条LOO；产生完整CSV与数值摘要。
8. 文献读取：`D:/python/python.exe -X utf8 reproduction/ei_oct_redundancy_complementarity_audit_20261025/fetch_literature.py`；具体请求URL、UTC时间、下载SHA/失败见`literature_sources/retrieval_manifest.json`及`LAF_PDF_retrieval.json`。仅保存所列公开文档/源码，未执行它们、未下载数据/外部Test清单。网页工具另核查MM-MIL原文与LAF接受稿方法段，UD出版摘要及作者机构记录；缺失全文/代码显式标注。
9. 报告生成命令：`D:/python/python.exe -X utf8 reproduction/ei_oct_redundancy_complementarity_audit_20261025/build_reports.py`。独立终审见`完成状态与自审.json`，完整新产物SHA见`SHA256SUMS.txt`。

本地显式输入清单在`local_actual_read_files_SHA256.json`；服务器显式输入和原始val读取路径在`actual_read_files.json`。Python解释器/库和导入器自动读取的二进制依赖未逐文件列出，不能将该清单称为全操作系统文件访问追踪。没有任何Test记录/标签/特征/预测的读取。
''')
inputs=[]
for path,h in read(T/'local_actual_read_files_SHA256.json').items():inputs.append(dict(path=path,SHA256=h,scope='local_actual_read',evidence='current byte hash'))
for rel,h in protocol['input_SHA256'].items():
 rp='/root/autodl-tmp/ei_reproduction_20261017/code/'+rel
 if not any(q['path']==rp for q in inputs):inputs.append(dict(path=rp,SHA256=h,scope='server_actual_read',evidence='pinned protocol; before/after verified by completed receipt'))
inputs.append(dict(path=read(T/'remote_inputs/baseline_msra_reference.json')['checkpoint'],SHA256=protocol['checkpoint_SHA256'],scope='server_selected_checkpoint',evidence='current before/after byte hash; not downloaded'))
for p in (T/'literature_sources').iterdir():
 if p.is_file():inputs.append(dict(path=str(p),SHA256=sha(p),scope='literature_document_or_receipt',evidence='current local byte hash; foreign source never executed'))
wc('输入文件SHA256.csv',inputs)
print(json.dumps(dict(report=str(T/'EI多OCT冗余与互补性审计报告.md'),inputs=len(inputs),decision='retain mean; no new module; stop'),ensure_ascii=False))
