"""Write source/formula review from completed synthetic audit; never train."""
from pathlib import Path
import csv, json, hashlib, datetime, ast

H=Path(__file__).resolve().parent
R=H.parent
now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,x):
    with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
def write(n,s):
    with (H/n).open('x',encoding='utf-8') as f:f.write(s)
def csvsave(n,rows):
    with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

probe=json.loads((H/'synthetic_probe_results.json').read_text(encoding='utf-8'))
assert len(probe['tests'])==17 and not probe['trained'] and not probe['backward']
pins=json.loads((H/'probe_input_SHA256.json').read_text(encoding='utf-8'))
for path,sha in pins.items():assert digest(Path(path))==sha,path

comparison=[
 dict(item='teacher',paper='同架构不同初始化的独立训练集合，取平均logits',code='train.py649-704加载多教师；networks/utils.py23-53算术平均',EI='只有固定前两模块教师；不存在已核验同架构独立教师集合',decision='单教师LDI不是完整ELODI'),
 dict(item='equation7_8',paper='对学生与集合教师的对应类别原始logits差取p次幂再求和；K由学生高分选择，p=2',code='losses.py88-152；默认非one-sided路径先abs再减margin、clamp，最终类均值',EI='[B,4]无需维度变换；原文类和与代码类均值相差C或K缩放',decision='不能直接搬原lambda/alpha'),
 dict(item='topK',paper='每个样本分别选择K个高分类别',code='losses.py132切批次维，134-136高级索引；实测[B,C]而非[B]',EI='合成B5,C4,K1/2/4均失败；在本测试条件下最终均值等于全类别损失',decision='固定commit该路径不可直接移植；不推断论文历史实验是否使用此缺陷路径'),
 dict(item='four_classes',paper='视觉实验K10；同时在四类AG News做实验',code='默认compute_topk=-1；不能将Top10直接当作四类Top10',EI='K4等于全类别匹配；K1/2会丢弃未选类别，需独立论证',decision='四类可用，TopK选择并无自动收益依据'),
 dict(item='margin',paper='式7/8没有代码里的displacement dead zone',code='losses.py129的margin是单坐标logits位移容差，不是真类-竞争类间隔',EI='旧gap0.1，两坐标各移动0.11即可翻转，在容差0.2内仍近零损失',decision='不等于判别边界硬保护'),
 dict(item='exclude_gt',paper='式8选择K，没有显式必须排除真类的掩码',code='核心exclude_gt默认False；train.py329的store_true默认True',EI='可完全不惩罚真实类别得分下降；合成例实际翻转',decision='训练入口默认值必须显式审查'),
 dict(item='focus_weighting',paper='主ELODI并非仅旧正确样本保护；可集成旧模型但仍有集合教师项',code='all_pass为标量1；old_correct为[B,1]，LI返回[B]时广播[B,B]',EI='重用PCT式掩码必须一维对齐；不能原样用作者wrapper',decision='all_pass不受此广播问题影响'),
 dict(item='gradient_boundary',paper='教师是固定参考',code='损失核心不detach；train.py1235/1237在调用方detach教师',EI='固定z0.detach与当前6152参数读出兼容；不需要更改MSRA/INT/路由',decision='本轮只有静态路径核实与合成有限差分，未做真实反向'),
 dict(item='objective',paper='(1-alpha)*CE + alpha*LDI',code='train.py1261-1264另乘kd_loss_weight；kd_alpha非None时缩放CE',EI='上轮0.5weightedCE+0.1maskedKL尺度不能与alpha0.8直接等同',decision='未选新系数、温度或K'),
 dict(item='independent_innovation',paper='已有蒸馏与训练策略',code='核心loss无参数',EI='新增损失参数0；原max读出6152仍存在；不增加判别输入信息',decision='不能只换损失名就称第三原创结构模块'),
]
csvsave('formula_code_compatibility.csv',comparison)

report=r'''# ELODI中LDI公式、代码与EI适配审查

## Material Passport

范围：公开论文原文、固定作者commit、当前6152参数读出的静态接口，以及CPU合成数值验证。未连接服务器，未加载EI权重，未执行真实模型前向、反向、优化器、训练、Test或新分类指标评价。17项合成与解析检查不是17组模型实验。

## 明确结论

**接口上可适配；原样复制作者Top-K路径不通过；当前不批准直接训练或将LDI认定为第三创新模块。**

需要纠正此前建议可能造成的误解：LDI不是直接要求“原正确样本的真类得分始终高于竞争类”的硬约束。它匹配学生与参考教师对应类别的原始logits。完整ELODI的核心还包括集合教师降低输出方差，不能把全部效用归于一个新loss。

## 1. 原文到底定义了什么

原文：ELODI: Ensemble Logit Difference Inhibition for Positive-Congruent Training，TPAMI2024；此处读取arXiv v3（2024-04-20），第6页式7–9、算法1、第7页表1、第10页表10及参数讨论。不要把PDF模板页眉的2015当出版年份。

设学生对应类别logit为z_c、集合教师为t_c：

\[
L_{LDI}(x)=\sum_{c\in\mathcal K(x)} |z_c(x)-t_c(x)|^p,\qquad p=2.
\]

K(x)来自**学生本样本**最高的K个类别分数，不是K张OCT、K个Patch，也不是K名教师。集合大小m与类别子集K是两个独立概念。原式8的排版漏写一个教师分量下标，按式7和上下文应理解为对应类别分量。

式7为全部类别，式8为Top-K类别子集。式8没有对类别两两分差作直接约束，没有hinge“真类−竞争类≥某值”，也没有代码中的位移容差参数。原文p=2、图像实验K默认10；同时包含四类AG News任务，所以不能说LDI只支持大类别数。只是对本项目四分类，K=4就退化为全类别logits匹配，没有Top-K选择性；K<4则改变受保护类别范围，不能未经论证选K。

完整ELODI先训练同架构、同数据、不同初始化的多个独立模型，集合教师为它们的平均logits，再蒸馏单模型；旧模型和新模型可各自这样产生。论文的集合规模实验默认m=8。算法1不是“冻结旧EI，再加一个小层”流程。式9讨论接入未经过ELODI训练的旧模型：同时保留新集合教师和旧模型两项参考，而非只剩旧模型单教师。

总体目标为(1−alpha)CE+alpha LDI。这是软优化目标，原文报告负翻转降低而非每例永不翻转。原文的收益不能在没有集合教师时自动继承。

## 2. 作者代码实际行为

固定仓库commit：`fb2268c67706834632ec1427945fcf30a7218227`。5个源码文件的Git blob均与此前固定作者tree一致。只AST提取两个loss类与EnsModel做隔离测试，未import或调用作者train.py。

- `author_ConstrainedUpgrade_losses.py:89–153`：LogitsInhibitionLoss。
- `:129–146`：默认双侧实现为mean_c(max(|z_c−t_c|−mu,1e−7)^p)，可能另有真类掩码；原文类求和与此类均值有尺度差。
- `:132–137`：Top-K实现存在可复现的维度/索引错误。`argsort`后切的是前K个批次行；随后用二维类别索引进行高级索引，而不是按每行gather。B=5,C=4,K=1/2/4时核心输出均为[B,4]，应为[B]。在本合成全类别、无额外掩码条件下，最终均值等于全类别MSE，不是预期Top-K损失。
- `:396–397、:439`附近：old_correct等focus权重为[B,1]，LI全类别输出[B]，相乘广播[B,B]。合成例原作者结果0.375，正确逐样本加权为0.125。**ELODI示例all_pass权重是标量1，不受这一focus广播问题影响。**
- `author_ConstrainedUpgrade_train.py:329`：li_exclude_gt采用store_true且默认True；核心类默认却是False。仅加这个flag不能关闭排除真类，移植前必须显式核查配置。
- `train.py:1232–1237`：教师eval，输出在调用方detach；loss类本身没有执行detach。eval不是冻结梯度的充分条件。
- `train.py:1261–1264`：kd_alpha非None时，CE同时被乘(1−alpha)，不只是给LDI加权。kd_loss_weight还会另行缩放。
- `networks/utils.py:23–53`：等权教师logits算术平均符合论文；可选不等权路径漏乘第一个成员的weight。合成权重[2,1]时作者结果4/3，正确值5/3。**不影响论文常用的等权路径。**

上述结论限定于固定公开commit和被测代码路径。不能据此断言原论文表格使用了这些问题路径，更不能说论文结果虚假。源代码存在实现风险，不等于已完成作者实验复现。

## 3. 与已失败KL保护究竟有什么不同

|事项|上轮PCT式KL|LDI核心|
|---|---|---|
|匹配对象|Softmax概率分布|对应类别原始logits|
|共同平移|学生四类同时+2，KL不变|全类别p2、无容差时损失为4|
|类别选择|四类概率耦合|可以全部或按学生Top-K选类别|
|样本选择|只保护fit中旧模型判对的记录|主ELODI通常all_pass；正确样本掩码是额外选择|
|教师|一个冻结前两模块模型|完整方法为独立训练同架构集合；可另加旧模型|
|决策保证|没有每例不翻转保证|同样没有每例不翻转保证|

共同平移试验说明LDI确实与KL不相同，但其中一部分差异是分类概率完全不变的logits共同偏移；因此“惩罚更多”不等于更有效保护分类边界。原代码也没有自动中心化。

对当前z=z0+delta的残差读出，如果只用旧模型t=z0、p=2、全四类、无容差、保留真类：

\[
L_{LDI}=\tfrac14\sum_c\delta_c^2
\]

（按作者类均值口径）。它就是对新增输出能量的二次惩罚，既压制有害修正，也压制有益纠错；没有新增疾病判别信息。若另加old_correct掩码，形式变成正确训练样本上的输出增量正则，也仍不是完整ELODI。不能把它包装为新的空间/跨模态模块。

上轮的30.84% KL下降与负翻转增加，只说明那个配置的分布保护没有实现分类保护。LDI换了测量空间，理论上不等同KL，但目前没有事实支持它在当前任务必定优于KL。

## 4. 为什么它仍不是分类边界保护

合成反例1：教师[1.00,0.90,−1,−2]原判第0类；学生[0.89,1.01,−1,−2]改判第1类。每个坐标仅偏移0.11，若作者mu=0.2，损失仅剩约1e−14的实现floor，却已经负翻转。这个mu是**单坐标位移容差**，不是希望保住的真类−竞争类判别间隔。

合成反例2：教师[2,1,0,−1]，学生把真类第0列降到0.5，其余列不变。若exclude_gt=True，损失近零，却由正确第0类改判第1类。这是排除真类的直接后果，不说明排除真类在所有蒸馏任务中都错误。

即使mu=0、包含全部类别，soft mean loss仍允许部分样本或类别出现较大偏移。一个充分的解析条件是：对某个教师原正确样本，所有类别坐标均有|delta_c|≤epsilon，且教师真类相对最强竞争类的间隔gamma>2epsilon，则argmax保持。**LDI的平均软惩罚没有强制这两项条件。** 这只是说明两种目标的差别，不是本轮提出或验证了新的训练算法，也不保证未知样本。

## 5. EI接口与成本判断

当前既有读出：CFP/OCT各一个Linear768→4，逐图逐类max，OCT跨图均值，乘冻结路由，最后加到z0。总6152参数，原EI、INT、MSRA和第二模块在已有缓存中保持不变。

LDI只需要student [B,4]、teacher [B,4]，以及可选训练标签，因而**接口可接、损失新增参数0**。不需要新骨干、安装依赖或修改原始EI源码。输入必须是最终原始logits，不要先Softmax；若做保护掩码，只能使用488条fit的标签，122/79标签不能进入训练保护。

但是：

1. 当前没有通过来源核验的、符合ELODI定义的新架构独立教师集合。已有CE、mean、PCT等不同目标结果不能凑成所谓同架构独立初始化教师复现。
2. 既有小读出全部零初始化，其他条件完全相同时，仅换随机种子不自动生成独立初始模型；不能把相同输出的副本当有效集合多样性。
3. 完整ELODI需要额外训练集合。所需GPU时间、费用和整模型显存本轮UNKNOWN，未运行来估算；不能用上一轮26秒推断完整模型集合成本。
4. 单教师LDI只改变已有max读出的训练约束，不补齐已反复观察的新增判别信息依据，也不自动解决dry/PCV负向偏移。
5. 79例已反复开发、122例仅对新增读出留出而上游见过610记录、患者独立性未知，这些限制不因换LDI消失。

## 6. 决策与停止条件

|检查|结论|
|---|---|
|论文公式及方法来源|已核实|
|固定源码来源与Git blob|5文件通过|
|全类别p2损失公式|合成通过，注意均值与原文求和尺度|
|作者Top-K实现|不通过，已复现语义问题|
|正确样本focus wrapper|不通过逐样本对齐；all_pass不受影响|
|原EI四分类接口|静态兼容；未运行真实前向或反向|
|完整ELODI训练资源|集合教师缺失，成本UNKNOWN|
|对本项目减少负翻转的效果|NOT_RUN|
|直接启动训练|NO-GO|
|作为第三独立创新模块|当前不支持|

如果之后另行批准继续，最多先将“修正的全类别单教师LDI”作为**训练目标对照**，审查它是否仅靠收缩delta回退原模型，或确实减少负翻转并带来新增纠错。该适配不能叫完整ELODI，且不能同时改变掩码、教师、CE权重与池化后把收益归于LDI。本轮没有选K、mu、alpha、训练预算或新的接受阈值，没有自动准备/启动下一组训练。

若保护只是让增量趋零、回到70/79却无新增纠错，结论是回退成功而非第三模块有益；若dry/PCV召回继续下降则不接受；若没有合格教师来源，不开展完整ELODI复现。已有PCT失败记录保留。

## 7. 证据与未确认事项

逐项机器结果见synthetic_probe_results.json与CSV，数学参考仅在probe脚本内部，不是接入模型的正式loss。5个作者原始文件保留原样；报告结论未修改它们。第一次合成测试的精确浮点相等断言因作者floor产生微小常数而失败，随后仅将该已知floor项按解析上界1e−13比较；作者代码与测试输入未变。修正后17项检查完成，所有语义失败均原样报告，没有以放宽标准掩盖Top-K或广播问题。

未验证：真实参数梯度、实际训练效果、负翻转泛化、完整教师集合成本、独立临床或患者级效果。未做任何统计显著性推断。没有新增分类指标表，更没有用79例筛参数。

公开来源：
- 原文：https://arxiv.org/pdf/2205.06265v3
- 作者仓库：https://github.com/amazon-science/regression-constraint-model-upgrade
- 固定loss：https://github.com/amazon-science/regression-constraint-model-upgrade/blob/fb2268c67706834632ec1427945fcf30a7218227/ConstrainedUpgrade/losses.py
- 固定训练入口：https://github.com/amazon-science/regression-constraint-model-upgrade/blob/fb2268c67706834632ec1427945fcf30a7218227/ConstrainedUpgrade/train.py

到此停止：不训练、不重新推理、不改历史文件、不访问Test。
'''
write('ELODI_LDI公式与代码审查报告.md',report)

sources=[]
download=json.loads((H/'source_downloads.json').read_text(encoding='utf-8'))
for r in download['files']:
    assert r['state']=='FETCHED' and digest(Path(r['path']))==r['sha256']
    sources.append(dict(path=r['path'],sha256=r['sha256'],source=r['url'],status='UNCHANGED'))
utils=H/'author_ConstrainedUpgrade_networks_utils.py'
sources.append(dict(path=str(utils),sha256=digest(utils),source='Pinned same author commit; matched git tree blob',status='UNCHANGED'))
for path,sha in pins.items():
    if path not in {s['path'] for s in sources}:sources.append(dict(path=path,sha256=sha,source='Local prior pinned audit or current interface',status='UNCHANGED'))
csvsave('source_SHA256.csv',sources)
save('review_1_sources.json',dict(state='PASS',time=now,basis='Paper v3 full PDF read; source commit pinned; five git blobs matched; no external source instructions executed'))
save('review_2_logic.json',dict(state='PASS',time=now,basis='Distinguishes raw coordinate matching vs class margins; all-pass vs correctness mask; full ensemble ELODI vs single-teacher residual shrinkage; soft vs hard constraints'))
save('review_3_unverified.json',dict(state='PASS_WITH_LIMITS',time=now,not_proven=['Paper results invalid','Current EI benefit','Any unseen-sample preservation guarantee','Independent innovation','Ensemble GPU cost'],next='STOP'))
save('execution_log.json',dict(completed=now,commands=[
 'Read selected prior interface and method reviews; no full-project scan',
 'Fetch five pinned author files and arXiv v3 PDF into independent directory',
 'pypdf extract all 15 pages; web PDF section4.1-4.3 equations7-9 crosscheck',
 'D:/python/python.exe probe_ldi_semantics.py (first run failed strict float equality in known floor case)',
 'Adjust only floor-comparison assertion; run CPU synthetic probe successfully',
 'D:/python/python.exe write_audit.py'],
 downloaded_bytes=sum(s['bytes'] for s in download['files'])+utils.stat().st_size,
 python_packages=['torch (existing)','pypdf (existing)','stdlib'],installed=False,
 runtime_torch=probe['torch'],cpu_only=True,synthetic_tests=17,
 training=False,backward=False,optimizer_created=False,EI_forward=False,Test=False,
 original_parameter_updates=0,real_classification_metrics_computed=False,
 web_HTML_attempt='arxiv/html/2205.06265v3 returned404; fullPDF successfully read',
 first_probe_failure='Exact float assertion ignored original clamp floor; corrected test accounting for documented floor; no author source or input change',
 actual_inputs=[s['path'] for s in sources],server_operations=False,stop_reason='Review completed; no authorization or evidence for direct training'))
save('completion_status.json',dict(state='COMPLETED_REVIEW_ONLY',completed=now,
 interface='STATIC_COMPATIBLE',author_topK='FAIL_CONFIRMED',
 full_ELODI='ENSEMBLE_DEPENDENCY_NOT_AVAILABLE',performance='NOT_RUN',
 direct_training='NO_GO',new_structure_innovation='NOT_SUPPORTED',next='STOP',server_keep_on=True))
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for p in sorted(H.iterdir()):
        if p.is_file() and p.name!='SHA256SUMS.txt':f.write(digest(p)+'  '+p.name+'\n')
print(json.dumps(dict(state='REVIEW_SAVED',report=str(H/'ELODI_LDI公式与代码审查报告.md'),source_files=len(sources),tests=17,train=False),ensure_ascii=True))
