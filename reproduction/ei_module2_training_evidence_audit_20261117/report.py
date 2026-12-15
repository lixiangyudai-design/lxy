from pathlib import Path
import json,csv,hashlib,numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(n):return json.loads((P/n).read_text(encoding='utf-8-sig'))
def write(n,v):
    with (P/n).open('x',encoding='utf-8') as f:f.write(v)
stat=read('统计核验.json');done=read('completed.json');protocol=read('protocol.json')
for rel,h in protocol['inputs_SHA256'].items():assert sha(ROOT/rel)==h,rel
for file,h in done['outputs_SHA256'].items():assert sha(P/file)==h,file
with (P/'唯一记录汇总.csv').open(encoding='utf-8-sig') as f:rr=list(csv.DictReader(f))
for split,n in [('train',488),('dev',122)]:
    for state in ['initial','M200']:assert len([r for r in rr if r['split']==split and r['state']==state])==n
train=set(r['record_id'] for r in rr if r['split']=='train');dev=set(r['record_id'] for r in rr if r['split']=='dev');assert not(train&dev)
report=f'''## Material Passport

- 任务：已有训练与开发缓存的类别证据及可靠性反例覆盖审计。
- Verification Status: VERIFIED（原CUDA BF16冻结读出分数复现及唯一记录汇总）；非独立泛化验证。
- 无编码器前向、训练、反向或Test；只在已保存CLS上运行冻结分类头和路由。

# 模块二训练侧与开发侧证据覆盖报告

## 1. 核心结论

当前不能直接在现有训练内缓存上继续训练一个可靠性或冲突门控。**本缓存中的错误反例几乎缺失，而开发侧残错明显更多。** 这是数据支持范围的限制，不是证明任何可靠性方法都不可能有效，也不是说多图适配没有取得本轮分类收益。

## 2. 实际读取与计算

复用固定200步对照的`paired_training_features.npz`：200批×8=1600次增强呈现，覆盖正式488条拟合记录；全部来自上游已经拟合过的记录，是训练内特征，不是OOF。另用既有122开发记录缓存，未访问原图、Test或79例。

保持每批8及逐候选slot原布局，用初始和M200两个冻结读出状态运行原CUDA BF16分类头与路由。初始1600条单图/均值融合输出逐值复现原缓存；开发初始单图/均值及194张逐图OCT分数逐值复现；开发M200也逐值复现固定端点。全部源文件及权重哈希未变。耗时{done['seconds']:.3f}秒。

本轮没有再次运行EI视觉编码器、INT，没有创建优化器或计算梯度。真实训练200步早已完成，本轮只读取其既有权重。

## 3. 错误反例数量

| 数据与状态 | 实际计数单位 | 融合错误 | 有至少一次错误的唯一记录 |
|---|---|---:|---:|
| 训练缓存，初始均值 | 1600次增强呈现，488条唯一记录 | 1次 | 1条 |
| 训练缓存，M200均值 | 同一1600次增强呈现 | 0次 | 0条 |
| 开发缓存，初始均值 | 122条记录各一次 | 22条 | 22条 |
| 开发缓存，M200均值 | 同一122条记录 | 19条 | 19条 |

训练重复次数不同，因此同时交付每条唯一记录的平均错误频率。初始等记录权重平均错误频率为0.102459%，M200为0；不把1600称为1600个病例，不将重复行当作新增独立样本。dry训练只有15条唯一记录，共被呈现395次，未出现融合错误；开发dry只有4条，M200仍错1条。

这些是固定初始/最终读出在缓存流上的事后重放，**不是每个历史优化步当时模型的错误轨迹**。不能将它写成整段训练始终只错1次。

训练输入是随机增强和原随机第一阶段anchor，开发输入是确定性预处理/排序首张anchor，两者并非完全同分布。因此差距不能全部、唯一归因于过拟合；上游已见/未见、样本难度、增强及类别多样性均可能参与。当前直接证明的是这份可用训练缓存没有足够错误反例，不是完成因果归因。

## 4. 候选分歧不是稳定的错误标志

在多OCT记录上，初始训练流有6次候选argmax分歧，全部融合正确；M200训练流同样有6次分歧，也全部正确。两者可能来自不同记录/增强，不能按数量相同认定逐例相同。

开发初始55条多OCT中，12条有分歧，其中错6、对6；M200则6条有分歧，其中错1、对5。M200其余49条候选类别一致的多OCT记录中，仍有11条融合错误。

所以：

- 分歧可能伴随有用互补，也可能伴随错误；不能规定“有冲突就降权”。
- 没有分歧不保证可靠；一致支持同一错误类别仍会失败。
- M200有分歧且正确的5例，融合最大概率中位数约0.5315；有分歧但错误的1例约0.8116。仅拿较大的最大Softmax作为可靠性，不足以保证这类记录选对。

无分歧但错误的多OCT记录最大置信度可达0.999902，中位数约0.964987，与正确记录存在高置信区间重叠。本轮只列分布，没有选择任何置信阈值、拟合检测器或定义“低于某阈值才纠错”的规则。

## 5. 多数残错不在“挑一张当前已经判对的OCT”覆盖范围内

开发M200的19例融合错误中，只有1例至少有一张OCT由当前OCT分类头单独判为真类，其余18例所有候选的top1都不是真类。19例中11例的CFP和聚合OCT共同支持同一个错误类别。

这说明仅从当前候选top1中择优，或仅重分配当前两个模态的非负全局权重，不能覆盖大部分残错。它不证明CLS没有任何可用信息：真类可能仍体现在非最大分数、其他特征维度或未测表征中。本轮没有训练新读出验证这些可能性，也不能用真实标签挑候选后报告“可达到的准确率”。

先前两例相对原EI新增错误，也不能仅凭开发集标签设计特殊回退；这会直接利用开发标签形成规则。

## 6. 对后续工作的明确影响

**停止在这份训练内缓存上新增正确性监督、可靠性门控或选图头。** M200训练呈现没有错误，正确性0/1监督只有正确一侧，无法据此检验“识别错误并保护正确”的能力。初始也只有一条错误记录，仍不足以支撑一个可靠的错误修正学习问题。

如果研究目标继续是判断何时值得修正，需要先取得来自整个上游链路训练外的反例，例如完整排除相应记录的交叉拟合预测，或在整个分支训练前预留的校准记录。只重训末端小头、冻结已经见过留出记录的编码器，不满足这个要求；当前122开发记录也不能直接拿来拟合。

本轮不自动启动交叉验证、增加训练预算、改变划分或索取新数据。如果暂时没有取得可信训练外反例的资源，建议停止可靠性修正模块开发，保留现有103/122的探索性分类收益及未通过mAP保护的事实，不将其升级为已验证独立创新。

## 7. 交付与解释自审

全部3444行呈现级结果、1220行唯一记录状态汇总、逐类支持、分歧与错误关系、全部实际错误均保存；原始四份分数数组和哈希可独立复算。

11项解释检查：按来源/状态分组避免混合（辛普森）；不推断病灶患者机制（生态）；披露开发复用（选择）；不筛正确例构造规则（碰撞）；披露类别与重复（基础率）；不承诺旧高分（均值回归）；保留全部呈现（幸存者）；无搜索（多重探索）；固定两权重端点（自由度）；不认定唯一根因（因果）；不由错误反推标注或图像有害（反向因果）。患者映射仍UNKNOWN，不宣称统计显著或临床有效。

本轮到此停止。
'''
write('训练反例与候选冲突证据报告.md',report)
inputrows=[dict(path=str(ROOT/rel),SHA256=h) for rel,h in protocol['inputs_SHA256'].items()]
with (P/'输入SHA256.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,list(inputrows[0]));w.writeheader();w.writerows(inputrows)
write('执行与完成状态.json',json.dumps(dict(state='COMPLETE_STOPPED',encoder_forward_calls=0,readout_forward='frozen CUDA BF16 only',training_updates=0,backward_calls=0,Test=False,dev79=False,model_weights_unchanged=True,record_overlap_train_dev=0,patient_independence='UNKNOWN',no_rule_fitted=True,confidence_threshold='NOT_SELECTED',next_gate='reliable upstream-excluded calibration/error examples required before reliability training',no_automatic_followup=True),ensure_ascii=False,indent=2))
files=sorted(p for p in P.iterdir() if p.is_file() and p.name!='SHA256SUMS.txt');write('SHA256SUMS.txt','\n'.join(f'{sha(p)}  {p.name}' for p in files)+'\n')
print('REPORT_COMPLETE')
