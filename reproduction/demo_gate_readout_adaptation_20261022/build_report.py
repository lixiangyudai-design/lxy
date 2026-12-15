import json,csv,hashlib,tarfile
from pathlib import Path
from datetime import datetime
P=Path(__file__).resolve().parent;D=P/'verified_download'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(head,rows):return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])+'\n'
r=read(P/'independent_verification.json');audit=read(P/'stage1_local_audit.json');done=read(D/'run/completed.json')
assert r['state']=='passed' and all(s['candidate'] is None for s in r['summary'].values())
metrics=list(csv.DictReader((P/'all_validation_metrics.csv').open(encoding='utf-8-sig')));cases=list(csv.DictReader((P/'per_sample_changes.csv').open(encoding='utf-8-sig')))
keys=['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'];out=[]
def add(t):out.append(t.strip()+'\n')
add('# 融合门控与分类读出适配：受控实验审计报告')
add('''## Material Passport

类型：二因素冻结特征受控筛选。执行者：当前主智能体串行，无子智能体。状态：EXECUTION VERIFIED，DEVELOPMENT SCREEN FAILED。日期：2026-10-23，北京时间。

**结果：D1、D2、D3均完整1470更新，无合格候选，按要求暂停。** D2存在局部改善，D1和D3的最高mAP点均是第0步；不能将后者解释为“没有任何分类变化”，也不能将D2局部改善称为超过EI＋MSRA。''')
add('## 1. 现有代码、检查点及真实数据流')
add('''审查了用户指定的五个实验目录：bimodal_interface、residual_bimodal、group_diagnostic、class_conditioned_fusion、metric_audit，实际.py、配置、日志和检查点库存SHA见stage1_local_audit.json。当前服务器原EI＋MSRA完整检查点、DeMo441、源脚本、train/val token缓存、原图输入SHA均与历史审计一致，见verified_download/audit/source_manifest.json；这些是当前文件重算，不是仅引用旧报告。

原EI＋MSRA checkpoint SHA：7f5acc62ba2a152b600c1a0c3513d041ba98f77b0b4fe9aeb515c9586ab38dc5。

DeMo441文件SHA：fba0351d5bde4084e15090ba0804192afbf936c773f521d7ba53d036c58bed8b；state张量SHA：5762629ea241248d6d1a05450be95ec7bf4e4643a89cb409519729ef1d02a7c0。

实际路径：EI＋MSRA最终CLS+patch tokens → DeMo.hdm（各模态LN/投影、query attention）→ CFP/OCT/Joint各[B,64] → atmoe：reduce.0=Linear192→64、reduce.1=QuickGELU、reduce.2=BN64 → gate_q与gate_k → qk缩放softmax[B,1,3] → 乘各专家输出[B,3,64] → 拼接[B,192] → bottleneck BN192 → 无偏置classifier Linear192→4 → logits。

原classifier已经随独立DeMo训练至441步，不是随机未适配分类器。适配只是继续更新既有参数。原残差EI+alpha×delta及上轮类别条件192维二次缩放均未调用；没有新增MultiEYE模块、残差、辅助损失或不平衡损失。''')
add('## 2. 数据分布、重复采样与患者独立性')
data=audit['data']['train']
add(table(['类别','唯一训练记录','平衡行数','采样倍数','额外重复行占比'],[[c,data['class_unique_records'][c],data['class_rows'][c],f'{data["class_sampling_multipliers"][c]:.4f}',f'{data["class_extra_repeat_fraction"][c]*100:.2f}%'] for c in ['no_amd','dry_amd','pcv','wet_amd']]))
add('''当前实际标注重新统计为610条唯一记录、1168平衡行；额外重复行558条，占47.77%。验证79条，四类20/20/20/19。dry的19条训练记录各重复约15至16次，重复不会增加独立病例多样性。这里是记录数量，不是经核实的患者数。

本地和服务器标注ID/标签均与缓存匹配；成对ID以及两个模态单图路径无训练/验证交叉。去除f-类别前缀及-l/-r眼别后的文件名代理也未发现交叉，但**没有可核实患者ID或重复检查映射，患者级独立性仍未知**。不能将图像不重叠称为患者无泄漏，也不能排除同患者换编号、重复检查等关系。

仅访问正式train/val标注、元数据和缓存；没有访问Test或改划分。验证错误只用于评价，不用于构造训练损失。少数类重复与PCV/wet混淆是不同证据，不能全部归因于dry样本少。未来若研究混淆感知损失，应基于训练内部独立/折外预测及可靠患者分组，不能直接用这79例错误设计损失。本轮未实现任何新损失或采样。''')
add('## 3. 统一缓存与初始化核验')
add('''复用现有610+79例token缓存，在冻结EI来源和eval的DeMo441上生成HDM groups、门控前expert输出、原gates、原fused、原scores。不是从最终192维逆推。缓存位于prepare/train_intermediates.npz及val_intermediates.npz，SHA列于prepare/cache_manifest.json。

HDM及expert保留原BF16值，numpy中保存FP32精确展开，重建时恢复BF16；原gates与fused为FP32。缓存HDM再调用原reduce/gate_q/gate_k计算路径，直接对门控前expert加权。D0/D1/D2/D3的第0步79×4 logits均逐值等于原441输出，最大差0、预测变化0；由同一确定Softmax计算所得概率也完全一致。

三组在真实训练样本上两步冒烟检查全部指定参数非零有限梯度，冻结参数及所有BN统计/计数器哈希不变。Adaptation.train()将整个demo保持eval，BN affine允许指定参数求导；eval不等于禁用梯度。冒烟状态未复用，正式三组均重新从原441独立初始化。初始化日志和实际参数名/数量见prepare/passed.json、run/*/initialization.json。''')
add(table(['条件','允许更新','参数数'],[['D0','不更新',0],['D1','bottleneck.weight、classifier.weight',960],['D2','reduce.0.weight/bias、gate_q.weight、gate_k.weight',20544],['D3','D1＋D2并集',21504]]))
add('## 4. 预先固定协议、学习率与筛选规则')
add('''D0零更新；D1/D2/D3各1470更新，seed0、batch8、SGD momentum0.9/weight_decay0.0001。沿用历史峰值LR0.01，147步warmup，cosine至1e-6；三个实验相同LR，不设事后独立参数组或搜索。真实冒烟梯度范数：BN0.0397、classifier0.6081、reduce.0.weight0.5518、gate_q0.3572、gate_k0.3488，均有限，第二次反向稳定。LR依据是历史协议加真实训练梯度量级，不是本轮验证搜索。

三组使用完全相同的1168行平衡索引顺序，1470步索引、标签、LR逐项核对一致，并独立按seed0重建。无新增增强，仅原四类CE。所有BN运行均值、方差、计数器冻结；reduce BN参数冻结；bottleneck.bias冻结。

候选必须同时：≥69/79正确、mS2≥89.2649%、dry召回≥80%、PCV召回≥80%。第5条保守落地为no_amd召回仍100%、wet召回不低于14/19，另报告每类全部指标及新增错误。达标点中按未舍入Softmax mAP选、并列较早。独立保留最高mAP只作诊断，不混为合格候选。三组均连原前四条都未通过，没有因额外类别保护而漏掉合格点。

protocol.json、D1/D2/D3_config.json、formal_launch_review.json在训练前固定；源码/配置SHA及缓存SHA列于审计。所有结果均为重复使用79例验证集的开发筛选，不代表显著性。''')
add('## 5. 指标口径及检查点结果')
add('''统一使用原single_label_metrics.py：Softmax按类AP/OVR-AUC再宏平均；P/R/F1为Macro；类别为logits.argmax；mS2为各类敏感性与特异性的调和均值再宏平均。以下为百分数，不与旧raw-logits排序指标混比。同一行所有指标来自同一检查点。''')
selected=[['EI＋MSRA','历史参考',r['controls']['EI_MSRA']]]
for a,s in r['summary'].items():selected.append([a,'最高mAP '+str(s['best_mAP']['iteration'])+'步',s['best_mAP']])
for a in ['D1','D2','D3']:selected.append([a,'1470终点',r['summary'][a]['final']])
add(table(['实验','选点','mAP','mAUC','mS2','Macro P','Macro R','Macro F1','Accuracy'],[[a,sel]+[f'{m[k]*100:.4f}' for k in keys] for a,sel,m in selected]))
add('''D1和D3的最高mAP都为未更新第0步；这代表所有已更新时点均未提升其排序指标，不等于所有预测均未改变。D2最高mAP为735步，纠正7个原DeMo错误、无新增DeMo错误，58→65正确；相对EI纠正5例但新增7例错误，仍低于EI67正确，更未达到69正确。''')
add('全部时点：')
add(table(['实验','步数','mAP','mAUC','mS2','P','R','F1','正确数','trainCE区间','valCE','合格'],[[x['arm'],x['iteration']]+[f'{float(x[k])*100:.4f}' for k in keys[:6]]+[round(float(x['accuracy'])*79),x['train_CE_interval'],f'{float(x["val_CE"]):.6f}',x['eligible']] for x in metrics]))
add('## 6. 混淆矩阵、类别指标与纠错代价')
for a,sel,m in selected:
 step=r['summary'][a]['best_mAP']['iteration'] if a in r['summary'] and sel.startswith('最高') else 1470
 mm=m if a=='EI＋MSRA' else r['all_metrics'][a][str(step)]
 add('### '+a+' '+sel)
 add(table(['真实/预测','no_amd','dry','PCV','wet'],[[c]+row for c,row in zip(['no_amd','dry','PCV','wet'],mm['confusion_matrix'])]))
 add('召回：'+'/'.join(f'{v*100:.2f}%' for v in mm['recall'])+'。')
add(table(['实验','步数','纠正DeMo','新增错DeMo','纠正EI','新增错EI','dry→wet','PCV→wet'],[[x['arm'],x['iteration']]+[x[k] for k in ['fix_DeMo','harm_DeMo','fix_EI','harm_EI','dry_to_wet','PCV_to_wet']] for x in metrics]))
add('''完整34个验证点×79=2686行预测及四类概率、相对两种基线纠正/新增错见per_sample_changes.csv。每类Precision/Recall/F1/AP/AUC在per_class_metrics.csv。全部混淆矩阵见confusion_matrices.json；任何纠正都同时报告对原正确样本的损害。没有把不同点的最佳指标拼成一行。''')
add('## 7. 二因素对照的解释')
add('''完整同一步对照 D1−D0、D2−D0、D3−D1、D3−D2 以百分点列于matched_step_contrasts.csv，D0为固定零更新参照。下面终点对照只是描述，不能替代全部时点和预定选点：''')
contrasts=list(csv.DictReader((P/'matched_step_contrasts.csv').open(encoding='utf-8-sig')))
add(table(['同1470步对照','mAP差','mAUC差','mS2差','P差','R差','F1差','Accuracy差'],[[x['contrast']]+[f'{float(x[k]):+.4f}' for k in keys] for x in contrasts if x['iteration']=='1470']))
add('''**观察事实：** D2在735步的mAP、mAUC、mS2及分类正确数均超过D0，但PCV召回仍低、无达标点。D1和D3更新后可以纠正部分分类错误，但概率排序、验证损失存在退化，故不能称为全面优于D0。D3没有在预设筛选规则下超过D1/D2产生新候选；终点各指标也有取舍，并非联合适配全面优越。

**有限推测：** 本批开发数据更支持原门控可以影响有效纠错，而不是“只要同步解冻分类器就一定补救”。分类器更新可能进一步拟合训练分布或改变跨类别分数排序；不能用一次固定LR/预算断言它完全无作用，也不能证明BN或门控为唯一根因。

**未确定：** 特征可分性、患者独立性、训练多样性、优化率及容量各自贡献没有被唯一识别。没有新的独立队列、多随机种子或患者级划分佐证。本轮三种都失败时，应按任务规则停止相同结构的反复修改，而不是根据这79例追加超参或损失。''')
add('## 8. 检查点、来源核验和审计')
add(table(['实验','文件','SHA256'],[[a,n,h] for a,v in r['checkpoints'].items() for n,h in v.items()]))
add('''检查点、初始回执和训练日志本机位于verified_download/run/及prepare/；服务器位于run/及prepare/。本机独立重算34个验证点；每个检查点中所有未允许更新的参数和所有缓冲区均与原DeMo441逐项相等。三组初始SHA相同，正式未复用冒烟状态或其他组权重。独立核验结果见independent_verification.json。原始文件和大token缓存未修改，服务器后验SHA复查通过；训练Python已退出，exit0，服务器保持开启。

本机目录：C:/Users/USER/Documents/MultiEYE/experiments/ei_reproduction_20261016/reproduction/demo_gate_readout_adaptation_20261022。

服务器目录：/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/demo_gate_readout_adaptation_20261022。''')
add('## 9. 最终回答与停止状态')
add('''1. 实现核验通过：实际参数范围、原门控前路径、初始化等价、非零有限梯度、eval冻结及检查点未更新范围均核对。
2. D1读出、D2门控、D3并集均能改变部分样本；D2最佳735步净纠正7例，无新增DeMo错误，但对EI仍有纠错代价；各样本完整列示。
3. 三种均无合格候选，**本轮开发筛选失败，暂停**。
4. dry高重复与有限唯一记录是事实，不能据此证明所有混淆根因。PCV/wet仍混淆、患者级独立性未知，需分开看待。
5. 无法唯一确定表征、分类读出、优化或数据分布的根因；不宣称独立泛化、显著性、新颖性或Test改善。
6. 不自动启动第四种方案、新损失、参数扫描或额外训练。后续研究需要可靠患者/眼别/检查时间映射、患者级隔离的独立评价，以及训练内部独立预测估计混淆。没有这些证据时，不用同79例反复追逐结果。

本轮保留当前EI＋MSRA参考及全部失败结果，不关机，不删除历史文件。''')
report=P/'融合门控与分类读出适配_受控实验审计报告.md';report.write_text('\n'.join(out),encoding='utf8')
review={'state':'passed','time':datetime.now().astimezone().isoformat(),'executor':'main agent serial','source_review':'Current hash audit, all34point canonicalmetrics, checkpoints frozen tensor comparisons, cached original79 exact.',
 'logic_review':'Same1470streams verified, full confusion/correction/harm tables; D1D3best0 distinguished from final; no mixedcheckpoint rows; D2partial improvement not accepted.',
 'uncertainty_review':'patient independence unverified, repeatedvalidation, no unique causal/novelty/significance claims; no automatic new loss or experiment.',
 'candidate_found':False,'report_sha256':sha(report),'stop':True}
with (P/'completion_review.json').open('x',encoding='utf8') as f:json.dump(review,f,ensure_ascii=False,indent=2)
files=[f for f in P.iterdir() if f.is_file() and f.suffix in ['.py','.json','.csv','.md']]
with tarfile.open(P/'analysis_delivery.tar.gz','x:gz') as t:
 for f in files:t.add(f,arcname=f.name)
print(json.dumps({'report':str(report),'report_sha256':sha(report),'archive_sha256':sha(P/'analysis_delivery.tar.gz')},ensure_ascii=False))
