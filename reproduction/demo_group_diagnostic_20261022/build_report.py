"""Render an exhaustive diagnostic report from verified artifacts, without inference."""
import hashlib
import json
from pathlib import Path
from datetime import datetime
import numpy as np

P=Path(__file__).resolve().parent;D=P/'verified_download'
def read(p):return json.loads(p.read_text(encoding='utf8'))
r=read(P/'analysis.json');focus=read(P/'known18_details.json');done=read(D/'completed.json')
v=read(P/'independent_verification.json');assert v['state']=='passed'
a=np.load(D/'diagnostic_arrays.npz',allow_pickle=False); names=a['condition_names'].tolist()
cn=['no_amd','dry_amd','pcv','wet_amd'];short={'no_amd':'N','dry_amd':'D','pcv':'P','wet_amd':'W'}
def sid(s):return Path(s.split(',')[0]).stem.removeprefix('f-d-').removeprefix('f-p-').removeprefix('f-n-').removeprefix('f-w-')
def table(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+['| '+' | '.join(map(str,row))+' |' for row in rows])+'\n'
def metric(n):return r['metrics'][n]['metrics']
metric_keys=['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']
full=['EI_MSRA_baseline']+names
out=[]
def add(t):out.append(t.strip()+'\n')
add('# DeMo门控与特征贡献诊断报告')
add(f'''诊断对象：独立 DeMo 双模态分类头，seed0，第441步历史最佳检查点。诊断运算完成：{done['time']}。本地独立复核完成：{v['time']}。本报告仅描述同一批79例验证样本的冻结诊断，不是新训练结果或测试集结果。

**判断：优先研究门控分配与多组证据融合的匹配问题；不能确定其为唯一根因。** 当前特征中存在可用分类信息：仅改变现有门控系数即可减少错误，Joint 单组也有较强表现。与此同时，PCV/wet 的区分仍弱，且部分原本正确样本依赖其他组，不能把 CFP/OCT 整组认定为无用或有害。按用户要求，本轮完成报告后暂停，不启动训练或新模块。''')
add('## 1. 检查点、源码及数据来源核验')
add('''全部输入来自 `reproduction/demo_paired_screen_20261022`：`run/demo/best_head.pt`（iteration=441）、`run/demo/validation_step0441.npz`、`prepare/baseline_validation.npz`、`cache/metadata.pt` 和 `cache/val_tokens.npy`。缓存来自冻结 EI＋MSRA；79例 IDs、标签及行顺序与两份历史预测逐项一致。类别顺序固定为 no_amd、dry_amd、pcv、wet_amd，样本量20、20、20、19。

本轮重新读取同一特征缓存，仅运行冻结的既有 DeMo 及既有 neck/classifier 的干预前向，不重新运行图像编码器。原模型的参数和缓冲区 SHA 在诊断前后相同；所有模块 eval，参数 requires_grad=False，所有 grad=None。历史文件和缓存 SHA 在诊断前后相同。源码、输入、检查点完整 SHA 清单见 `verified_download/protocol.json`。''')
proto=read(D/'protocol.json')
add(table(['核验对象','SHA256'],[
    ['DeMo checkpoint 文件',proto['source_SHA256']['reproduction/demo_paired_screen_20261022/run/demo/best_head.pt']],
    ['DeMo 完整 state_dict 张量',done['head_state_sha256']],
    ['bimodal_demo.py',proto['source_SHA256']['reproduction/demo_bimodal_interface_20261021/bimodal_demo.py']],
    ['single_label_metrics.py',proto['source_SHA256']['reproduction/demo_metric_audit_20261022/single_label_metrics.py']],
    ['val_tokens.npy',proto['source_SHA256']['reproduction/demo_paired_screen_20261022/cache/val_tokens.npy']],
    ['诊断结果 NPZ',done['diagnostic_arrays_sha256']]]))
add('''独立 DeMo 采用三组 HDM 查询聚合、三个专家和注意力门控；各专家乘门控系数后拼接为192维，经冻结 neck BN 与线性分类器输出4类。CFP/OCT/Joint 是来源和查询分组名称：输入已经过 EI 的跨模态 INT，不能据此称为严格独立、解耦的模态信息。

**实现修正留痕：** 首次诊断已精确复现原模型，但新诊断脚本将原 FP32 门控及加权特征强制转为 BF16，导致读出重放严格一致性检查失败。首次脚本、exit=1、日志和 dtype 排查均保留于 `verified_download/attempt1_evidence/`，未将其作为实验结果。修正版使用新文件和 `attempt2` 目录，保持原实际 dtype；完整前向与保存特征读出两项79例 logits 精确一致检查均通过，没有放宽容差或修改历史模型。贡献分解另外计入线性层实际 BF16 输入和权重以及输出舍入。

成功诊断 exit=0，实际 Python 已退出，核验时无 GPU 计算进程，服务器保持开启。独立 CPU 复核通过全部17行指标、1264行样本记录、18例明细、门控规则、特征掩码规则和贡献算术还原，见 `independent_verification.json`。''')
add('## 2. 历史预测复现及统一评价口径')
add('''原始 DeMo441 的79×4 logits 与历史 NPZ **逐值完全一致**；复现8例 dry→wet、10例 PCV→wet。共21例错误，另外3例为2例 dry→PCV、1例 wet→PCV。原模型58/79正确，EI＋MSRA为67/79正确。

所有条件统一调用现有 `single_label_metrics.py`：类别为 logits.argmax；mAP 是四类 Softmax 概率的 AP 宏平均；mAUC 是相同概率的 OVR AUC 宏平均。Precision/Recall/F1 均为 Macro，Accuracy 为总体准确率。每类 S2=2×Sensitivity×Specificity/(Sensitivity+Specificity)，mS2 为四类均值。本文所有指标以百分数列出，差值为百分点。**不使用 raw-logits 排序指标；因此这里 mAP/mAUC 与旧截图中 raw-logits 口径数字不同，模型和预测并未改变。**''')
add(table(['模型']+['mAP','mAUC','mS2','Precision','Recall','F1','Accuracy'],[[n]+[f'{metric(n)[k]*100:.4f}' for k in metric_keys] for n in full[:2]]))
add('混淆矩阵行是真实类别，列是预测类别，顺序均为 N=no_amd，D=dry_amd，P=PCV，W=wet_amd。')
for n in ['EI_MSRA_baseline','original']:
    add('**'+n+'**\n\n'+table(['真实/预测','N','D','P','W'],[[short[cn[i]]]+row for i,row in enumerate(metric(n)['confusion_matrix'])]))
add('''DeMo 的 wet 预测共36例，仅18例正确，wet Precision=50%、Specificity=70%；dry 和 PCV 的 Recall 均为50%，这直接拉低 Macro Recall、F1、Accuracy 和 mS2。dry 的概率排序 AP仍为97.6118%，但 argmax Recall仅50%，说明“该类完全没有可用信息”不符合现有证据；跨类别竞争或读出尺度失配也可能影响最终判别。PCV 的 AP为71.5336%，低于 EI＋MSRA 的87.2640%，说明 PCV 不仅存在 argmax 边界问题，排序区分也较弱。''')
add('## 3. 门控权重总体、分类别及正误分层统计')
s=r['gate_statistics']['all']
add(table(['组','均值','样本SD','最小值','中位数','最大值','权重最大占比'],[[g]+[f'{s[k][i]:.6f}' for k in ['mean','sample_SD','min','median','max']]+[f'{s["winner_fraction_ties_shared"][i]*100:.2f}%'] for i,g in enumerate(['CFP','OCT','Joint'])]))
add('''这里 SD 是79个样本之间的分布统计，**不是多随机种子 SD**。归一化门控熵均值0.953973（最大为1）；没有权重>0.9，只有1例 OCT<0.05。不存在普遍趋于单组的极端门控塌缩。Joint 平均权重最低，但权重本身不等于分类贡献；后续专家幅度、BN与分类器也会改变贡献。''')
scope_names={'all':'全部','original_correct':'原DeMo正确','original_wrong':'原DeMo错误','known18_dry_PCV_to_wet':'18例重点错误'}
for c in cn:
    scope_names['true_'+c]='真实 '+c;scope_names['pred_'+c]='预测 '+c
    scope_names['true_'+c+'_correct']='真实 '+c+'且正确';scope_names['true_'+c+'_wrong']='真实 '+c+'且错误'
add(table(['分层','n','CFP均值','OCT均值','Joint均值'],[[scope_names[k],v['n']]+[f'{x:.6f}' for x in v['mean']] for k,v in r['gate_statistics'].items()]))
add('''错误组相较正确组表现为 CFP 权重更低、OCT 更高，Joint 均值几乎相同；这是相关现象，不能仅据此判定门控导致错误。Joint 查询对 CFP/OCT 输入的注意力质量均值为0.526865/0.473135，没有明显只依赖单一模态的整体塌缩；注意力质量也不等同于可解释的因果贡献。全部分位数、正误分层和每例系数见 `gate_statistics.csv`、`analysis.json` 和 `all79_all_conditions.csv`。''')
add('## 4. 特征组消融及门控干预：完整结果')
add('''16个条件在输出前固定，全部报告，不按诊断结果另选“最佳模型”。特征屏蔽位于加权专家拼接后、冻结 neck BN 之前；未屏蔽组及其原权重保持，不重新归一化。门控干预固定原专家输出，仅替换系数；不训练、不新增门控网络。

`only_joint` 保留原 Joint 系数、将另两组加权特征置零；`gate_onehot_joint` 将系数改为[0,0,1]，因此两者幅度不同，不能混称同一个实验。全零特征仍经过 BN，不能当作零 logits。`gate_global_mean` 使用这79例无标签门控均值，仅作队列诊断，不是部署规则。''')
descs=['原独立DeMo','屏蔽CFP','屏蔽OCT','屏蔽Joint','仅保留CFP原加权块','仅保留OCT原加权块','仅保留Joint原加权块','全零特征（保留BN偏置）','三组均匀1/3','79例无标签全局平均系数','交换CFP/OCT系数','交换CFP/Joint系数','交换OCT/Joint系数','仅CFP系数=1','仅OCT系数=1','仅Joint系数=1']
add(table(['编号','条件','含义'],[[f'C{i}',n,descs[i]] for i,n in enumerate(names)]))
add(table(['条件']+['mAP','mAUC','mS2','Macro P','Macro R','Macro F1','Accuracy'],[[('EI＋MSRA' if n=='EI_MSRA_baseline' else 'C'+str(names.index(n)))]+[f'{metric(n)[k]*100:.4f}' for k in metric_keys] for n in full]))
add('以下“纠正/新增错误”均相对原独立 DeMo；重点纠正只统计18例 dry/PCV→wet。改变预测但仍然错误不会计入纠正；“仅概率变化”定义为类别不变且最大概率差>1e-7。')
add(table(['条件','纠正','新增错误','净增正确','18例纠正','18例仍wet','18例改成其他错误','改变类别','仅概率变化'],[[('EI＋MSRA' if n=='EI_MSRA_baseline' else 'C'+str(names.index(n)))]+[r['metrics'][n][k] for k in ['corrected_vs_DeMo','new_errors_vs_DeMo','net_correct_vs_DeMo','known18_corrected','known18_still_wet','known18_changed_but_wrong','labels_changed_vs_DeMo','probability_changed_only']] for n in full]))
add('逐类召回率：')
add(table(['条件','no_amd','dry','PCV','wet'],[[('EI＋MSRA' if n=='EI_MSRA_baseline' else 'C'+str(names.index(n)))]+[f'{x*100:.2f}' for x in metric(n)['recall']] for n in full]))
add('''所有条件逐类 AP、AUC、Precision、Recall、F1见 `per_class_metrics.csv`；全部混淆矩阵见 `confusion_matrices.json`。移除 Joint（C3）没有纠正18例中的任何一例，却使11个原正确样本变错。保留 Joint 原块（C6）可纠正9例、新增1例错误。将 Joint 系数设为1（C15）纠正11例、新增2例错误，其中纠正6例 dry→wet 和3例 PCV→wet；仍有7例 PCV 被判为wet。均匀门控（C8）纠正5例、新增1例错误，其中重点错误只纠正2例dry和1例PCV。

屏蔽 CFP（C1）纠正的6例重点错误全部为PCV，没有纠正dry，同时损害3个原正确样本。不能据此将 CFP 认定为普遍有害。单组 CFP/OCT（C4/C5/C13/C14）表现较差，也不能据此认定它们完全没有信息：这些强干预改变了训练时输入分布及证据组合。''')
add('## 5. 特征组贡献、互补性与冗余')
add('''每组对各类别 logit 的贡献按“实际 neck 输出先转为分类器所用 BF16，乘实际 BF16 分类器对应64维权重”分解，三组和等于未作最终 BF16 输出舍入的线性参考值。这是既有读出的算术分解，不是单组独立分类器，也不是对输入的因果归因。与实际 BF16 logits 的最大差0.03123490，已核对输出舍入界限；实际干预指标使用冻结前向的原输出，不使用该近似分解代替。''')
ss=r['contribution_statistics']['all']
add(table(['组','专家范数均值','加权块范数均值','neck块范数均值','分类器块权重范数','每类logit绝对贡献均值'],[[g]+[f'{ss[k]["mean"][i]:.6f}' for k in ['experts','weighted','neck']]+[f'{done["classifier_weight_norm_by_group"][i]:.6f}',f'{ss["mean_abs_post_BN_logit_contribution"][i]:.6f}'] for i,g in enumerate(['CFP','OCT','Joint'])]))
add(table(['18例 wet−真实类别 logit 贡献','CFP','OCT','Joint'],[['均值']+[f'{x:+.6f}' for x in r['focus18_mean_wet_minus_true_group_votes']],['推向wet的样本数','17/18','13/18','9/18']]))
add('''18例的 CFP/OCT 平均贡献都将 wet 推到真实类别之上，Joint 平均略反向，但并非每例都是这样。OCT 的 logit 绝对贡献均值最大；不能简单用门控系数排名替代贡献排名。

固定 BN 的 FP64 仿射展开中，全组偏置总计在 N/D/P/W 上为[-0.181599,-0.105627,+0.042203,+0.245325]；全零特征（C7）全部预测wet。说明冻结读出包含偏向wet的无信号偏移，但正常特征可以抵消它；置零是分布外干预，**不证明 BN 偏置是唯一或首要根因**。''')
cka=[]
for stage,items in r['linear_CKA_descriptive'].items():
    for pair,value in items.items():cka.append([stage,pair,f'{value["linear_CKA"]:.6f}',f'{value["within_class_centered_CKA"]:.6f}'])
add(table(['阶段','组对','Linear CKA','类内中心化后CKA'],cka))
add('''CKA为同79例有限样本的描述性线性相似度。HDM 的 OCT/Joint CKA=0.838754，减去各真实类别均值后为0.444458，说明部分共享类结构，不能直接等同为无用冗余；CFP/OCT 的类内中心化 CKA仅0.033794，也不支持“三组都一样”。原完整模型58/79正确，比仅保留Joint原块66/79低，说明本批样本上没有观察到三组组合的总体准确率优势。但仅Joint会损失少数原正确wet，仍存在样本层面的有限互补。

HDM 中 PCV/wet 的平均跨样本余弦相似度：CFP=0.643520，OCT=0.838940，Joint=0.746610。OCT中这两类较接近，是进一步查看类别内容的线索，不是“特征表示失败”的唯一证明。其他相似度及类间/类内散度比见 `analysis.json`。''')
add('## 6. 18例已知错误的逐样本记录')
add('''N=no_amd，D=dry AMD，P=PCV，W=wet AMD。以下均为原始 DeMo 预测W的已确认错误；ID保留眼别，完整成对路径在CSV/JSON中。原概率按[N,D,P,W]排列；概率为百分数。门控按[CFP,OCT,Joint]排列。''')
add(table(['ID','真实','EI预测','原门控 CFP/OCT/Joint','原Softmax N/D/P/W','wet−真贡献 CFP/OCT/Joint'],[[sid(x['ID']),short[x['true']],short[x['EI_pred']],'/'.join(f'{t:.4f}' for t in x['gates']),'/'.join(f'{t*100:.2f}' for t in x['original_softmax']),'/'.join(f'{t:+.3f}' for t in x['group_wet_minus_true_contribution'])] for x in focus]))
add('18例在全部条件下的预测类别（C0—C15定义见第4节；预测等于真实类别才算纠正）：')
add(table(['ID','真实']+[f'C{i}' for i in range(16)],[[sid(x['ID']),short[x['true']]]+[short[x['interventions'][n]['pred']] for n in names] for x in focus]))
add('''机器可读明细：[known18_predictions.csv](known18_predictions.csv)；每种干预的全部四类概率、原门控、分组贡献和预测：[known18_details.json](known18_details.json)。这些文件记录全部18例，未筛选有利样本。''')
add('## 7. 全部79例变化、纠错代价及与EI＋MSRA的比较')
add('''[all79_all_conditions.csv](all79_all_conditions.csv) 包含79×16=1264行，逐行给出完整ID、真值、EI预测、原DeMo预测、当前预测、四类概率、原/干预门控系数，以及相对两个模型的纠正/新增错误标志。没有丢弃原本分类正确的样本。

关键干预对原正确样本的损害：''')
for name in ['gate_uniform','only_joint','gate_onehot_joint']:
    items=r['metrics'][name]['new_error_IDs']; imap={s:i for i,s in enumerate(a['ids'])}
    desc=[]
    for id_ in items:
        i=imap[id_];new=int(a['condition_scores'][i,names.index(name)].argmax())
        desc.append(f"{sid(id_)}（{short[cn[int(a['labels'][i])]]}→{short[cn[new]]}）")
    add('- '+name+'：'+'；'.join(desc)+'。')
add('与 EI＋MSRA 的逐样本比较：')
add(table(['条件','纠正EI原错误','损害EI原正确','相对EI改变类别'],[[('原DeMo' if n=='original' else 'C'+str(names.index(n))),r['metrics'][n]['corrected_vs_EI'],r['metrics'][n]['new_errors_vs_EI'],r['metrics'][n]['labels_changed_vs_EI']] for n in names]))
add('关键条件相对 EI＋MSRA 的百分点差（当前−EI）：')
add(table(['条件']+['mAP','mAUC','mS2','Macro P','Macro R','Macro F1','Accuracy'],[[n]+[f'{(metric(n)[k]-metric("EI_MSRA_baseline")[k])*100:+.4f}' for k in metric_keys] for n in ['original','gate_uniform','only_joint','gate_onehot_joint']]))
add('''C15 与 EI 同为67/79正确，但纠正了6例EI错误，同时使6例EI正确样本变错；并非同一组预测，也没有全面超过EI。C15 的PCV召回65%，低于EI的85%；dry、wet召回更高，存在类别取舍。不得把冻结门控干预视为已经训练成功的新模型或独立测试改善。

为便于不打开CSV时追踪全体，以下附79例各条件预测，分为特征干预与门控干预两表；所有概率与变化标志仍以完整CSV为准。''')
ids=a['ids'];yy=a['labels'];pp=a['condition_scores'].argmax(2);bp=a['baseline_scores'].argmax(1)
for ix,title in [(list(range(8)),'特征干预'),([0]+list(range(8,16)),'门控干预')]:
    add('### 全79例：'+title)
    add(table(['ID','真值','EI']+[f'C{i}' for i in ix],[[sid(id_),short[cn[int(yy[j])]],short[cn[int(bp[j])]]]+[short[cn[int(pp[j,i])]] for i in ix] for j,id_ in enumerate(ids)]))
add('## 8. 直接事实、可能解释与证据不足')
add('''**直接观察到的事实**

1. 独立441检查点的历史输出逐值复现，8例dry→wet、10例PCV→wet数量无误；没有标签映射或样本错位证据。
2. 门控没有普遍极端塌缩；Joint平均系数较低、错误样本OCT系数较高。
3. 原专家输出不变时，均匀门控和若干系数交换能够纠错且新增错误较少。C15纠正11例、新增2例，其中重点18例纠正9例。
4. Joint移除造成显著损害、单独保留较强，证明现有冻结系统包含可用信息；不能将下降统一解释为三组特征都缺乏区分能力。
5. CFP/OCT在18例上常提供推向wet的读出证据；PCV/wet排序和类别重叠问题并未因简单门控干预全部消失。

**优先解释/研究假设**

门控系数、专家尺度、neck BN 与分类器之间的组合可能未充分利用Joint证据，并过度放大部分CFP/OCT的wet证据。门控分配/融合匹配应列为优先研究假设，符合“改门控后错误减少且没有大量损害原正确样本”的预定判断规则；这比直接断言DeMo特征整体无效更符合本轮证据。

**尚不能确认的内容**

- 系数干预与组屏蔽会偏离neck BN拟合时的分布；改善可能同时涉及幅度、偏置抵消和跨类别读出，不能唯一归因于门控网络学错。
- CKA、余弦相似度和logit贡献都是描述性指标，不证明信息因果、无用冗余、模态解耦或唯一训练根因。
- 单组结果并不一致，PCV仍难、wet也会新增错误，不能宣布“改成Joint就解决了”。
- 同79例被反复用于开发，seed0有历史Test知情选择；没有新Test、独立新队列、多种子或显著性证据。本报告不能作为无偏泛化评估、论文新颖性或临床结论。
- 全局均值门控是基于当前无标签队列的诊断规则；不作为事后选出的可部署配置。

因此可区分的是“优先排查方向”，**唯一根因仍然证据不足**，不强行作二选一归因。''')
add('## 9. 下一步建议及本轮停止状态')
add('''**建议优先级：门控分配与融合尺度匹配 > PCV/wet特征区分检查；暂不直接增加模块。** 保留 EI＋MSRA 作为当前参考；本轮不替换已接受模型。若未来另行授权，研究应针对现有三组证据的利用方式，先明确可证伪假设和新验证安排，再讨论任何训练；本轮没有自动实施这一步。

本轮只完成诊断、表格与报告：不训练、不更新参数、不访问Test、不修改历史源码或检查点，不恢复旧任务，不关机。诊断脚本和数据均保留，服务器保持开启；完成交付后暂停该方向。

本机：`C:/Users/USER/Documents/MultiEYE/experiments/ei_reproduction_20261016/reproduction/demo_group_diagnostic_20261022`。

服务器：`/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/demo_group_diagnostic_20261022`，成功原始诊断输出在 `attempt2/`。大特征缓存、图像和历史模型保留服务器原处；未下载大模型或原图。

主要附件：`condition_metrics.csv`（完整7指标及纠错代价）、`per_class_metrics.csv`、`confusion_matrices.json`、`gate_statistics.csv`、`group_contribution_statistics.csv`、`known18_predictions.csv`、`known18_details.json`、`all79_all_conditions.csv`、`analysis.json`、`independent_verification.json`；信源、逻辑、未证实信息的三级串行自审见 `completion_review.json`。''')
report=P/'DeMo门控与特征贡献诊断报告.md'
report.write_text('\n'.join(out),encoding='utf8')
print(json.dumps({'report':str(report),'bytes':report.stat().st_size,'sha256':hashlib.sha256(report.read_bytes()).hexdigest()},ensure_ascii=False))
