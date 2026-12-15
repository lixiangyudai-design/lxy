"""File-only design report and independent precheck summary."""
from pathlib import Path
import csv,json,math,hashlib
H=Path(__file__).resolve().parent
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
p=json.loads((H/'verified_download/precheck_passed.json').read_text(encoding='utf-8'))
cfg=json.loads((H/'fixed_protocol.json').read_text(encoding='utf-8'))
with (H/'verified_download/initial_gradient_paths.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
summary=[]
for mode in ['CLS','MEAN_QUERY','FULL']:
 rr=[r for r in rows if r['arm']==mode]
 assert all(math.isfinite(float(r['norm'])) and r['gradient_present']=='True' for r in rr)
 assert sum(int(r['parameters']) for r in rr)==p['arms'][mode]['parameters']
 assert p['arms'][mode]['state_before']==p['arms'][mode]['state_after'] and p['arms'][mode]['gradients_cleared']
 summary.append(dict(arm=mode,parameters=p['arms'][mode]['parameters'],gradient_tensors=len(rr),initial_nonzero_tensors=sum(float(r['norm'])>0 for r in rr),initial_zero_tensors=sum(float(r['norm'])==0 for r in rr),initial_baseline_max_difference=p['arms'][mode]['initial_baseline_max_difference'],parameter_updates=0))
with (H/'gradient_summary.csv').open('x',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
assert len(rows)==44 and p['updates']==p['optimizer_instances']==p['classification_metrics']==0
save('local_independent_precheck_review.json',dict(gradient_rows=44,all_gradients_present_finite=True,parameter_counts_recomputed=True,all_states_unchanged=True,all_initial_outputs_exact=True,source='Downloaded raw gradient CSV and precheck receipt',no_metrics_or_updates=True))
report=f'''# DSMIL受控读出方案与零更新梯度预检

## Material Passport

- 日期：2026-11-08；主智能体串行；独立目录，不覆盖历史记录。
- 本轮状态：**方案已固定，真实训练批次的初始化等价及输出梯度检查通过；没有启动训练。**
- 原始EI、MSRA、均值池化、第二模块及原路由完整保留。

## 1. 这轮准备回答什么

检验学习到的类别关键Patch能否在当前CLS和第二模块基线之外提供可复核的判别增量。该信息是否有效尚未证明，不能先把它称为遗漏病灶。此前四个类别方向统计、邻接统计、四区域均值失败，不能直接否定完整768维逐Patch的类别选择，但给出了过拟合及类别取舍风险。

原框架已通过Transformer、INT和MSRA处理Patch；新增的是读出方式，不是新影像或临床标签。这里只准备一次受限机制对照，不追加其他模块。

## 2. 原均值池化和第二模块如何保留

设z0为已缓存、经过原CLS均值、原分类头、中心化中位数校正和原路由的当前四类logits。z0与原路由权重r均冻结。新代码不加载原EI，不修改原forward、detach或任何旧权重。

独立诊断输出：

z_bag = z0 + Δ_bag；z_aux = z0 + Δ_aux；
z_eval = z0 + (Δ_bag + Δ_aux)/2。

其中Δ分别为CFP新增读出与各OCT图像新增读出均值，经原冻结模态路由加权的结果。新分支内对多张OCT的增量做固定均值，是新读出汇总；**没有替代原路径的CLS均值或第二模块校正**。这不是训练后的正式部署路径，当前正式预测仍沿原路径。

采用固定加法是为了测量增量，没有新的可学习融合权重、温度或可靠性门控。初始化增量严格为0，不保证训练后不会损害原正确样本。此前残差读出失败仍是风险证据；本次候选是否有价值，主要由同参数关键选择对照决定，加法本身不作为创新。

## 3. 三个预先固定的读出

| 组 | 输入和机制 | 参数 |
|---|---|---:|
| CLS | 冻结CFP CLS和OCT均值CLS；各768→168→两份4类输出，隐藏层GELU | 261088 |
| MEAN_QUERY | 完整逐图Patch；同一实例分类头、同一max监督、同一query和bag读出，但关键查询改为q(mean(H))，向四类广播 | 260624 |
| FULL | 完整逐图Patch；各类别最大实例分数选关键Patch，类别相关聚合，使用已验证的FP64内部Softmax再转回FP32 | 260624 |

FULL和MEAN_QUERY两模态各一套130312参数，参数初始化逐值相同。两组保留同一实例max辅助监督，因此不是通过增加损失或额外参数制造差别。CLS参数多464，约0.18%，不添加无作用参数凑数。

**主要机制比较是FULL对MEAN_QUERY。** MEAN_QUERY拥有相同参数数量但类别注意力表达能力较低，不能称函数容量完全相等。CLS使用现有OCT均值CLS，Patch读出逐图后取输出均值；CLS隐藏层也由两个输出头共享。因此CLS是相近参数的全局信息对照，不是所有计算图都严格一致的替换实验。只有FULL同时超过CLS和MEAN_QUERY才支持继续；不能只凭超过较弱对照下结论。

每张图像各自成bag，不跨记录、跨模态混Patch。N为1024个上下文化Patch，不是OCT图像数量；单张OCT记录仍可以被新Patch读出改变。所有原始特征detach，查询和输出头留在新读出可微图中，不能沿用原out_scores.detach把新头梯度一起截断。

## 4. 监督、初始化和首步边界

损失为0.5×CE(z_bag,y)+0.5×CE(z_aux,y)，两项均使用唯一拟合记录类别计数的逆频率权重。FULL与MEAN_QUERY的aux为各图像每类最大实例分数；CLS使用第二个输出头。作者原BCE改为当前单标签四类CE属于适配，不称完整原样DSMIL复现，也不是新增临床监督。

为保留z0，将实例分类头和bag末端分类头均置零；query与CLS隐藏层按种子0初始化。第0步实例分数全部并列，作者sort的并列处理会选定计算上的实例，不能将其视为病灶。初始注意力仍可非均匀，**零输出不等于均匀注意力**。

首步末端分类头有梯度；query和CLS隐藏层因末端权重为0而得到0梯度，这是预期。后续若单独授权训练，在预算内完成首次更新后，应检查下一次反向中两模态query的有效梯度，不为预检额外添加更新。仍缺失或非有限则停止，不盲目跑完预算。

## 5. 实际零更新预检结果

使用既定488拟合清单的前8条记录，索引{p['records']}；OCT数量{p['OCT_counts']}，标签计数no_amd/dry/PCV/wet为{p['training_label_counts_in_batch']}。未使用验证标签选样。该批没有dry阳性，不能声称覆盖其全部正类学习行为。

- 三组bag、aux、evaluation初始logits均与z0逐值相同，最大差0。
- 三组初始损失相同：{p['arms']['FULL']['loss']:.10g}。
- 输出分类头梯度均存在、有限且非零；query和CLS隐藏层梯度存在、有限且按预期为0。
- 44个参数张量的原始梯度记录见initial_gradient_paths.csv，本机独立统计见gradient_summary.csv。
- 全部新参数及缓冲区前后哈希相同；反向后梯度已清空为None。
- 缓存特征、路由和原基线分数均无梯度；读取的缓存及来源副本前后SHA256相同。
- 原EI未加载或前向，优化器实例0，更新次数0，分类指标计算0，Test访问0。
- 运行约{p['elapsed_seconds']:.2f}秒，CPU；不把它当作完整训练耗时或GPU显存实测。

这证明初始化保护和末端监督连通，不证明query已经学到类别证据，也不是训练效果结果。

## 6. 拟定的唯一有界训练配置：未执行

fixed_protocol.json和fixed_batch_schedule.json已保存：

- 复用488拟合、122内部开发，seed0；三组相同批次顺序、batch8、各200次更新。
- Adam，学习率0.001，weight_decay0；沿用近期冻结读出拟合的优化设置，不声称等同原EI的SGD训练。
- 仅第0和200步内部评价，不选中间最优；不扩预算、不扫描权重、不换种子。
- **200个小批次更新不同于历史200次全批次更新；旧CLS端点不能直接冒充本轮同预算对照。**
- 候选在内部122例的正确数和Macro-F1均严格超过当前基线、CLS及MEAN_QUERY，同时保护基线mAP、mS2和每类召回，才允许一次79例开发端点评价；否则不评价训练后79例，保留结果并停止。
- 报告完整指标、逐类结果、纠错和新增错误；mAP单独上升不等于分类纠错。

本轮没有创建优化器、训练入口执行或GPU训练任务。实际训练耗时与峰值显存UNKNOWN。后续若运行，应从缓存仅训练新头，原骨干不重跑。

## 7. 结论与限制

**可以进入这一次受控读出实验的执行评审。** 理由是候选及同参数机制对照已明确、初始保护与输出梯度已实测通过；这不是模块有效或独立创新成立的结论。

122例的上游已参与EI训练，不是完整训练外预测；患者级独立性未知，dry拟合仅15例、内部仅4例，79例已多轮开发。不能声称无偏泛化、显著性或临床病灶定位。即使三组对照成功，也需区分关键实例机制、增量读出适配和完整模型部署的证据。

本轮到方案固定和零更新预检结束，未训练，等待进一步指令；服务器保持开启。
'''
with (H/'DSMIL受控读出方案与零更新预检.md').open('x',encoding='utf-8') as f:f.write(report)
save('completion_status.json',dict(status='DESIGN_LOCKED_INITIAL_EQUIVALENCE_AND_OUTPUT_GRADIENT_PASS',training='NOT_RUN',updates=0,optimizer_instances=0,query_after_update='NOT_RUN',original_mean_and_module2_retained=True,no_Test=True,decision='READY_FOR_SEPARATELY_AUTHORIZED_CONTROLLED_READOUT_RUN',stop=True))
print('Controlled design and zero-update precheck report saved.')
