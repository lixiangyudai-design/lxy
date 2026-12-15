from pathlib import Path
from collections import Counter,defaultdict
import csv,hashlib,json
import numpy as np
from candidate_input import H,probabilities,raw_view,normalize

O=Path(__file__).resolve().parent
def j(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def wj(n,x):
    with (O/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
c=j(O/'matched_protocol.json');r=j(O/'preparation_receipt.json');zero=j(O/'zero_update_receipt.json')
assert zero['state']=='PASS_ZERO_UPDATE_INITIALIZATION_ONLY' and zero['training_updates']==0
for p,sh in r['source_SHA256'].items():assert h(p)==sh,p
v=load(O/'prepared/current_candidate_views_ZERO_UPDATE.npz');t=load(O/'prepared/training_views_NOT_TRAINED.npz');n=load(O/'prepared/fixed_scaling_NOT_TRAINED_WEIGHTS.npz')
fit=v['fit_indices'];hold=v['internal_indices'];assert len(fit)==488 and len(hold)==122
assert set(fit).isdisjoint(hold)
assert set(t['R2_record_ids']).issubset(set(v['record_ids'][fit]))
assert set(t['R2_record_ids']).isdisjoint(set(v['record_ids'][hold]))
raw=raw_view(v['anchor_logits'],v['fixed_candidate_logits'],
    # These two scalar fields are exactly stored in the last2 raw columns;
    # reconstructing unused OCT entries is only to satisfy helper shape,
    # never a prediction or claimed route equality.
    np.column_stack((v['raw_view'][:,6],1-v['raw_view'][:,6])),
    np.column_stack((v['raw_view'][:,7],1-v['raw_view'][:,7])))
assert np.array_equal(raw,v['raw_view'])
assert np.array_equal(normalize(raw,n['fit_mean'],n['fit_scale']),v['R1_R2_candidate_conditioned'])
assert np.array_equal(raw[fit].mean(0),n['fit_mean'])
assert np.array_equal(np.maximum(raw[fit].std(0),1e-6),n['fit_scale'])
checks=[]
for arm,count,records in [('R1',26,26),('R2',109,82)]:
    x=t[arm+'_inputs'];g=t[arm+'_gains'];w=t[arm+'_weights'];ids=t[arm+'_record_ids']
    assert x.shape==(count,8) and len(set(ids))==records
    assert np.isfinite(x).all() and (w>0).all() and abs(w.sum()-1)<1e-14
    cnt=Counter(ids);sgn={}
    for rid,gain in zip(ids,g):
        if rid in sgn:assert sgn[rid]==gain
        sgn[rid]=gain
    masses=defaultdict(float)
    for rid,ww in zip(ids,w):masses[rid]+=ww
    for rid,total in masses.items():
        expected=(12/26)/(12 if arm=='R1' else 26) if sgn[rid]==1 else (14/26)/(14 if arm=='R1' else 56)
        assert abs(total-expected)<1e-15
    assert abs(w[g==1].sum()-12/26)<1e-14 and abs(w[g==-1].sum()-14/26)<1e-14
    checks.append(dict(arm=arm,pairs=count,record_ids=records,positive_weight=float(w[g==1].sum()),negative_weight=float(w[g==-1].sum()),duplicate_record_weights_verified=True))

rank=j(O/'design_rank_and_loss_mass.json');orig26sv=zero['R0_same26_singular_values']
rankrows=[dict(arm='R0_same26',rows=26,rank=zero['R0_same26_design_rank'],condition_number=float(orig26sv[0]/orig26sv[-1]))]
for q in rank[:2]:rankrows.append(dict(arm=q['arm'],rows=q['rows'],rank=q['numerical_design_rank'],condition_number=float(q['singular_values'][0]/q['singular_values'][-1])))
wj('matched_rank_diagnostics.json',rankrows)
selector_orig=O.parent/'route_l2d_fixed_action_screen_20261115/selector.py'
assert h(selector_orig)==h(O/'selector_snapshot.py')
wj('additional_source_manifest.json',[dict(path=str(selector_orig),SHA256=h(selector_orig),snapshot_SHA256=h(O/'selector_snapshot.py'),unchanged=True)])
wj('final_review_receipt.json',dict(state='PASS_MATCHED_PREPARATION_AND_ZERO_INITIALIZATION',
    data_identity_verified=True,heldout_records_not_in_training=True,
    feature_choice_label_free=True,probability_contrasts_invertible=True,
    scaling_fit488_only=True,R1_R2_same_scaling=True,
    parameter_count_runtime9_each=True,zero610_logits_bitwise_equal=True,zero1464keep=True,
    target_prior_preserved=True,per_record_duplicate_weights_verified=True,arms=checks,
    autograd='NOT_RUN',analytical_gradient_finite_nonzero=True,actual_new_fits=0,actual_updates=0,
    new_terminal_metrics='NOT_RUN',source_files_unchanged=True,no_original_model_forward=True,no_DEV79=True,no_Test=True,
    purpose='Ready for fixed two-arm training design review; engineering checks do not establish benefit or novelty'))

doc=f'''# 候选条件化输入：匹配对照准备与零更新核验

## Material Passport

- 日期：2026-11-15；类型：独立工程准备与零更新核验。
- 资产：已保存的610条训练来源缓存、锁定fit488/internal122划分及训练侧动作数据。
- 已完成：输入固定、训练数据与权重准备、两头初始化核验。
- 未执行：训练、反向传播、优化器、新终点指标、原模型前向、79例和Test。

## 1. 此次具体做了什么

**已经把下一次实验做成可复核的匹配设计，没有继续扩大路由回归头。** 原有病例输入对照R0直接复用已完成结果；新增R1与R2只在输入或监督上逐项改变，不能把二者混成一个无法归因的实验。

| 组别 | 输入 | 动作监督 | 状态 |
|---|---|---|---|
| R0 | 历史病例状态8维 | 原26条 | 复用历史200步结果，不重跑 |
| R1 | 候选条件化8维 | 原26条 | 数据与初始化通过，未训练 |
| R2 | 与R1相同8维 | 合并109条，82个记录ID | 数据与初始化通过，未训练 |

R1−R0用于比较输入表示族；R2−R1用于比较补充监督。两项比较不等同于已证明新增独立判别信息或因果机制，尤其R0与R1的特征内容本来就不同。

## 2. 8维输入怎样确定

没有在内部12条动作结果中选择字段，也未根据17个描述字段的AUC挑最好者。

输入固定为：

`[原结果四类概率的3个独立分量，候选四类概率的3个独立分量，原CFP权重，候选CFP权重]`。

每套四类概率之和为1，因此使用固定正交对比矩阵，把完整概率向量无损表示为3维。没有随机投影，也没有丢掉某个疾病类别；固定类别顺序仍为no_amd、dry_amd、pcv、wet_amd。实际概率恢复最大误差为 {r['probability_roundtrip_max_error']:.3g}。

两套概率共6维，加两套实际保存的CFP权重共8维。输入保留完整输出概率和这两个路由状态，不声称逐值恢复FP32路由中另一路的舍入细节。

这里显式提供“原结果与具体候选的区别”，不把原始CLS作为唯一依据；它仍然是已有输出的表达，**不创造新的图像、病灶或患者信息**。

所有新输入使用同一份归一化：只在fit488、当前固定部署候选的输入上统计均值与标准差。R1、R2共用这份统计量；不加入内部122统计，不用补充端点重新改变归一化，也不裁剪范围来强行匹配来源。

## 3. 参数量、触发策略和预算

新头完整复用既有 `Linear(8,1)` 加偏置结构，每头9个可训练标量，权重与偏置全零。两组是独立对照，不是部署时同时叠加18参数。

推理继续沿用原规则：分数大于0采用当前固定候选，否则保留；平局保留。**此次没有同时加入“仅分歧时触发”**，以免把触发范围与输入／监督收益混在一起。上一轮B仍是诊断结果，不变成正式基线。

拟议后续预算固定为R1、R2各200次更新，种子0、Adam学习率0.001、无权重衰减，终点评价。共两次新拟合、400更新；这些是待执行配置，本轮实际新拟合和更新均为0。不追加网格、随机种子、阈值、来源系数或最好中间点选择。

## 4. 怎样避免“多了负例所以更保守”的混淆

R0原26条有12条有益、14条有害。R1每条权重为1/26。R2扩充后有82个不同记录：26个有益方向记录、56个有害方向记录，部分病例有多个动作。

若简单平均109条，会改变正负比例并使多动作病例获得更多权重。本设计预先固定以下权重规则：

1. 有益监督的总权重保持12/26；有害监督保持14/26。
2. 每一符号内，按不同记录ID等分总权重。
3. 同一记录的权重再等分给该记录的明确偏好动作。

该规则不含可调超参，在R1中恰好退化为1/26，保持与旧损失同一数学形式。两新组均使用 `sum(weight*softplus(-gain*score))`，并且初始偏置梯度相同。没有以真实疾病类别设置新权重。

R2中当前固定候选的动作项总权重约17.381657%，其余为补充分支动作。这个比例由上述固定规则推导，不是内部指标调出来的。但它也意味着训练目标较多依赖补充候选，仍存在迁移与稀释主目标的风险。失败后不能自动扫描来源权重来补救。

两者都对或都错的动作没有强造唯一赢家；已有完整成本数据保留，但不在这次偏好损失中增加新辅助项。

## 5. 零更新核验结果

- 两个新头均实际实例化核对为9参数、0缓冲区。
- 610条当前候选输入的初始化分数严格为0，最终logits与anchor逐值相同。
- 1464条训练侧动作输入也全部保留其anchor，没有在初始化时改变预测。
- 参数前后哈希一致，梯度均为None；原EI及候选模型没有加载或运行。
- 训练样本全部来自锁定fit488，没有内部122记录混入。
- 手算线性softplus初始梯度有限且非零：R1范数约 {zero['heads'][0]['analytical_initial_gradient_norm']:.6f}，R2约 {zero['heads'][1]['analytical_initial_gradient_norm']:.6f}。

最后一项是解析导数核对，**不是autograd实测**。本轮autograd调用为0，不得写成“真实反向预检通过”；若正式进入训练阶段，应在该脚本内先核对一次实际新头梯度，不增加预检更新。

## 6. 参数相同不等于完全相同容量

旧26条设计矩阵、R1和R2均有9的数值秩，见`matched_rank_diagnostics.json`；没有通过隐藏冗余参数冒充容量匹配。新候选输入在26条上的条件数较大，特征存在相关性；没有为改善该统计而重新搜索输入、白化或改维度。

即使矩阵秩相同，R0的病例投影与R1的输出／路由表示仍是不同函数族，不能声称有效复杂度完全相同。新头也只是一个仿射决策面，可能依赖类别先验；保留完整概率不等于已学会正确性或动作风险。

## 7. 后续怎样判断，而不是只挑更好的结果

原保护合同完整保留：拟合与内部的旧正确记录并集、总体指标包络和逐类召回下限不降低；内部至少112才有原合同要求的额外分类收益。

同时必须报告相对已观察到的114/122、4纠错／1新错的变化。这个114端点此前没有通过保护，不能重新称为正式合格基线；但若新结果不足114，也不能称“保留了该次已观察到的分类收益”。若要同时满足用户的收益保留目标与原保护要求，应达到至少114并满足全部原保护项，不能以mAP改善掩盖正确数减少。

R1有收益、R2没有额外价值时，不应将补充监督写成必要创新；R2改善时，仍需检查是否增加旧正确记录损失、排名下降或类别退化。两组都失败则按预设终点停止，不加预算或放宽条件。

无论结果如何，内部122仍是反复开发数据，上游见过610条，患者独立性UNKNOWN；本对照不能提供独立泛化、统计显著或临床有效的证明。

## 8. 准备好的交付

- `candidate_input.py`：固定8维表达与归一化接口。
- `matched_protocol.json`：组别、目标、预算、权重、触发与保护条件。
- `prepared/current_candidate_views_ZERO_UPDATE.npz`：610条当前动作视图及原输出，未计算新终点性能。
- `prepared/training_views_NOT_TRAINED.npz`：R1/R2匹配输入、目标、权重与完整动作视图。
- `prepared/fixed_scaling_NOT_TRAINED_WEIGHTS.npz`：固定对比矩阵和fit488归一化。
- `per_action_fixed_training_weights.csv`：每条动作权重及重复记录归约。
- `zero_update_receipt.json`、`preparation_receipt.json`、`final_review_receipt.json`：实际完成范围。
- `source_manifest.csv`、`additional_source_manifest.json`、`SHA256SUMS.txt`：来源与完整性。

状态：**匹配设计与零更新初始化PASS；autograd、训练与终点评价NOT_RUN。** 没有训练执行脚本、优化器或GPU任务，本轮到此停止。
'''
with (O/'候选条件化匹配对照准备报告.md').open('x',encoding='utf-8') as f:f.write(doc)
files={p.resolve() for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='SHA256SUMS.txt'}|{Path(p).resolve() for p in r['source_SHA256']}|{selector_orig.resolve()}
with (O/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for p in sorted(files,key=str):f.write(h(p)+'  '+str(p)+'\n')
print(json.dumps({'state':'PREPARED_AND_ZERO_CHECKED_NOT_TRAINED','planned_new_arms':2,'updates_now':0,
    'report':str(O/'候选条件化匹配对照准备报告.md'),'rank_diagnostics':rankrows},ensure_ascii=True,indent=2))
