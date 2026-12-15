"""Independent NumPy cache/view review and report. Never fits a readout."""
from pathlib import Path
import json,csv,hashlib,datetime
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,t):
    with p.open('x',encoding='utf-8') as f:f.write(t)
def save(p,x):write(p,json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
c=read(P/'protocol.json');receipt=read(P/'prepared/cache_and_initialization_receipt.json');assert receipt['state']=='PASS_CACHE_PROVENANCE_AND_MATCHED_ZERO_INIT_PREPARATION'
paths={k:Path(v) for k,v in c['paths'].items()}
for p,h in receipt['source_SHA256'].items():assert sha(Path(p))==h,p
with np.load(P/'prepared/fixed_input_views_TRAIN_SOURCE_ONLY.npz',allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
with np.load(P/'prepared/fixed_preprocessing_NOT_TRAINED_WEIGHTS.npz',allow_pickle=False) as z:n={k:z[k].copy() for k in z.files}
with np.load(paths['paired'],allow_pickle=False) as z:
    assert np.array_equal(d['record_ids'],z['ids']) and np.array_equal(d['labels'],z['labels'])
    cls=np.concatenate((z['cfp'],z['oct_mean']),1).astype(np.float64)
fit=d['fit_indices'];hold=d['internal_indices'];assert not set(fit)&set(hold)
x=np.concatenate((d['CFP_scores']-d['CFP_scores'].mean(1,keepdims=True),d['corrected_OCT_scores']-d['corrected_OCT_scores'].mean(1,keepdims=True),d['original_route']),1).astype(np.float64)
rng=np.random.default_rng(0);assert np.array_equal(n['score_projection'],rng.standard_normal((10,8))/np.sqrt(10.));assert np.array_equal(n['CLS_projection'],rng.standard_normal((1536,8))/np.sqrt(1536.))
ps=x@n['score_projection'];ph=cls@n['CLS_projection']
for prefix,a in [('score',ps),('CLS',ph)]:
    assert np.array_equal(a[fit].mean(0),n[prefix+'_mean'])
    assert np.array_equal(np.maximum(a[fit].std(0),1e-6),n[prefix+'_scale'])
zs=(ps-n['score_mean'])/n['score_scale'];zh=(ph-n['CLS_mean'])/n['CLS_scale'];a=zs+zh
assert np.array_equal(a[fit].mean(0),n['augmented_mean']) and np.array_equal(np.maximum(a[fit].std(0),1e-6),n['augmented_scale'])
zc=(a-n['augmented_mean'])/n['augmented_scale'];assert np.array_equal(zs.astype(np.float32),d['SCORES_ONLY']) and np.array_equal(zc.astype(np.float32),d['SCORES_PLUS_CLS'])
anchor_verified={}
for sub,ii in [('fit488',fit),('internal122',hold)]:
    p=R/'route_module3_closeout_validation_20261114/completion'/f'{sub}_terminal_predictions.npz'
    with np.load(p,allow_pickle=False) as z:
        assert np.array_equal(z['record_ids'],d['record_ids'][ii]) and np.array_equal(z['labels'],d['labels'][ii])
        assert np.array_equal(z['MLP_SEED0_REFERENCE_logits'],d['anchor_logits'][ii])
    anchor_verified[sub]=True
with np.load(paths['baseline'],allow_pickle=False) as z:base_o=z['OCT_mean_logits'].copy();bags=z['native_per_view_OCT_logits'].copy();off=z['offsets'].copy()
out=[]
for i in range(610):
    b=bags[off[i]:off[i+1]].astype(np.float64);center=b-b.mean(1,keepdims=True);adjust=np.median(center,axis=0)-center.mean(0);out.append(base_o[i].astype(np.float32)+adjust.astype(np.float32))
assert np.array_equal(np.stack(out),d['corrected_OCT_scores'])
assert np.array_equal((np.stack((d['CFP_scores'],d['corrected_OCT_scores']),1)*d['anchor_route'][:,:,None]).sum(1,dtype=np.float32),d['anchor_logits'])
groups={sub:dict(zip(['no_amd','dry_amd','pcv','wet_amd'],np.bincount(d['labels'][ii],minlength=4).tolist())) for sub,ii in [('all610',np.arange(610)),('fit488',fit),('internal122',hold)]}
save(P/'independent_preparation_review.json',dict(state='PASS_NUMPY_CACHE_VIEWS_AND_ANCHOR_REVIEW',anchor_matches_protected_observation=anchor_verified,all_preprocessing_moments_fit_only=True,prepared_input_views_exact=True,second_module_numpy_exact=True,original_checkpoint_not_reloaded=True,class_counts=groups,no_new_training=True,no_DEV79=True,no_Test=True,prepared_artifact_SHA256={p.name:sha(p) for p in (P/'prepared').glob('*') if p.is_file()}))
report=f'''# 冻结CLS核验与仅分数/分数＋CLS匹配对照准备

## Material Passport

- 时间：{receipt['completed_at']}。
- 类型：本地缓存来源审计、隔离零初始化接口与固定对照准备。
- 状态：PREPARED_NO_TRAINING。没有训练入口，没有优化器或梯度更新。

## 1. 结论与历史纠正

冻结CLS缓存可用，610条记录、952张OCT的ID、标签、候选数、offset与当前权威分数逐项一致，来源哈希与此前原精度回执一致。可以准备一项低容量、相同读出头的信息来源对照，现阶段不启动训练。

必须纠正此前建议中的不完整表述：**2026-11-14的双线性Referral与拼接MLP已经使用过CLS＋分数。** 两者在122条内部记录上未超过最大Softmax参照，已有失败结论保留。它们对比的是两个都使用CLS的不同结构，没有相同头的“仅分数”输入消融。因此本次只补齐这个缺口，不能把加入CLS称作尚未尝试的新方向。

## 2. 实际缓存及形状

| 对象 | 本地实际位置 | 数组 |
|---|---|---|
| OCT逐图CLS | `cdra_zero_update_precheck_20261113/current_train_CLS.npz` | features[952,768]、offsets[611]、counts[610] |
| CFP及OCT均值CLS | `lmf_integration_zero_train_20261104/verified_download/paired_train_CLS.npz` | cfp[610,768]、oct_mean[610,768] |
| 原精度分支读出 | `ei_raw_patch_region_probe_20261108/train_baseline_reference.npz` | 分支分数[610,4]、逐图OCT[952,4]、路由[610,2] |
| 权威修正分数 | `cdra_train_class_margin_residual_audit_20261113/attempt_02_tap_outputs/train_endpoint_diagnostics.npz` | 只读step0；不用CDRA学习后step147 |
| 冻结历史观测锚点 | `route_guard_evidence_audit_20261114/*_fixed_calibration_NOT_WEIGHTS.npz` | 原初始化0安全校准路由与logits |

610条中354条单OCT、256条多OCT，总952图。类别顺序为no_amd、dry_amd、pcv、wet_amd；唯一记录数分别为155、19、144、292。划分沿用488/122；全链路上游已经见过全部610条，不是OOF，患者独立性仍未知。

基础EI检查点身份为`{receipt['base_checkpoint_SHA256']}`；MSRA为`{receipt['MSRA_checkpoint_SHA256']}`。这是本地缓存、历史输入清单与原精度回执的身份链核对，本轮未连接服务器重新读取大检查点，不把历史绑定冒充新的远端权重核验。

第二模块从同一记录的逐图分类分数执行中心化中位数修正；NumPy独立复算和原实现输出均逐值匹配step0。75条记录的OCT修正分数不同于原均值分数，确认使用的不是修正前分数。

**OCT均值CLS是原分类头前的均值表征，不是“中位数修正后的CLS”。** 第二模块修正的是分数，没有虚构一个修正后CLS。新增上下文同时使用保存的均值CLS和真正修正后的四类分数。

CPU重算逐图CLS均值与保存oct_mean最大差为{receipt['CPU_mean_difference']:.17g}，与旧回执相同。继续使用保存的oct_mean，未用重算值替换或放宽logits逐值比较。

## 3. 保护已有收益的初始化

两组附加读出均以**原初始化0的历史安全校准输出**为冻结锚点，而不是以mAP更低的简化仿射输出为锚点。该锚点在内部为111/122、mAP97.095427%、Macro-F1 90.621927%；它是被保护的最佳观测，稳定性未通过的结论不变。

新头零初始化意味着附加路由残差为0，610条初始化路由与四类logits全部与该锚点逐值相同，预测类别610/610一致，最大差0。原骨干、INT、MSRA、第二模块、分类头及原路由网络均不加载或更新。

只执行了两个小头的无梯度零输出前向，没有原模型前向、损失、autograd或参数更新。原有文件哈希前后不变。

## 4. 两组如何匹配

| 项目 | S：仅分数 | C：分数＋CLS |
|---|---|---|
| 共同分数输入 | 两路中心化四类分数＋原路由，共10维 | 相同 |
| 冻结上下文 | 10→8固定投影 | 相同分数投影＋1536→8的冻结CLS投影 |
| 输入接口 | [B,8] | [B,8] |
| 新读出 | Linear(8,1)，权重偏置全零 | 完全相同 |
| 总可训练参数 | **9** | **9** |
| 输出作用 | 对冻结锚点的路由对数比加附加残差 | 相同 |

为避免新增上万参数混入信息来源效应，本次不训练大投影层。投影由单一固定seed0生成；对各投影维度的均值与总体标准差，只用fit488计算。两组均使用相同标准化规则；C组标准化分数上下文与CLS上下文之和。所有矩阵和统计已保存并哈希锁定，没有用标签选择方向、投影种子、比例或维数。

固定投影矩阵共有{receipt['frozen_projection_scalar_count']}个非训练标量，C组确实多使用冻结变换和CLS数据；不能宣称两组所有存储、计算开销或有效函数容量完全相同。相同的是读出接口、9个训练参数及未来的监督与预算。

这是一项**特定8维固定编码的CLS增量筛查**。随机投影可能丢失有用信息；未来负结果只能否决这项固定编码和训练设置，不能推断全部768维CLS没有价值。本次没有搜索更有利的编码或扩展非线性网络。

## 5. 后续训练草案与当前停止边界

本轮仅准备，不批准或启动训练。草案为两组各一次、最多200次尝试，统一沿用历史28条固定动作记录的融合CE、共同下降LP和Armijo规则，无新辅助目标、阈值搜索、种子或中间选点。它是一项相同监督下的信息来源对照，不是已经实现新的相对可靠性学习方法。

若后续明确批准，需要完整锁定执行脚本、梯度检查及停止回执后才运行。两组统一的训练集安全校准相对冻结锚点进行；锚点原正确拟合记录451条可用作校准保护。历史收益最终验收还要求正确记录并集454条，这比当前锚点本身更严格，不能把451条校准保护说成已保证454条最终保护。

保护规则逐字继承`route_preserved_gain_boundary_audit_20261115/protected_reference_contract.json`：既有指标、逐类召回和111条内部原正确记录不得损失；若声称额外分类收益需至少112/122。内部标签只用于端点验收，不参与归一化、拟合和选点。未达标保留旧版本，不选相对较好的失败组冒充合格候选。

## 6. 先前失败与本次问题的关系

先前双线性和拼接MLP有12292/12404训练参数，均用CLS＋分支概率预测分支0/1正确性。内部恰好一路正确的24例中分别选对17和16例，最大Softmax选对18例。不能忽略这项反证。

本次未来两臂之间仅比较固定上下文输入差异；与旧Referral相比又改变容量、目标和锚点，不能将跨实验差异全部归因为“CLS有效”。新结果即使改善，也不自动证明病灶识别、可信度估计或独立创新。

## 7. 独立核验及文件

独立NumPy重构了固定投影与仅拟合集统计，两组输入逐值一致；NumPy复算第二模块逐值一致；两个分组的锚点与历史`MLP_SEED0_REFERENCE_logits`逐值一致。两组参数哈希相同且零初始化后不变，梯度全部None。

- `protocol.json`：来源SHA、固定输入编码与不训练范围。
- `matched_readout.py`：隔离9参数读出，无训练入口。
- `prepared/fixed_input_views_TRAIN_SOURCE_ONLY.npz`：两组输入、固定ID/标签/划分、分支分数及冻结锚点。
- `prepared/fixed_preprocessing_NOT_TRAINED_WEIGHTS.npz`：固定投影与fit488归一化统计。
- `prepared/record_alignment.csv`：610条逐记录对齐及候选数量。
- `prepared/cache_and_initialization_receipt.json`、`independent_preparation_review.json`：核验范围与证据。
- `完成状态与自审.json`与`SHA256SUMS.txt`：状态与完整性。

**准备完成后停止：训练更新0，优化器0，原模型前向0，79例开发集和Test数组访问0。** 目前没有新的性能结果，不能声称加入CLS已增加纠错。
'''
write(P/'冻结CLS核验与匹配对照准备报告.md',report)
save(P/'完成状态与自审.json',dict(state='PREPARED_MATCHED_CONTROL_NOT_TRAINED',source_review='PASS_LOCAL_HASH_AND_PROVENANCE_CHAIN_NOT_REMOTE_WEIGHT_REHASH',logic_review='PASS_SAME9_TRAINABLES_SHARED_ANCHOR_AND_FIT_ONLY_PREPROCESSING',historical_claim_correction='Earlier CLS+scores reliability heads already failed; only identical-head score-only input control is missing',unproven_review=['No CLS benefit measured','No new predictor trained','No independent generalization','One frozen8D encoding only','Effective capacity and total frozen storage not identical'],training_updates=0,optimizer_instances=0,original_model_forward=0,gradient_calls=0,DEV79=False,Test=False,training_launch_allowed=False,no_next_experiment=True))
inputs={**c['source_SHA256'],**receipt['source_SHA256']}
for p in sorted(P.rglob('*')):
    if p.is_file() and '__pycache__' not in p.parts and p.name!='SHA256SUMS.txt':inputs[str(p)]=sha(p)
write(P/'SHA256SUMS.txt','\n'.join(f'{h}  {p}' for p,h in sorted(inputs.items()))+'\n')
print(json.dumps(dict(state='PREPARED_AND_INDEPENDENTLY_REVIEWED',manifest_entries=len(inputs),no_training=True),ensure_ascii=False))
