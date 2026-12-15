"""Cross-experiment saved-array/source analysis only; no torch/model execution."""
from pathlib import Path
import csv,datetime,hashlib,json
import numpy as np
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1];INPUTS={}
def raw(rel):
    p=ROOT/rel;b=p.read_bytes();INPUTS[str(p)]=hashlib.sha256(b).hexdigest();return b
def text(rel):return raw(rel).decode('utf-8-sig')
def read(rel):return json.loads(raw(rel))
def array(rel):
    raw(rel)
    with np.load(ROOT/rel,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def table(name,rows):
    with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def save(name,obj):
    with (OUT/name).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def sm(z):
    p=np.exp(z.astype('float64')-z.max(1,keepdims=True));return p/p.sum(1,keepdims=True)
classes=['no_amd','dry_amd','pcv','wet_amd']
latest='reproduction/msra_supcon_paired_screen_20261101/verified_download/'
summary=read(latest+'verification/summary.json');effect=read(latest+'verification/optimization_effect_analysis.json')
data={'START':array(latest+'CE_ONLY/validation_step0000.npz'),
      'CE_ONLY':array(latest+'CE_ONLY/validation_step0147.npz'),
      'CE_SUPCON':array(latest+'CE_SUPCON/validation_step0147.npz')}
y=data['START']['labels'];ids=data['START']['ids'];pred={k:v['mean'].argmax(1) for k,v in data.items()}
assert all(np.array_equal(v['labels'],y) and np.array_equal(v['ids'],ids) for v in data.values())
probs={k:sm(v['mean']) for k,v in data.items()};case_rows=[]
for i,rid in enumerate(ids):
    row=dict(record_id=str(rid),true_class=classes[y[i]],OCT_count=int(data['START']['counts'][i]))
    for key,v in data.items():
        scores=v['mean'][i].astype('float64');competitor=scores.copy();competitor[y[i]]=-np.inf
        row[key+'_pred']=classes[pred[key][i]]
        row[key+'_true_minus_wet_logit']=float(scores[y[i]]-scores[3]) if y[i]!=3 else 'NOT_APPLICABLE_TRUE_WET'
        row[key+'_true_minus_max_wrong_logit']=float(scores[y[i]]-competitor.max())
        row[key+'_p_wet']=float(probs[key][i,3])
    row['new_error_CE']=bool(pred['START'][i]==y[i] and pred['CE_ONLY'][i]!=y[i])
    row['corrected_CE']=bool(pred['START'][i]!=y[i] and pred['CE_ONLY'][i]==y[i])
    row['new_error_SC']=bool(pred['START'][i]==y[i] and pred['CE_SUPCON'][i]!=y[i])
    row['corrected_SC']=bool(pred['START'][i]!=y[i] and pred['CE_SUPCON'][i]==y[i])
    case_rows.append(row)
assert np.array_equal(pred['CE_ONLY'],pred['CE_SUPCON'])
assert sum(r['new_error_CE'] for r in case_rows)==6 and sum(r['corrected_CE'] for r in case_rows)==1
new_errors=[r for r in case_rows if r['new_error_CE']]
assert all(r['CE_ONLY_pred']=='wet_amd' and r['CE_SUPCON_pred']=='wet_amd' for r in new_errors)
table('本轮79例边界变化.csv',case_rows);table('本轮6例新增错误.csv',new_errors)
factor='reproduction/msra_scale_condition_control_20261031/verified_download/'
fact0=array(factor+'A_MSRA/validation_step0000.npz');fact1=array(factor+'A_MSRA/validation_step0147.npz')
for d in [fact0,fact1]:assert np.array_equal(d['ids'],ids) and np.array_equal(d['labels'],y)
factor_rows=[]
for state,d in [('Original_EI_identity_MSRA',fact0),('Trained_MSRA147',fact1)]:
    for kind in ['single','mean']:
        factor_rows.append(dict(state=state,input=kind,correct=int((d[kind].argmax(1)==y).sum()),N=79,
            scope='same A_MSRA run saved0/147; counts not independent replication or factorial significance test'))
table('输入利用与MSRA正确数对照.csv',factor_rows)
abmil=read('reproduction/ei_oct_abmil_single_screen_20261025/run_config.json')
attention=read('reproduction/ei_oct_abmil_single_screen_20261025/注意力权重分布摘要.json')
scale=read(factor+'verification/summary.json')
scale_effect=read(factor+'verification/conditional_effect_analysis.json')
deep='reproduction/ei_oct_deep_evidence_audit_20261025/'
bound=list(csv.DictReader(text(deep+'凸组合边界核验.csv').splitlines()))
errors=y!=pred['START'];multi=data['START']['counts']>1
assert int(errors.sum())==10 and int((errors & ~multi).sum())==5
bound_multi=[r for r in bound if int(r['K'])>1 and r['mean_prediction']!=r['true_class'] and r['strict_shared_competitor_dominates_true']=='True']
assert len(bound_multi)==3
route_report=text(deep+'EI多OCT均值池化深层瓶颈审计报告.md')
spatial=text('reproduction/msra_spatial_uniform_control_20261031/verified_download/verification/研究结论与解释边界.md')
ordinary=text('reproduction/msra_plain_bottleneck_control_20261030/verified_download/verification/研究结论与类别取舍.md')
uniform_metrics=text('reproduction/msra_spatial_uniform_control_20261031/verified_download/verification/comparison_metrics.csv')
demo=read('reproduction/demo_D2_mechanism_patient_audit_20261023/analysis.json')
demo_report=text('reproduction/demo_D2_mechanism_patient_audit_20261023/DeMo原始门控机制与患者级独立性审计报告.md')
train=[row.split('\t') for row in text('datasplit/mmc-amd_train_balance/anno.txt').splitlines() if row.strip()]
unique=dict(train);counts={c:sum(label==c for label in unique.values()) for c in classes}
assert counts==dict(no_amd=155,dry_amd=19,pcv=144,wet_amd=292)
ce_loss=list(csv.DictReader(text(latest+'CE_ONLY/training_losses.csv').splitlines()))
sc_loss=list(csv.DictReader(text(latest+'CE_SUPCON/training_losses.csv').splitlines()))
assert len(ce_loss)==len(sc_loss)==147
assert all(float(a['lr'])==float(b['lr']) for a,b in zip(ce_loss,sc_loss))
sources={rel:text(rel) for rel in ['nets/ei_fusion.py','nets/processor.py','nets/optimizer.py','data/dataset.py',
    'reproduction/smsa_patch_adapter.py','reproduction/msra_scale_condition_control_20261031/mean_validation.py']}
initial=read(latest+'CE_ONLY/initialization.json')
for rel in ['nets/ei_fusion.py','nets/processor.py','nets/optimizer.py','data/dataset.py','reproduction/smsa_patch_adapter.py']:
    assert INPUTS[str(ROOT/rel)]==initial['source_input_sha256']['/root/autodl-tmp/ei_reproduction_20261017/code/'+rel]
assert 'out_scores = out_scores.detach()' in sources['nets/ei_fusion.py']
assert 'route_feature = route_feature.detach()' in sources['nets/ei_fusion.py']
assert "random.sample(paths, 1)" in sources['data/dataset.py']
protocol=read('reproduction/msra_supcon_paired_screen_20261101/protocol.json')
facts=dict(factor_counts=factor_rows,latest_correct=summary['correct'],latest_changes=summary['changes'],
    wet_predictions={k:int((v==3).sum()) for k,v in pred.items()},new_errors_by_class={c:sum(r['true_class']==c for r in new_errors) for c in classes},
    new_errors_all_to_wet=True,baseline_errors=10,baseline_single_OCT_errors=5,
    baseline_multi_OCT_errors=5,nonnegative_pool_bound_multi_errors=3,
    ABMIL_attention_deviation=attention,unique_training_records_by_class=counts,
    current_LR=dict(steps=147,nonzero_steps=sum(float(r['lr'])>0 for r in ce_loss),first=float(ce_loss[0]['lr']),last_used=float(ce_loss[-1]['lr']),warmup_steps=147),
    no_new_model_execution=True,scope='posthoc descriptive diagnosis only; no inferred clinical causes')
save('证据汇总.json',facts)
matrix=[
 dict(issue='No module ever helped',level='REFUTED_AS_BLANKET_CLAIM',support='EI single66→MSRA single67; mean adds2 both before/after MSRA; D2 improves D0 58→65',limit='small reused validation; no stable independent benefit claim'),
 dict(issue='Shared additional fine-tuning shifts decisions toward wet',level='OBSERVED',support='CE-only and CE+SC both69→64, same79 predictions, wet predictions20→28;6new errors all dry/PCV→wet',limit='does not isolate optimizer/representation/head/router as unique cause'),
 dict(issue='Training auxiliary branches vs evaluating final mean fusion',level='MECHANISM_CONFIRMED_CAUSAL_ROLE_UNPROVEN',support='original detach; frozen head/router; random oneOCT training, allOCT mean validation',limit='intentional EI design, not automatic bug; no permission to remove detach or retrain'),
 dict(issue='Short screen tests warmup response only',level='CONFIRMED_LIMITATION',support='ABMIL,scale andSC147-step screen match147-step warmup; early zero layers delay inner learning',limit='does not justify automatic extension; uniform1470 endpoint62<selected14767'),
 dict(issue='Weighted pooling cannot create absent fixed-head evidence',level='PROVED_CONDITIONAL_BOUND',support='3of5 multiOCT baseline errors have strict shared negative margin for all OCT instances and CFP',limit='only fixed affine heads/features and shared nonnegative convex weights, not all possible feature modules'),
 dict(issue='Spatial/scale mechanism was not established as the main bottleneck',level='INFERENCE_SUPPORTED_BY_CONTROLS',support='spatial-uniform same79 labels; ABMIL nearuniform, scale gate nearuniform; no new corrections',limit='does not prove spatial information or dynamic attention universally useless'),
 dict(issue='SupCon geometry need not align with frozen classifier',level='MATHEMATICAL_POSSIBILITY_NOT_MEASURED_CAUSE',support='contrastive pair similarities invariant to common orthogonal rotation; fixed W*h scores need not be',limit='CE also anchors class directions; no measured actual rotation or unique failure attribution'),
 dict(issue='Unique class diversity remains imbalanced',level='FACT_RISK_NOT_CAUSAL_PROOF',support='dry19 vs wet292 unique; all classes292 balanced rows; missing patient map',limit='not more wet rows per balanced epoch; no proven leakage, mislabels or clinical lesion explanation'),
 dict(issue='Implementation never trained or metric bug',level='NOT_SUPPORTED_FOR_LATEST_VERIFIED_RUNS',support='source/state hashes, nonzero gradients, changed28 tensors/scores, paired inputs and independent metrics',limit='does not certify every historical file or every unseen code path')]
table('共同问题与证据等级.csv',matrix)
report='''## Material Passport
类型：已有源码、缓存、日志和逐样本分数的跨实验只读分析。日期：2026-11-01。模型前向0、反向0、更新0、新服务器任务0、Test访问0。

# 总判断

**不是已经证明“所有模块都没用”，而是我们多次改变了特征调制或证据加权，却没有证实这些正是当前错分的主要可修正原因；共同训练路径和评价路径又存在明确差异。** 最近的监督对比结果尤其表明：原有额外微调本身也会退化，新损失没有保护住原分类边界。

不能把所有失败统一归为一个根因，更不能把接口可用、梯度非零直接当作对症有效。以下区分测量事实与解释。

# 1. 先纠正“全都无收益”的印象

同一个A_MSRA受控运行保存的0/147步，可以得到：

| 状态 | 首张OCT | 多OCT均值 |
|---|---:|---:|
| 原EI，MSRA为恒等初始化 | 66/79 | 68/79 |
| 训练后的原MSRA147 | 67/79 | 69/79 |

均值在这两种状态下都净增加2例，MSRA在两种输入下都净增加1例。这只是当前记录的正确数对照，不是独立重复或统计显著的可加性结论；不把不同实验历史数值拼成因果证明。

多OCT均值真正改变了输入利用：原来只用首图的第二阶段现在利用全部候选。相较之下，ABMIL是在已有同一批特征上重新分配权重，动态尺度是在已有patch表示上调制。它们增加运算，不保证增加正确疾病证据。

DeMo也不是完全没学习：历史D2使D0从58/79到65/79，但仍未超过当时单OCT EI＋MSRA的67/79。该阶段输入/分类头不同于当前均值69/79基线，不横向混为同一训练协议。

# 2. 最强的近期证据：共同微调退化，而非SupCon单独导致

CE-only与CE+SupCon都从完全相同的MSRA起点69/79变为64/79；实际147个ID、标签和增强输入逐项相同，最终79例类别也全部相同。两组各纠正1例、新增6例错误、另1例从错误类变到另一错误类。

6例新增错误为2条dry、4条PCV，全部被判为wet；wet预测总数20→28。dry正确16→14、PCV17→13、wet16→17、no_amd保持20。完整真类—wet及真类—最强错误类logit边际见CSV，不只汇报成功样本。

新增损失确实改变全部28个MSRA参数张量和分数，不能说没有执行。但没有改变最终分类决定，也没有防止共同退化。因此：**不能把这次下降全归于监督对比梯度冲突；没有SupCon的对照同样下降。** 具体是哪层表示、固定头、路由或采样造成，还没有被隔离。

# 3. 一个共同机制限制：优化分支，不直接优化最终均值融合分类

`nets/ei_fusion.py:124`截断路由特征梯度，`:129`截断被融合的分支分数。当前原路由、分类头和骨干又被冻结。实际训练MSRA/ABMIL的主要信号来自第二阶段分支辅助CE；最终融合CE并不直接给这些参数反馈。监督对比新增的则是各自CLS几何约束。

而最终选择看的，是全部OCT均值后、经过原分类头和原路由的最终预测。当前训练通常随机抽1张OCT、带增强；均值验证使用全部候选、固定第一阶段首图，ABMIL使用固定缓存又有不同训练设置。因此，降低训练分支CE或类内距离，并不等于改善最终bag融合的正确类别。

这项差异是源码与梯度实测确认的事实；**它是否是每个候选失败的主要原因仍未验证**。detach可能是有意设计，不能据此认定EI程序有错，也不自动删除detach、解冻全部参数或重做已有梯度连接实验。

# 4. 预算判断必须纠正：147步是warmup筛查，不是收敛能力比较

ABMIL、动态尺度以及本次SupCon都保留了50epoch、7350步的日程，但只跑147步，恰好只覆盖147步warmup。首步学习率0，随后逐渐上升；零初始化升维/打分末层还会延迟内部参数的有效学习。

ABMIL验证注意力最大偏离均匀值约0.003481，动态尺度最大偏离0.25约0.000631；它们确实学习并影响分数，但在短筛查里调制幅度有限、没有新增分类纠错。不能把“训练完成147步”写成“方法已充分优化仍无用”。

这也是此前推进中需要纠正的实验判断：保持原完整日程可以保证同预算公平，却不能同时证明新模块训练充分。接口与梯度预检仅排除接线错误；我此前把它们作为进入训练的依据时，对问题针对性和筛查能力的强调还不够。

但反过来也不能用“训练短”解释所有失败或默认续训。原MSRA早期已经有改善；空间均匀对照完整1470步的终点为62/79，反而低于147步的67/79。延长预算既可能增加作用，也可能增加退化，当前不执行追加。

# 5. 多数聚合改造没有跨过当前可表达边界

当前均值剩10条错误，5条只有一张OCT，不能通过多图选权解决。另外5条多图错误中，3条满足已有固定头下的共同负边际条件：每张OCT以及CFP对于某个关键错误类，都比真类得分高。

若只对这些固定特征/仿射头做非负归一化、四类共享的实例和模态加权，负边际的凸组合仍为负，无法使真类战胜该竞争类。这里有数学限制；不是说新表示、非线性模块或新分类边界永远无法改善。

另2条存在可用真类证据被折中的现象，但正确记录也会出现图间分歧；没有证据说明未知标签时应该选哪张图。不能由“图像不同/存在冲突”直接推导出“注意力一定能选对”。

# 6. 机制假说本身仍不够扎实

取消MSRA空间位置增益差异、保留全部参数后，79例类别与原MSRA完全相同。普通瓶颈的类别取舍又不同。因此我们只能说某种适配/调制有用，不能证明当前主要缺的是精细空间定位，也不能认定只是参数数量的作用。

据此再增加“跨模态动态尺度”或其他空间注意力，可能重复了原INT、Transformer、MSRA已经具备的部分功能。这是受反例支持的解释，不是已证明所有注意力都冗余。

监督对比同样有针对性缺口：同类更紧凑不保证冻结分类头判对。对所有h同时作正交变换R，归一化内积型对比损失不变，但固定分类器W的W·R·h通常会变。该数学例子说明SupCon本身不锚定原分类器的类别方向；原CE仍然起锚定作用。本次没有观察实际旋转，也不能把它当唯一失败机制。

# 7. 数据证据限制是真实的，但不能当万能解释

610条唯一训练记录：no_amd155、dry19、PCV144、wet292。平衡后每类292行，只平衡了出现次数，没有平衡独立病例多样性。所以不能说“batch里wet行数更多造成偏wet”，也不能说dry重复到292就已有292种病例。

这会带来小样本适配和类内对比的风险，但当前没有证明样本量就是唯一原因，更没有证实标签错误、设备纹理学习或患者泄漏。患者映射缺失属于无法核实，不是泄漏已发生。

79例中1例约1.27个准确率百分点；PCV/dry每类20例，1例就是5个召回百分点。该验证集被多轮开发使用，微小排名变化或一两例纠错不应当作稳定规律。当前统一Softmax与Macro口径、独立复算和版本核验已通过，不支持用“指标算错/模块完全没接上”解释最近两轮结果。

# 8. 最终判断和下一步边界

最有证据支持的共同问题是：**在已经选择过的强基线上，主要由辅助分支目标驱动的额外适配，未稳定保护最终均值融合的dry/PCV分类边界；一些候选还只改变已有证据权重，或只在warmup中形成很小调制。** 这比“模块都没用”更准确。

下一步不应默认换模块，也不应自动加长训练。应先解释共同的CE-only退化：现在已有最终分数可以确认边界向wet偏移，但本轮终点没有完整保存两路在线CLS、各分支logits及路由输出，不能从融合输出唯一反推是哪一部分引起。需要这些同源中间量，才能区分表示漂移、固定分类头响应和路由变化的相对作用。此处列的是证据缺口，不在本轮补推理或启动新实验。

即使补到分解，也只是算术/干预证据，不直接证明长期训练因果；未来改变训练目标或分类头，仍需单一变量、同起点同预算和独立于本次反复开发数据的评价安排。保留现有MSRA＋均值基线，本轮只读分析完成后停止。
'''
with (OUT/'为什么新增模块缺少收益_跨实验分析.md').open('x',encoding='utf-8') as f:f.write(report)
fallacies=[
 ('Simpson','CAUTION','ranking vs classification and class recalls separated; no pooled heterogeneous trial effect'),
 ('Ecological','CHECKED','record counts not patient counts; class averages not individual mechanisms'),
 ('Berkson','LIMITATION','selected/reused development cases cannot represent general population'),
 ('Collider','NOT_TESTED','no new covariate model or causal adjustment'),
 ('Base_rate','LIMITATION','balanced small development set not clinical prevalence'),
 ('Regression_to_mean','CAUTION','starting checkpoint selected on development data; paired CE-only contrast retained'),
 ('Survivorship','CHECKED','failed/no-benefit candidates and harms included'),
 ('Look_elsewhere','CAUTION','many previous candidates; no new p-values or significance claims'),
 ('Forking_paths','CHECKED','no new weights, thresholds, samples or hyperparameters fitted'),
 ('Correlation_causation','CHECKED','mechanism facts separated from causal hypotheses; no unique cause claim'),
 ('Reverse_causality','CHECKED','no disease-causal interpretation from logits/attention')]
table('解释谬误自审.csv',[dict(item=a,status=b,note=c) for a,b,c in fallacies])
for path,h in INPUTS.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
table('输入来源与SHA256.csv',[dict(path=p,sha256=h,unchanged_after=True) for p,h in INPUTS.items()])
save('完成状态与自审.json',dict(state='COMPLETED_READ_ONLY_ANALYSIS',time=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
    source_review='read actual arrays, source and recorded artifacts; protected local source hashes match current run',
    logic_review='same-score endpoint effects separated from hypotheses; different protocols not pooled; all new errors accounted',
    unverified_review='no unique cause, feature/clinical lesion interpretation, patient leak or full-method ineffectiveness claim',
    fallacy_scan='11/11 reviewed',actual_input_files=list(INPUTS),model_forwards=0,backwards=0,updates=0,new_server_tasks=0,test_access=0,
    no_followup_experiment=True))
with (OUT/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for p in sorted(OUT.iterdir()):
        if p.is_file() and p.name!='SHA256SUMS.txt':f.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n')
print(json.dumps(dict(state='COMPLETED_READ_ONLY_ANALYSIS',factor_counts=factor_rows,wet_predictions=facts['wet_predictions'],new_errors_by_class=facts['new_errors_by_class'],fixed_head_bound_multi=3,inputs=len(INPUTS)),ensure_ascii=False))
