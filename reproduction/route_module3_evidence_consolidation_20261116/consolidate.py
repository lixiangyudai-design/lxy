"""Evidence consolidation only: no training, no new candidate or parameter search."""
from pathlib import Path
from datetime import datetime,timezone
import sys,csv,json,hashlib,time
sys.dont_write_bytecode=True
import numpy as np
from single_label_metrics import evaluate,CLASS_NAMES
O=Path(__file__).resolve().parent;B=O.parent;START=time.perf_counter();READS={};PINS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reg(p):
    p=Path(p);h=sha(p)
    if p in READS:assert READS[p]==h
    READS[p]=h;return p
def j(p):return json.loads(reg(p).read_text(encoding='utf-8-sig'))
def rows(p):
    with reg(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def wj(n,x):
    with (O/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(n,rr):
    assert rr
    with (O/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
folders=['route_module3_closeout_validation_20261114','route_l2d_fixed_action_screen_20261115',
    'route_l2d_candidate_conditioned_preparation_20261115','route_l2d_candidate_conditioned_screen_20261115',
    'route_l2d_action_loss_data_audit_20261115','route_score_cls_matched_screen_20261115',
    'route_score_cls_matched_preparation_20261115','route_l2d_unconstrained_matched_control_20261116',
    'route_l2d_decision_protection_run_20261115','route_l2d_sameclass_output_guard_20261116']
for folder in folders:
    manifest=B/folder/('SHA256SUMS_FINAL.txt' if folder=='route_l2d_sameclass_output_guard_20261116' else 'SHA256SUMS.txt')
    for line in reg(manifest).read_text(encoding='utf-8').splitlines():
        h,p=line.split('  ',1);PINS[str(Path(p).resolve())]=h
def check(p):
    p=reg(p);assert sha(p)==PINS[str(p.resolve())],p;return p
def load(p):
    with np.load(check(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
reports=[('route_l2d_candidate_conditioned_screen_20261115','候选条件输入与补充监督匹配实验报告.md'),
    ('route_l2d_action_loss_data_audit_20261115','L2D动作选择损失与数据要求审查.md'),
    ('route_score_cls_matched_screen_20261115','分数与CLS匹配对照实验报告.md'),
    ('route_module3_closeout_validation_20261114','第三模块收口核验报告.md'),
    ('route_score_cls_matched_preparation_20261115','冻结CLS核验与匹配对照准备报告.md')]
for folder,name in reports:check(B/folder/name)
SRC=B/'route_l2d_candidate_conditioned_screen_20261115'
PRE=B/'route_l2d_candidate_conditioned_preparation_20261115'
H=B/'route_module3_closeout_validation_20261114'
for p in [SRC/'selector.py',SRC/'run_fixed_two_v2.py',PRE/'candidate_input.py',
          PRE/'matched_protocol.json',SRC/'execution_protocol.json',SRC/'run/protection_gates.json',
          B/'route_l2d_action_loss_data_audit_20261115/sources/official_losses.py',
          B/'route_score_cls_matched_screen_20261115/matched_readout.py']:
    check(p)
metrics=[];perclass=[];pairs=[];samples=[];facts={}
models_order=['TWO_MODULE_BASELINE','GLOBAL_CONSTANT_LEGACY','AFFINE_LEGACY','ANCHOR',
    'FIXED_CANDIDATE','R0','R1','R2','UNCONSTRAINED_CONTINUATION','CONSTRAINED_CONTINUATION',
    'UNCONSTRAINED_GUARDED','CONSTRAINED_GUARDED']
for subset,n in [('fit488',488),('internal122',122)]:
    h=load(H/f'completion/{subset}_terminal_predictions.npz')
    z=load(SRC/f'run/{subset}_predictions.npz')
    r0=load(B/f'route_l2d_fixed_action_screen_20261115/run/{subset}_predictions.npz')
    u=load(B/f'route_l2d_unconstrained_matched_control_20261116/run/{subset}_predictions.npz')
    c=load(B/f'route_l2d_decision_protection_run_20261115/run/{subset}_predictions.npz')
    g=load(B/f'route_l2d_sameclass_output_guard_20261116/{subset}_counterfactual_outputs.npz')
    ids=z['record_ids'];y=z['labels'];assert len(ids)==n and len(set(ids))==n
    for a in [h,r0,u,c,g]:assert np.array_equal(ids,a['record_ids']) and np.array_equal(y,a['labels'])
    assert np.array_equal(z['anchor_logits'],h['MLP_SEED0_REFERENCE_logits'])
    arrays=dict(TWO_MODULE_BASELINE=h['BASELINE_logits'],GLOBAL_CONSTANT_LEGACY=h['GLOBAL_CONSTANT_REFERENCE_logits'],
        AFFINE_LEGACY=h['AFFINE_CONTROL_SEED0_logits'],ANCHOR=z['anchor_logits'],FIXED_CANDIDATE=z['candidate_logits'],
        R0=r0['logits'],R1=z['R1_logits'],R2=z['R2_logits'],UNCONSTRAINED_CONTINUATION=u['constrained_logits'],
        CONSTRAINED_CONTINUATION=c['constrained_logits'],UNCONSTRAINED_GUARDED=g['UNCONSTRAINED_GUARDED_logits'],
        CONSTRAINED_GUARDED=g['CONSTRAINED_GUARDED_logits'])
    mm={}
    for name in models_order:
        a=arrays[name];m=evaluate(a,y)['metrics']['softmax'];mm[name]=m
        metrics.append(dict(subset=subset,model=name,correct=int((a.argmax(1)==y).sum()),
            **{k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']}))
        for k,cn in enumerate(CLASS_NAMES):perclass.append(dict(subset=subset,model=name,class_name=cn,
            n=m['class_support'][k],AP=m['class_AP'][k],AUC=m['class_AUC'][k],Precision=m['class_precision'][k],
            Recall=m['recall'][k],F1=m['class_F1'][k],confusion_matrix_row=json.dumps(m['confusion_matrix'][k])))
    comparisons=[('TWO_MODULE_BASELINE','R2'),('ANCHOR','R2'),('FIXED_CANDIDATE','R2'),
        ('GLOBAL_CONSTANT_LEGACY','R2'),('AFFINE_LEGACY','R2'),('R0','R1'),('R1','R2')]
    for left,right in comparisons:
        lp=arrays[left].argmax(1);rp=arrays[right].argmax(1)
        pairs.append(dict(subset=subset,reference=left,comparison=right,
            corrected=int(((lp!=y)&(rp==y)).sum()),new_errors=int(((lp==y)&(rp!=y)).sum()),
            mAP_delta=mm[right]['mAP']-mm[left]['mAP'],mAUC_delta=mm[right]['mAUC']-mm[left]['mAUC'],
            F1_delta=mm[right]['F1']-mm[left]['F1']))
    for i,rid in enumerate(ids):
        row=dict(subset=subset,record_id=str(rid),true_class=CLASS_NAMES[y[i]])
        for name in models_order:row[name+'_pred']=CLASS_NAMES[arrays[name][i].argmax()]
        samples.append(row)
    facts[subset]=dict(records=n,IDs_labels_aligned=True,R2_correct=int((arrays['R2'].argmax(1)==y).sum()))
wc('existing_results_recomputed.csv',metrics);wc('per_class_existing_results.csv',perclass)
wc('benefit_pairwise_evidence.csv',pairs);wc('existing_per_record_predictions.csv',samples)
# A mathematical equivalence check, not fitting or deploying a different head.
v=load(PRE/'prepared/current_candidate_views_ZERO_UPDATE.npz')
s=load(PRE/'prepared/fixed_scaling_NOT_TRAINED_WEIGHTS.npz')
theta=np.array([float(r['value']) for r in rows(check(SRC/'run/R2_parameters.csv'))])
x=v['R1_R2_candidate_conditioned'];raw=v['raw_view'];mu=s['fit_mean'];scale=s['fit_scale'];helm=s['Helmert']
assert np.array_equal(((raw-mu)/scale).astype(np.float32),x)
slope=theta[:8]/scale;intercept=theta[8]-mu@slope
def prob(a):
    e=np.exp(a.astype(float)-a.astype(float).max(1,keepdims=True));return e/e.sum(1,keepdims=True)
raw10=np.column_stack((prob(v['anchor_logits']),prob(v['fixed_candidate_logits']),raw[:,-2:]))
coeff10=np.r_[helm@slope[:3],helm@slope[3:6],slope[6:]]
folded=raw10@coeff10+intercept
unquantized=((raw-mu)/scale)@theta[:8]+theta[8]
assert np.max(np.abs(folded-unquantized))<1e-12
saved=np.empty(610)
for subset,key in [('fit488','fit_indices'),('internal122','internal_indices')]:
    a=load(SRC/f'run/{subset}_predictions.npz');assert np.array_equal(v['record_ids'][v[key]],a['record_ids'])
    saved[v[key]]=a['R2_score']
equiv=dict(model_is_affine_on_fixed_representation=True,learned_parameters=9,
    raw10_score_equivalence_FP64_max_error=float(np.abs(folded-unquantized).max()),
    saved_FP32_vs_folded_FP64_max_error=float(np.abs(saved-folded).max()),
    hard_action_disagreements_on_existing610=int(((saved>0)!=(folded>0)).sum()),
    no_new_weights_installed=True,no_new_metrics_from_folded=True,
    precision_note='The algebra uses real/FP64 arithmetic; do not claim FP32 bitwise equivalence or unseen-record agreement.')
wj('affine_equivalence_check.json',equiv)
technical=[
 dict(component='Final head',actual='Linear8to1+bias,9 scalars',difference='None versus ordinary linear selection on same inputs',status='NO_NEW_ARCHITECTURE',source=str(SRC/'selector.py')+':8-19'),
 dict(component='Input',actual='Two4-class probabilities mapped by fixed Helmert4x3 plus twoCFP route weights,fit-only standardization',difference='Candidate-aware engineered input; fixed transform is affine, not learned cross-modal interaction',status='TASK_ADAPTATION_EXTRA_VALUE_NOT_ISOLATED',source=str(PRE/'candidate_input.py')+':14-33'),
 dict(component='Objective',actual='Weighted softplus(-gain*score),gain=correct1-correct0;only non-ties',difference='Standard binary/pairwise logistic objective; no new loss',status='NO_NEW_LOSS',source=str(SRC/'run_fixed_two_v2.py')+':40-81'),
 dict(component='Actions',actual='Choose complete frozen anchor or complete frozen SCORES_PLUS_CLS_RAW correction',difference='Different from modal weighting and jointK+J expert deferral',status='SPECIFIC_PROBLEM_ADAPTATION',source=str(PRE/'matched_protocol.json')),
 dict(component='Supervision',actual='26 to109 preferences82 IDs with per-record duplicate handling and fixed positive/negative total mass',difference='Exploratory R2-R1 benefit; source coverage and weights jointly changed',status='BEST_SUPPORTED_COMPOSITE_MECHANISM_HYPOTHESIS',source=str(PRE/'matched_protocol.json')),
 dict(component='Zero initialization',actual='Zero score, tie keeps anchor',difference='Initial output equivalence only, no guarantee of later correctness/calibration',status='ENGINEERING_SAFEGUARD',source=str(SRC/'selector.py')+':9-19'),
 dict(component='Whole-module cost',actual='Final selection has9 trainable scalars, but inference also needs both prior action generators',difference='Anchor includes legacy route correction; RAW candidate includes earlier CLS-context correction and frozen projections',status='FULL_INCREMENTAL_COST_NOT_AUDITED_DO_NOT_REPORT9_AS_TOTAL',source=str(B/'route_score_cls_matched_screen_20261115/matched_readout.py'))]
wc('technical_difference_matrix.csv',technical)
comparability=[
 dict(contrast='R2 vs no-third baseline',status='DIRECT_CACHED_OUTPUT_COMPARISON',what='Increment of entire composite path on same records',limit='Contains anchor construction and RAW proposal; not selector-only effect or independently evaluated performance'),
 dict(contrast='R2 vs always-anchor/candidate',status='AVAILABLE_SAME_FIXED_ACTIONS',what='Whether case selection exceeds always taking either action',limit='Not a matched trained global mixture or universal reliability proof'),
 dict(contrast='R2 vs R1',status='MATCHED_INPUT_HEAD_OPTIMIZER_BUDGET',what='Combined expanded-supervision setting',limit='Coverage/action source/per-record weight allocation changed together'),
 dict(contrast='R1 vs R0',status='SAME_HEAD_COUNT_AND26_PREFERENCES',what='Input-family change',limit='Different representations/scaling/effective function family;112 internal vs114, no classification benefit'),
 dict(contrast='R2 vs ordinary linear selector',status='NOT_A_SEPARATE_EXPERIMENT',what='Current R2 IS ordinary linear selector',limit='Duplicating identical code would not test a distinct mechanism'),
 dict(contrast='R2 vs current-pair fixed probability mixture',status='NOT_AVAILABLE_IN_CHECKED_ASSETS',what='Whether simpler full-output combination suffices',limit='Old79 EI+D2 fusion used different objects; cannot reuse as matched evidence'),
 dict(contrast='Legacy affine/constant vs R2',status='CONTEXT_ONLY_NOT_MATCHED',what='Shows old nonlinearity not necessary for its1correction',limit='Different objective/action system/calibration and updates; cannot prove current selector superiority attributable to architecture'),
 dict(contrast='Three-module factorial ablation',status='NOT_AVAILABLE_AS_A_COMPLETE_MATCHED_DESIGN',what='Interactions and isolated third-module effect',limit='Current frozen assets only directly compare third addition conditional on MSRA+second module')]
wc('comparison_qualification.csv',comparability)
scope=[dict(item='Prediction source',status='UPSTREAM_TRAINING_IN',evidence='Frozen upstream models saw all610;fit488/internal122 is only downstream fitting partition'),
 dict(item='Internal evaluation',status='REUSED_DEVELOPMENT',evidence='Repeatedly inspected122,not untouched independent evaluation'),
 dict(item='Patient-eye-exam mapping',status='UNKNOWN',evidence='Reuse prior verified audit gap; no raw-image or metadata rescan this turn'),
 dict(item='dry sample support',status='LIMITED',evidence='19 unique610 records;fit15/internal4;oversampling is not new cases'),
 dict(item='R2 internal protection',status='PASS_OLD_INTERNAL_CONTRACT',evidence='116 correct,5 corrections0 new errors vs anchor;all additional internal corrections wet'),
 dict(item='R2 full original contract',status='FAIL_FIT_SIDE',evidence='3new anchor errors and5historical protection holes;precommitted rule unchanged'),
 dict(item='Innovation definition',status='SEPARATE_FROM_CONTRACT',evidence='Full training protection is a project acceptance rule,not universal publication necessity;failure cannot be rewritten as pass'),
 dict(item='Independent novelty assessment',status='NOT_ESTABLISHED',evidence='Representative L2D reviewed,not an exhaustive novelty search;current head/loss standard'),
 dict(item='Full inference cost',status='NOT_FULLY_AUDITED',evidence='9 is final-head trainable count;two full action generators and frozen transforms must be included')]
wc('conclusion_scope.csv',scope)
wj('primary_literature_check.json',dict(checked_date='2026-11-16',
    paper='Learning to Defer to Multiple Experts: Consistent Surrogate Losses, Confidence Calibration, and Conformal Ensembles',
    primary_paper='https://proceedings.mlr.press/v206/verma23a.html',
    official_code='https://raw.githubusercontent.com/rajevv/Multi_L2D/3f2ad6bc93afdfd250faac21225f6b55074b6cf8/lib/losses.py',
    live_web_rechecked=True,local_snapshot=str(B/'route_l2d_action_loss_data_audit_20261115/sources/official_losses.py'),
    conclusion='Original jointly models classes and expert deferrals withSoftmax/OvA;ours frozen two-output preference selection,not same loss or calibration theorem',
    not_exhaustive_novelty_proof=True))
def mr(sub,name):return next(r for r in metrics if r['subset']==sub and r['model']==name)
table=[]
for name in models_order:
    r=mr('internal122',name)
    table.append('|'+ '|'.join([name,str(r['correct'])]+[f'{r[k]*100:.6f}' for k in ['mAP','mAUC','F1']])+'|')
def pr(left,right,sub='internal122'):return next(r for r in pairs if r['subset']==sub and r['reference']==left and r['comparison']==right)
basepair=pr('TWO_MODULE_BASELINE','R2');ancpair=pr('ANCHOR','R2')
report=f'''# 第三模块三项核心证据整理

## 总体结论

当前R2有真实、可复算的开发集收益，不能因额外续训未超过R2而否定整个第三模块。但当前最终头在数学和代码上就是普通线性动作选择器，损失是标准逻辑偏好损失；现有最强匹配证据支持补充动作监督设置，而不是新非线性结构、新注意力或新损失。因此：**应用增益有证据；独立技术新颖性未建立；独立泛化未验证。** 不自动训练，不追加结构。

本报告只整理已有源码、固定预测和审计，不运行原模型，不拟合新权重，不访问79例或Test，不将任何未做的对照填成结果。

## 一、技术差异：究竟实现了什么

动作0为冻结的PROTECTED_ANCHOR完整四类输出，动作1为冻结的SCORES_PLUS_CLS_RAW完整四类输出。它们不是直接的CFP/OCT两个独立分支。选择器不会重新融合图像特征，也不估计经校准的临床可靠性。

令两动作Softmax概率为p0、p1，各自CFP路由权重为g0、g1，H为固定4×3正交对比矩阵。输入为z=[p0H,p1H,g0,g1]，经冻结拟合集均值μ及标准差σ得到x=(z-μ)/σ。最终选择分数r=wᵀx+b，r>0采用动作1，否则保留动作0。

`selector.py:8-19`明确为Linear(8,1)，无额外非线性。固定对比与标准化可以代数吸收到线性系数和偏置中。因此不能主张“相对普通线性选择新增了网络机制”。本轮只用现有缓存进行仿射等价计算，没有安装、评价或保存折叠后的新模型。FP64代数最大误差为{equiv['raw10_score_equivalence_FP64_max_error']:.3g}；与实际保存FP32选择分数最大差为{equiv['saved_FP32_vs_folded_FP64_max_error']:.3g}；610条当前动作差异为{equiv['hard_action_disagreements_on_existing610']}。不据此宣称FP32逐值等价或新样本保证。

原训练使用gain=动作1是否正确−动作0是否正确，只在gain为±1的记录上计算加权softplus(-gain*r)。这是二元逻辑偏好监督，不是新的损失。零初始化加平局保留能保证初始复现锚点，但不保证训练后保护。

代表性已有工作：[Verma等，AISTATS2023](https://proceedings.mlr.press/v206/verma23a.html)及[作者固定提交损失代码](https://raw.githubusercontent.com/rajevv/Multi_L2D/3f2ad6bc93afdfd250faac21225f6b55074b6cf8/lib/losses.py)。本轮重新打开官方论文页与源码，结合本地固定快照确认：原方法包含类别预测及多专家转交，本项目则选择两套冻结完整输出。这是任务适配差异，不能直接继承原论文校准理论，更不能仅以换领域、换名称宣称原创。本轮不是全面新颖性检索。

最值得保留的方法要素是“候选条件输入＋正确性差监督＋多来源动作覆盖与去重复权重”的组合适配。但其技术独特性和各成分的必要性仍需分别判断，不能把组合本身当成原创证明。

**成本纠正：9仅是最后选择头的可训练参数。** 锚点本身已有早期路由修正，候选又依赖分数＋冻结CLS上下文读出。现有准备报告记录12368个冻结投影标量，早期锚点还有97参数读出。完整方法的推理存储、两个动作生成路径和缓存依赖不能忽略；本轮未重新测总参数、FPS或GPU开销，标为NOT_FULLY_AUDITED，不能写“整个第三模块仅9参数”。

## 二、收益来源：哪些对照已经支持

同一内部122条、统一Softmax指标及Macro-F1：

|方法|正确数|mAP%|mAUC%|Macro-F1%|
|---|---:|---:|---:|---:|
{chr(10).join(table)}

所有行从各自原始缓存重新计算；拟合集完整结果另存existing_results_recomputed.csv，逐类结果及混淆矩阵另存CSV。历史常量/仿射和新选择头不是完全匹配的训练对照，表格并列不等于消融因果归因。

### 有支持的部分

- 整个复合路径相对EI＋MSRA＋第二模块：内部110→116，逐记录纠错{basepair['corrected']}、新增错误{basepair['new_errors']}，mAP增加{basepair['mAP_delta']*100:.6f}个百分点，Macro-F1增加{basepair['F1_delta']*100:.6f}个百分点。整体存在开发集增益，不要求R2不断超过自己。
- 选择头及其既有动作路径相对永远保留锚点：111→116，纠错{ancpair['corrected']}、新增错误{ancpair['new_errors']}。固定候选单独采用也只有111；因此收益不是简单地永久换用候选。
- R1和R2使用同一输入、9参数头、优化器与200步预算。扩充监督设置后内部112→116，是本轮最直接的匹配机制证据。但拟合460→454，mAUC也低于R1，不能写全面优于。扩充同时改变记录覆盖、动作来源与按既定规则分配的每行权重，尚未分离它们的贡献。
- 原R2内部额外纠错均为wet；没有提高本批PCV或dry的召回率，不能写成四类均受益或已解决PCV误判。

### 不支持或不能直接借用的部分

- R0为病例状态8维、26条偏好；R1换为候选条件输入仍26条，内部114→112。新输入本身没有显示额外分类收益，不能将R2增益全部归给输入编码。
- 相同输入上的“普通线性选择器”就是当前实现，再训练一个同样线性头没有独立对照意义。
- 早期非线性与仿射同为111、相同纠错，不能将非线性说成必要；但它们与当前R2的任务和训练设置不同，也不能反向当成R2完全匹配的仿射控制。
- 同预算额外续训对照已完成：无约束116、病例约束111。固定配置中投影造成额外分类损害；继续训练本身也损害排序。不能再追加同样对照来重复确认。
- 输出恢复使无约束内部逐值回到R2，只有保持作用，没有新纠错；病例约束恢复后仍111。拟合恢复后mAP略降，不能包装成通用涨点机制。
- 旧79例EI与D2固定融合实验对象、划分、候选不同，不能用作当前R2的固定融合匹配证据。本次检查范围内没有当前同一锚点/候选的固定概率混合结果。

## 三、可靠范围：不能混用的结论

上游EI与MSRA已使用全部610条训练来源记录，488/122仅为后续小头拟合与内部检查划分。内部122已反复用于开发，不是完整链路OOF、独立患者评价或无偏泛化证明。记录—患者—眼别—检查映射沿用既有UNKNOWN，本轮没有重新扫图或声称解决。

dry全库19条唯一记录，其中拟合15、内部4；平衡采样不增加独立病例。内部5条纠错不能支持病灶机制或统计显著性。

原R2内部保护通过、拟合保护失败：有3条锚点原正确记录被损害，历史多参照并集还缺5条记录。原合同要求两侧均通过，失败必须保留。它是本项目预先固定的筛选要求，不能事后改判；但不是所有论文方法必须修好全部训练样本的普遍定义。

可以写：“在反复使用的内部开发记录上，固定动作选择及补充监督设置提高了净纠错，未新增相对锚点错误。”不能写：“9参数新网络稳定可靠、全面解决模态冲突、独立患者泛化已验证、第三独立创新已成立。”

## 四、真正缺什么，哪些不必重做

不必重做：均值池化、ABMIL、第一阶段替换、当前非线性对照、当前R1/R2、同预算无约束续训、同类别输出恢复。现有缓存已有足够的正反证据；不要为缺少可区分技术差异而重复训练相同线性头。

最小的尚缺简单参照是**当前同一锚点和候选的预先固定等权概率混合**，用于检验简单组合能否复现116及排序收益。只能作为下一步候选协议：λ固定0.5、不拟合、不网格搜索、不调用旧79例融合结果；本轮未执行。即使它被R2超过，也只能增强选择必要性证据，不能把标准线性头变成原创网络。

若要将“补充动作监督”作为核心贡献，另需核清它相对已有多来源/成对正确性学习的具体差异；当前R2-R1只支持整套扩充设置，不能把记录多样性与权重策略分别写成已验证贡献。可靠训练外来源及尚未反复开发的评价仍是更强主张的前提，不能靠当前122继续刷分补足。

完整三模块组合的因子消融与完整成本尚未齐备，标为NOT_AVAILABLE/NOT_FULLY_AUDITED。本轮不自动重训骨干或补8组消融。当前有条件增益不能代替所有模块交互已验证。

## 五、最终定位

1. 技术差异：任务适配可描述，当前核心头/损失并不新；独立新颖性NOT_ESTABLISHED。
2. 收益来源：整体比两模块基线有增益；R2-R1支持复合扩充监督；独立成分归因PARTIAL，普通线性比较本身不构成新的对照。
3. 结论边界：代码与数值证据可追溯，完整筛选仍失败，患者独立泛化未验证。

因此保留R2作为有收益的研究结果，可以如实组织为应用方法的组成部分；暂不足以把它写成已经完成验证的第三独立原创模块。不能以这一谨慎定位抹掉110→116的实际增益，也不能把整体涨点直接等同于关键机制原创。

本轮0训练、0前向、0反向、0参数更新，未访问79例和Test。所有旧文件哈希前后不变；新产物在独立目录。完成后停止。
'''
with (O/'第三模块三项核心证据审查报告.md').open('x',encoding='utf-8') as f:f.write(report)
wj('evidence_verdict.json',dict(technical_novelty='NOT_ESTABLISHED_STANDARD_LINEAR_HEAD_AND_LOGISTIC_LOSS',
    whole_composite_internal_gain='SUPPORTED_EXPLORATORY',supervision_mechanism='PARTIALLY_SUPPORTED_COMPOSITE_CHANGE',
    independent_generalization='NOT_VERIFIED',original_full_protection='FAIL_UNCHANGED',
    ordinary_linear_duplicate_control='UNNECESSARY_IDENTICAL_IMPLEMENTATION',
    minimum_missing_simple_comparator='FIXED_EQUAL_PROBABILITY_MIXTURE_SAME_CURRENT_ACTION_PAIR_NOT_RUN',
    no_new_training=True,no_new_candidate=True,no_new_protocol_acceptance_relaxation=True))
for p,h in READS.items():assert sha(p)==h,p
wc('source_manifest.csv',[dict(path=str(p),SHA256_before=h,SHA256_after=sha(p),unchanged=True) for p,h in READS.items()])
wj('execution_log.json',dict(command=f'D:/python/python.exe {__file__}',completed_utc=datetime.now(timezone.utc).isoformat(),
    elapsed_seconds=time.perf_counter()-START,inputs_read=[str(p) for p in READS],models_recomputed=12,subsets=2,
    no_training=True,optimizer=0,updates=0,model_forward=0,autograd=0,Test=False,DEV79=False,GPU=False,
    external_primary_pages_checked=['https://proceedings.mlr.press/v206/verma23a.html','https://raw.githubusercontent.com/rajevv/Multi_L2D/3f2ad6bc93afdfd250faac21225f6b55074b6cf8/lib/losses.py'],
    no_auto_followup=True))
paths=set(READS)|{p for p in O.iterdir() if p.is_file() and p.name!='SHA256SUMS.txt'}
with (O/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for p in sorted(paths,key=lambda p:str(p).lower()):f.write(sha(p)+'  '+str(p)+'\n')
print(json.dumps(dict(facts=facts,affine_equivalence=equiv,baseline_internal_pair=basepair,
    report=str(O/'第三模块三项核心证据审查报告.md')),ensure_ascii=True,indent=2))
