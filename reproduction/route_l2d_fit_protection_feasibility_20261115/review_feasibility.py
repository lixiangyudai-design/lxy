from pathlib import Path
from fractions import Fraction
import csv,hashlib,json
import numpy as np

O=Path(__file__).resolve().parent;P=O.parent/'route_l2d_candidate_conditioned_screen_20261115'
def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def read_rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def frac(x):return Fraction.from_float(float(x))
def dot(a,b):return sum((x*y for x,y in zip(a,b)),Fraction(0))
def wj(n,x):
    with (O/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(n,rr):
    with (O/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
c=read_json(P/'execution_protocol.json');src=c['sources'];t=load(src['prepared_training']);fit=load(P/'run/fit488_predictions.npz')
details=read_json(O/'feasibility_details.json');ids=t['R1_record_ids'];g=t['R1_gains'];X=t['R1_inputs'].astype(float);V=np.column_stack((X,np.ones(26)));S=g[:,None]*V
Sq=[[frac(x) for x in row] for row in S]
failed=set(details['missing_protected_cases']);rhsA=[Fraction(int(str(r) in failed)) for r in ids]
protected={r['record_id'] for r in read_rows(src['protected_IDs']) if r['subset']=='fit488'}
lookup={str(r):i for i,r in enumerate(fit['record_ids'])};y=fit['labels']
goodR=fit['R2_logits'].argmax(1)==y;goodA=fit['anchor_logits'].argmax(1)==y;goodP=fit['candidate_logits'].argmax(1)==y
required={str(r) for i,r in enumerate(fit['record_ids']) if goodR[i] or str(r) in protected}
required_choices={str(r) for i,r in enumerate(fit['record_ids']) if str(r) in required and goodA[i]!=goodP[i]}
mask=np.array([str(r) in required_choices for r in ids]);assert mask.sum()==22 and len(required)==459
certA=read_json(O/'A_MONOTONE_ALL26_STRICT_FIVE_certificate.json')
certB=read_json(O/'B_DECISION_PROTECT_AND_REPAIR_certificate.json')
certC=read_json(O/'C_ALL26_PREFERENCES_certificate.json')
assert certA['summary']['classification']=='EXACT_INFEASIBLE' and certB['summary']['classification']=='EXACT_FEASIBLE' and certC['summary']['classification']=='EXACT_INFEASIBLE'
for cert,rhs in [(certA,rhsA),(certC,[Fraction(1)]*26)]:
    lam=[Fraction(s) for s in cert['exact_values']]
    assert len(lam)==26 and min(lam)>=0
    assert all(sum((lam[i]*Sq[i][j] for i in range(26)),Fraction(0))==0 for j in range(9))
    assert dot(lam,rhs)==1
q=[Fraction(s) for s in certB['exact_values']];assert len(q)==9
assert all(dot(Sq[i],q)>=1 for i in range(26) if mask[i])

# Interpret the witness as a direction only for exact constraint accounting;
# never install it in a module, calculate classification logits, or evaluate122.
params=read_rows(P/'run/R2_parameters.csv')
old=[frac(np.float32(float(r['value']))) for r in params if r['name']=='decision.weight']+[frac(np.float32(float(r['value']))) for r in params if r['name']=='decision.bias']
d=[a-b for a,b in zip(q,old)]
monotonic=[]
for i,rid in enumerate(ids):
    change=dot(Sq[i],d)
    monotonic.append(dict(record_id=str(rid),gain=int(g[i]),required_for_protection=bool(mask[i]),one_of_missing5=str(rid) in failed,
        signed_preference_score_change_exact=str(change),nondecreasing=change>=0,
        interpretation='mathematical witness-direction constraint check, not new model prediction or performance'))
assert any(not r['nondecreasing'] for r in monotonic)
assert all(Fraction(r['signed_preference_score_change_exact'])>0 for r in monotonic if r['one_of_missing5'])
wc('witness_direction_monotonicity_checks.csv',monotonic)

case_proof=[]
for rid in sorted(required):
    k=lookup[rid]
    if goodA[k] and goodP[k]:proof='BOTH_FIXED_ACTIONS_CORRECT_NO_SELECTOR_CONSTRAINT'
    elif goodA[k]:proof='EXACT_NEGATIVE_SCORE_REQUIRED_KEEP_ANCHOR'
    elif goodP[k]:proof='EXACT_POSITIVE_SCORE_REQUIRED_ADOPT_CANDIDATE'
    else:raise AssertionError('Structural impossibility incorrectly omitted')
    case_proof.append(dict(record_id=rid,proof=proof,R2_current_correct=bool(goodR[k]),historical_protected=rid in protected))
wc('required_records_constraint_mapping.csv',case_proof)
dual=read_rows(O/'farkas_dual_support.csv')
optional=set(str(r) for r in ids)-required_choices
assert any(r['condition']=='C_ALL26_PREFERENCES' and r['record_id'] in optional for r in dual)
wj('review_receipt.json',dict(state='PASS_INDEPENDENT_EXACT_FRACTION_CERTIFICATES',
    A_exact_Farkas_verified=True,B_exact_feasible_witness_verified=True,C_exact_Farkas_verified=True,
    arithmetic='Exact rationals of storedFP32 inputs and gains, no floating tolerance used for final certificate claims',
    all459_required_records_mapped=True,both_actions_correct_no_constraints=sum(r['proof']=='BOTH_FIXED_ACTIONS_CORRECT_NO_SELECTOR_CONSTRAINT' for r in case_proof),
    actual_choice_constraints=22,required_adopt=8,required_keep=14,
    witness_direction_improves_missing5=True,witness_requires_some_nonmonotone_preference_margins=True,
    witness_is_not_a_deployed_or_evaluated_model=True,training_runs=0,updates=0,new_model_metrics=0,
    internal122_not_used=True,internal116_preservation='NOT_TESTED',AP_AUC_protection='NOT_TESTED',
    no_Test=True,no_DEV79=True,no_auto_followup=True))

dualB='\n'.join(f"| {n} | {v} |" for n,v in [('A：26条偏好边际全不降低＋严格改善5条','精确不可行'),('B：保留已有正确决策＋修复保护缺口','精确可行'),('C：26条偏好全部判对','精确不可行')])
conflict='\n'.join(f"| {r['condition']} | `{r['record_id']}` | {r['gain']} | {r['lambda_exact']} |" for r in dual)
nonmono=sum(not r['nondecreasing'] for r in monotonic)
doc=f'''# 病例级保护与纠错方向：训练侧可行性证书

## 一、最终结论

**当前9参数表示存在满足本轮“保留已有正确决策、修复缺失保护记录”的数学空间；但不存在让26条偏好边际全部不下降、同时改善5条缺失记录的共同方向。** 它也不能把全部26条动作偏好都分对。

因此，不能把“逐条损失都不变坏”与“最终类别决策受到保护”混为一谈。前者在这组输入上过强，后者仍可行。当前不必仅凭共同下降方向不存在就立即扩大网络，也不能据此认定实际训练或独立泛化已经成功。

本轮只求存在性及其证书：没有把见证向量装入模型、没有执行参数更新、没有对内部122条计算新分数或指标。R2原116/122保持为历史实测结果，未产生新的模型性能结果。

## 二、实际要求保护哪些记录

使用原fit488、固定anchor与固定候选，不换特征，不改零阈值。监督只来自训练侧真实标签和原保护清单。

- 原多参照保护并集：454条。
- R2当前正确：454条。
- 两者并集：459条，这是本次要求保持／恢复的目标集合，不是新模型正确数。
- 其中437条两种固定动作都正确，任何选择都不会改变其类别正确性，不需额外选择分数约束。
- 另22条需要明确选择：8条必须采用候选，14条必须保留anchor。
- 8条必须采用包含R2已经实现的6条纠错及尚未恢复的2条旧保护缺口；14条必须保留包含R2新增的3条错误。
- 没有“两个固定动作都错，却被要求纠正”的结构性不可能记录。

全部459条与约束映射保存于`required_records_constraint_mapping.csv`，没有仅挑选5条错误来求一个忽略其他正确记录的解。

## 三、三个条件分别是什么

设v_i=[x_i,1]，g_i为训练侧动作收益符号±1，选择器分数为v_i·θ。输入固定8维，θ含偏置共9个标量。

### A：全部偏好边际不降低

求方向d，使全部26条满足 `g_i v_i·d >= 0`，并使5条缺失记录满足 `g_i v_i·d >= 1`。

偏好边际增大等价于对应logistic损失减小。这里单位1只是严格可行性缩放约定，方向无任意范数上界，不是学习率或新阈值。

结果：**精确不可行**。不是求解器因有限方向界或某个步长选择而没找到。

### B：只保护正确决策并修复缺口

对22条必要选择约束，求仿射评分的存在性：采用记录分数为正，保留记录分数为负。统一写成 `g_i v_i·θ_star >= 1`。

有限记录、自由偏置下，正分数采用／非正保留的可行解可略移偏置形成严格正负间隔，再整体缩放到单位间隔。因此单位1不是在类别决策之外任意增加置信要求。

结果：**精确可行**。可将见证与保存R2状态的差作为一个数学方向；但本轮没有沿该方向走一步，没有优化最小扰动，也没有将其当作训练模型。

见证系数最大绝对值约24.86，系数大小取决于求解器找到的可行点。它不是最小范数解，不能据此保证很小的更新就能达到目标，也不能把其FP64/有理数证书当作部署FP32稳定性证明。

### C：全部26条偏好都正确

对全部12条有益、14条有害动作都要求正确正负选择。这比B还要求额外纠正4条本轮未纳入保护目标、且R2仍未采用的有益动作。

结果：**精确不可行**。当前固定输入与仿射头不能同时满足所有这些标签要求。该事实不等于输入没有任何作用，也不等于B的保护目标不可能。

| 条件 | 结果 |
|---|---|
{dualB}

## 四、为什么可行性结果可信

先由已有SciPy HiGHS求解，原始与对偶可行性容差固定为1e-9；没有扫描不同维度、特征或阈值。

之后使用Python Fraction，将保存FP32特征精确转为有理数，独立复核最终证书：

- B：见证满足全部22个必要不等式，最终判断未用浮点容差放宽。
- A、C：均得到非负Farkas乘子λ，精确满足 `Sᵀλ=0`、`bᵀλ=1`。若原约束成立，则乘以λ会推出0>=1，矛盾。因此不可行结论有精确证书，不只是软件状态。

活跃等式重构时的固定1e-7仅用于从数值解定位待重构等式；最后的有理数等式／不等式必须精确成立，不会因这个定位容差被判通过。

矛盾证书的非零支持记录、符号及精确系数见`farkas_dual_support.csv`，完整精确向量在每个条件的certificate JSON中。证书是数学见证，不是可部署权重或新检查点。

## 五、这对之前梯度失败意味着什么

上一轮的梯度归因显示：病例自身监督方向正确，其他记录可能通过共享参数损害它。此次进一步区分了两种要求：

1. 如果要求每条偏好损失都不能上升，就可能完全堵住恢复5条缺失记录的方向。
2. 如果只要求原正确类别决策保住，允许部分置信边际下降、部分损失增加，仍有满足目标的仿射评分。

复核B的见证方向时，发现{nonmono}条偏好边际会下降，但5条目标记录均获严格改善。这只是见证方向的约束核对，未生成新的类别预测或性能指标。它说明“置信程度下降”不等于“正确类别必定被破坏”。

因此，不建议下一步再次强求所有26条逐损失共同下降，也不应把全局PCGrad当成逐病例决策保护的等价物。有限步更新若要落实保护，应明确约束类别决策而非误用过强的损失单调条件。

## 六、当前证书没有证明什么

- 不保证mAP、mAUC或全部原指标包络。病例选用不同完整概率向量仍可能改变跨记录排序。
- 不保证内部122条原116正确和旧正确记录都保住；内部数据没有参与求解或见证评价。
- 不证明当前200步Adam能找到该区域，亦未重建Adam的历史状态。
- 不证明见证是小改动、稳定解或有独立泛化能力。
- 不把这次存在性求解包装成第三创新已经成立；约束学习本身也不能仅凭一个可行解宣称原创。

原完整保护仍是未通过。B只是“分类决策层面有可行空间”的证据，不是撤销原失败记录或替换基线的授权。

## 七、下一项最小验证建议

可以进入一个单独预先固定的受约束更新设计：保留原9参数表示、候选、划分与已有监督，明确要求训练侧必要决策约束成立，允许不导致错误翻转的置信变化。

在真正执行前，需固定有限步处理、数值验收和停止规则，并继续单独检查排序指标及内部收益。不能把当前数学见证直接送到内部122挑分数，也不能承诺不降低116。若受约束更新无法在有限精度下满足保护，应停止并保留该结果，不自动增加参数或扫描步长。

本轮未设计或运行该训练，没有写新的模型权重，至此停止。

## 八、文件与执行范围

`feasibility_summary.csv`、`feasibility_details.json`保存三个条件的实际状态；`primal_constraint_checks.csv`保存B的数值及精确残差；`farkas_dual_support.csv`保存A/C的不可行证书支持；`witness_direction_monotonicity_checks.csv`说明为何损失单调要求不同于决策保护。

`protocol.json`、`source_manifest.csv`、`execution_log.json`、`review_receipt.json`、`SHA256SUMS.txt`记录来源与范围。5次LP调用分别是3个固定条件及2份对偶证书，不是5次训练或参数搜索。未访问原图、79例或Test，原文件哈希不变。
'''
with (O/'病例保护与纠错可行性证书报告.md').open('x',encoding='utf-8') as f:f.write(doc)
manifest=read_rows(O/'source_manifest.csv')
for row in manifest:assert h(row['path'])==row['SHA256_before']==row['SHA256_after']
files={p.resolve() for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='SHA256SUMS.txt'}|{Path(row['path']).resolve() for row in manifest}
with (O/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for p in sorted(files,key=str):f.write(h(p)+'  '+str(p)+'\n')
print(json.dumps({'review':'PASS_EXACT_CERTIFICATES','A':'INFEASIBLE','B':'FEASIBLE','C':'INFEASIBLE',
    'witness_monotonicity_decreases':nonmono,'required_records':459,'updates':0,'internal_evaluation':False,
    'report':str(O/'病例保护与纠错可行性证书报告.md')},ensure_ascii=True))
