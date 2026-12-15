from pathlib import Path
import sys,csv,json,hashlib
sys.dont_write_bytecode=True
O=Path(__file__).resolve().parent
def rows(n):
    with (O/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def j(n):return json.loads((O/n).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def wc(n,rr):
    assert rr
    with (O/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
data=rows('metrics_comparison.csv');cls=rows('per_class_metrics.csv');records=rows('per_record_probabilities.csv')
def metric(sub,name):return next(r for r in data if r['subset']==sub and r['model']==name)
def cm(sub,name,cl):return next(r for r in cls if r['subset']==sub and r['model']==name and r['class_name']==cl)
cases=[]
for r in records:
    if r['subset']!='internal122' or r['R2_pred']!=r['true_class'] or r['HALF_FUSION_pred']==r['true_class']:continue
    row={k:r[k] for k in ['record_id','true_class','ANCHOR_pred','CANDIDATE_pred','R2_pred','HALF_FUSION_pred']}
    for model in ['ANCHOR','CANDIDATE','R2','HALF_FUSION']:
        p={c:float(r[model+'_prob_'+c]) for c in ['no_amd','dry_amd','pcv','wet_amd']}
        wrong=max((c for c in p if c!=r['true_class']),key=lambda c:p[c])
        row[model+'_true_probability']=p[r['true_class']]
        row[model+'_strongest_wrong']=wrong
        row[model+'_true_margin']=p[r['true_class']]-p[wrong]
    cases.append(row)
assert len(cases)==5
wc('R2_extra_correct_cases.csv',cases)
table=[]
desc={'TWO_MODULE_BASELINE':'两模块基线','ANCHOR':'固定锚点','CANDIDATE':'固定候选','R2':'R2病例选择','HALF_FUSION':'固定50%概率融合'}
for sub,cn in [('fit488','拟合488'),('internal122','内部122')]:
    for name in desc:
        r=metric(sub,name)
        table.append('|'+ '|'.join([cn,desc[name],r['correct']]+[f'{float(r[k])*100:.6f}' for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']])+'|')
case_table=[]
for r in cases:case_table.append(f"|{r['record_id'].split(',')[0]}|{r['true_class']}|{r['ANCHOR_pred']}|{r['CANDIDATE_pred']}|{r['HALF_FUSION_pred']}|{r['R2_pred']}|{r['HALF_FUSION_true_margin']:.9f}|{r['R2_true_margin']:.9f}|")
report=f'''# 当前固定动作对的等权概率融合：零训练对照报告

## 结论

**本轮关键简单参照已补齐：固定50%概率融合没有复现R2的内部收益。** 同一内部122条、同一固定锚点与候选，固定融合111正确；R2为116正确。R2相对固定融合纠正5条且新增错误0，mAP高0.477404个百分点，mAUC高0.169314个百分点，Macro-F1高5.428315个百分点。

这支持在本批内部开发数据上，已训练的病例选择整体策略比简单等权组合有额外价值。不能由此宣称新网络、新损失、所有固定融合均不如R2、统计显著或独立泛化。拟合集存在相反排序取舍，必须同时保留。

## 1. 预固定对象与构造

动作0为PROTECTED_ANCHOR，动作1为SCORES_PLUS_CLS_RAW，均为现有完整四类预测，不是直接CFP/OCT两个分支。与原R2共享完全相同的动作生成路径、样本ID、标签顺序及类别顺序no_amd、dry_amd、pcv、wet_amd。

只执行预先指定的lambda=0.5：

`p_half = 0.5 * softmax(logits_anchor) + 0.5 * softmax(logits_candidate)`。

各端点logits只转换为一次FP64概率；融合概率直接用于AP、AUC与argmax，**未再执行Softmax，没有把logits平均当作概率融合**。没有其他lambda、训练、校准、阈值选择或参数搜索。

历史single_label_metrics.py只有logits入口，因此在独立文件中逐项复用其混淆矩阵、Macro指标及mS2公式，新增显式概率评价入口；没有改动旧评价文件。先用全部端点核对新入口与原helper的完整指标，均一致，再直接评价融合概率。原始端点指标同时与历史CSV逐项吻合。

另用按并列分数组合计算的AP和正负样本对AUC独立复核全部结果，最大误差为{j('review_receipt.json')['independent_AP_AUC_max_error']:.3g}。这不是对融合概率再次Softmax或利用log转换后的近似排序。

## 2. 完整总体结果

全部指标为百分数，P、R、F1均Macro。两组都来自610条训练来源记录，内部122仅用于本次固定评价，并非独立患者验证。

|集合|方法|正确数|mAP|mAUC|mS2|P|R|F1|Accuracy|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

内部相对锚点：固定融合纠正4条、新增4条错误，净正确数不变；R2纠正5条、新增0条错误。R2相对固定融合是5条纠错、0条新错，不只是总数恰好多5。

拟合侧不能省略：固定融合453正确，R2为454；但固定融合mAP为98.577797%、mAUC为99.344592%，分别高于R2的98.470292%、99.262208%。R2相对固定融合纠正5条，同时新增4条错误，仅净多1条。故不能写R2在训练拟合和内部检查上全面支配固定融合。

## 3. 逐类结果及取舍

内部no_amd和dry召回两者均100%；PCV均25/29（86.206897%），PCV→wet均4条。wet召回从固定融合51/58（87.931034%）提高至R2的56/58（96.551724%）。R2的额外分类收益集中于wet，不能写成四类召回均改善，也不能宣称解决了PCV漏检。

内部dry精确率从融合80%到R2的100%，原因涉及其他疾病误报成dry的变化，不代表新增dry真阳性。完整四类AP、AUC、P、R、F1和混淆矩阵见per_class_metrics.csv，不用宏指标遮蔽类别差异。

拟合PCV召回：固定融合{float(cm('fit488','HALF_FUSION','pcv')['Recall'])*100:.6f}%，R2为{float(cm('fit488','R2','pcv')['Recall'])*100:.6f}%。这项退化与原R2拟合保护失败一致，本轮对照没有将其消除或改判为通过。

## 4. R2相对融合额外判对的5条

简表展示CFP路径以便阅读，完整CFP/OCT路径组、四类概率及全部610条变化均保留在CSV/NPZ。没有通过文件名推断患者、眼别或检查关系。

|CFP路径|真实类|锚点预测|候选预测|等权融合预测|R2预测|融合真类概率边际|R2真类概率边际|
|---|---|---|---|---|---|---:|---:|
{chr(10).join(case_table)}

边际为真类概率减去最强错误类概率，标签仅用于事后诊断。R2采用的是训练所得动作选择，不是依据这5条真标签临时挑分支。不能把这些结果解释成已识别病灶或临床模态可靠性。

## 5. 对第三模块证据的更新

已支持：整个第三模块复合路径相对两模块基线110→116；相对永远锚点111和永远候选111有额外分类收益；本轮又排除了当前固定等权概率组合直接复现该内部收益的可能性。因此此前“尚缺简单等权融合参照”的缺口在这一个固定权重上已经补齐。

仍不能支持：选择头架构或逻辑损失本身原创；候选条件输入单独有效；来源扩充与权重分配分别贡献多少；所有全局权重均无效；完整模块只有9参数；未见患者上的可靠保护。当前最后选择头就是普通线性模型，额外价值可以存在于任务适配与监督组织，但需与已有方法明确区分。

固定融合没有新增训练参数，R2最后选择头训练9参数；这不是容量严格相同的控制。它检验的是病例选择整体方案相对最简单组合的价值，不单独区分容量、输入与监督的效应。两种方案都依赖相同既有动作生成器，不能漏掉完整推理路径的成本。

## 6. 结论边界与停止

内部122已经多轮参与开发，上游已训练过610条，患者级映射仍未知；只支持开发阶段机制证据，不是完整链路OOF或独立泛化。dry只有19条唯一来源记录，内部4条，不作临床有效或统计显著主张。

本轮只测试lambda=0.5。不得据此推断其他固定权重或训练得到的全局融合都不如R2；也不为了找到更有利比较继续扫描lambda。原R2拟合侧完整保护失败结论不变，不能因新增一个有利参照而改写。

保留原R2、原缓存和全部历史实验；不自动替换模型，不启动新训练、不搜索其他权重、不自动进入下一项实验。固定概率融合不能复现当前116例的结论已经得到可复核支持，本轮完成后停止。

## 7. 产物与完整性

protocol.json；metrics_comparison.csv；per_class_metrics.csv；pairwise_contrasts.csv；per_record_probabilities.csv；R2_extra_correct_cases.csv；两集合probabilities.npz；review_receipt.json；source_manifest.csv；execution_log.json；SHA256SUMS.txt。

来源按历史SHA256核验，所有输入哈希前后不变。本轮零参数拟合、零模型前向、零梯度、零优化器、无GPU，不访问原图、79例或Test。原始概率数组可独立复算全部指标。
'''
with (O/'固定等权融合与R2对照报告.md').open('x',encoding='utf-8') as f:f.write(report)
verdict=dict(fixed_half_does_not_reproduce_internal_R2=True,
    R2_internal_extra_correct=5,R2_internal_extra_errors=0,
    exploratory_case_selection_value='SUPPORTED_AGAINST_THIS_FIXED_HALF_COMPARATOR',
    training_ranking_tradeoff=True,all_fixed_weight_inferiority='NOT_TESTED',
    new_architecture_or_loss_novelty='NOT_ESTABLISHED',independent_generalization='NOT_VERIFIED',
    no_auto_followup=True)
with (O/'evidence_update.json').open('x',encoding='utf-8') as f:json.dump(verdict,f,ensure_ascii=False,indent=2)
paths=set()
for r in rows('source_manifest.csv'):
    p=Path(r['path']);assert sha(p)==r['SHA256_before']==r['SHA256_after'];paths.add(p)
paths|={p for p in O.iterdir() if p.is_file() and p.name!='SHA256SUMS.txt'}
assert sha(O/'evaluate_fixed_half.py')==j('protocol.json')['script_SHA256']
with (O/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for p in sorted(paths,key=lambda p:str(p).lower()):f.write(sha(p)+'  '+str(p)+'\n')
print(json.dumps(dict(verdict=verdict,report=str(O/'固定等权融合与R2对照报告.md'),extra_cases=len(cases)),ensure_ascii=True))
