"""Independent probability/ranking review of saved fixed diagnostic outputs."""
from pathlib import Path
import json,csv,hashlib,datetime
import numpy as np
P=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,t):
    with p.open('x',encoding='utf-8') as f:f.write(t)
def save(p,x):write(p,json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
def metric(z,y):
    z=z.astype(np.float64);q=np.exp(z-z.max(1,keepdims=True));q/=q.sum(1,keepdims=True);pred=z.argmax(1);cm=np.zeros((4,4),dtype=int);np.add.at(cm,(y,pred),1)
    tp=cm.diagonal().astype(float);n=cm.sum(1);cols=cm.sum(0);rec=tp/n;pre=np.divide(tp,cols,out=np.zeros(4),where=cols>0);f1=np.divide(2*pre*rec,pre+rec,out=np.zeros(4),where=pre+rec>0);tn=len(y)-n-cols+tp;spec=tn/(len(y)-n);s2=np.divide(2*rec*spec,rec+spec,out=np.zeros(4),where=rec+spec>0)
    aps=[];aucs=[]
    for j in range(4):
        a=y==j;s=q[:,j];order=np.argsort(-s,kind='stable');v=s[order];t=a[order].astype(int);ends=np.r_[np.where(v[1:]!=v[:-1])[0],len(v)-1];cum=np.cumsum(t)[ends]
        aps.append(float(np.sum(np.diff(np.r_[0,cum])/t.sum()*cum/(ends+1))))
        pos=s[a];neg=s[~a];aucs.append(float(((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg))))
    return dict(mAP=float(np.mean(aps)),mAUC=float(np.mean(aucs)),mS2=float(s2.mean()),Precision=float(pre.mean()),Recall=float(rec.mean()),F1=float(f1.mean()),accuracy=float((pred==y).mean()),recall=rec.tolist(),class_AP=aps,class_AUC=aucs,confusion_matrix=cm.tolist())
c=read(P/'protocol.json');done=read(P/'results/execution_receipt.json');full=read(P/'results/metrics_full.json')
for p,h in done['source_SHA256'].items():assert sha(Path(p))==h,p
verified=[]
for sub in ['fit488','internal122']:
    with np.load(P/'results'/f'{sub}_fixed_ablation_outputs.npz',allow_pickle=False) as z:
        y=z['labels'];anchor=z['PROTECTED_ANCHOR_logits'].argmax(1)
        for scale in ['RAW','SAME_SAFE_K']:
            for name in c['interventions']:
                mt=metric(z[scale+'_'+name+'_logits'],y)
                for key,val in mt.items():assert np.allclose(val,full[sub][scale+'/'+name][key],rtol=0,atol=1e-14),(sub,scale,name,key)
                if scale=='SAME_SAFE_K' and sub=='internal122':assert np.array_equal(z[scale+'_'+name+'_logits'].argmax(1),anchor)
                verified.append(sub+'/'+scale+'/'+name)
with (P/'results/component_and_margin_details.csv').open(encoding='utf-8-sig') as f:details=list(csv.DictReader(f))
assert len(details)==610
for r in details:
    reconstructed=sum(float(r[k]) for k in ['score_term','CLS_term','common_bias','native_roundoff'])
    assert abs(reconstructed-float(r['full_delta']))<1e-12
review=dict(state='PASS_COMPONENT_IDENTITY_AND_INDEPENDENT_METRIC_REVIEW',completed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),verified_outputs=verified,delta_component_identity_max_tolerance=1e-12,metrics_tolerance=1e-14,safe_internal_class_predictions_equal_anchor=True,safe_fit_REMOVE_SCORE_TERM_new_errors=1,old_sources_unchanged=True,no_new_training=True,no_new_k=True,no_candidate_promotion=True)
write(P/'independent_review_receipt.json',json.dumps(review,ensure_ascii=False,indent=2))
with (P/'results/fixed_component_ablation_metrics.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
names={'FULL_SAVED':'完整已学读出','REMOVE_CLS_TERM':'去掉CLS项（同一权重）','REMOVE_SCORE_TERM':'去掉分数项（同一权重）'}
def table(sub):
    tt=['| 幅度 | 固定条件 | mAP% | mAUC% | Macro-F1% | 正确数 | 纠错/新增错误 |','|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['subset']!=sub:continue
        tt.append('| '+r['scale']+' | '+names[r['condition']]+' | '+' | '.join(f'{float(r[k])*100:.6f}' for k in ['mAP','mAUC','F1'])+f" | {r['correct_count']}/{488 if sub=='fit488' else 122} | {r['corrections']}/{r['new_errors']} |")
    return '\n'.join(tt)
report=f'''# CLS组保存权重的分数项与CLS项贡献审计

## Material Passport

- 时间：{done['completed_at']}。
- 范围：只读已保存的CLS组9参数权重和固定缓存，做代数拆分及预先固定的删除干预。
- 状态：完成、独立复算通过；没有模型实例、前向或训练，没有重新选择幅度。

## 结论

**局部抵消存在，但没有证据支持“只要去掉分数项，就能安全释放CLS收益”。** 固定保留CLS项和公共偏置时，内部纠正6例、同时新增7例错误，总正确数110/122，低于受保护锚点111/122。去掉CLS项则为108/122。两项结合在本次未校准条件下反而比任一固定删除条件正确数更高。

沿用原安全k后，完整、去CLS、去分数三种条件全部仍为111/122，无额外纠错，mAP/mAUC等于历史锚点。本轮没有将任何固定删除结果替换成正式模型。

## 1. 代数上怎样拆分

输入准备中，z_score与z_CLS都是只用拟合488条统计标准化后的固定8维投影。最终上下文为：

    z = (z_score + z_CLS - augmented_mean) / augmented_scale
    delta = w*z + b
          = score_term + CLS_term + common_bias

其中：

    score_term = (w/augmented_scale) dot z_score
    CLS_term = (w/augmented_scale) dot z_CLS
    common_bias = b - (w/augmented_scale) dot augmented_mean

FP64分解与历史FP32点积存在约6.8e-7以内的舍入残差，单独列出。固定删除条件使用历史原delta减去相应项，保留相同公共偏置与该数值残差。没有将偏置同时算进两个分量，也没有声称这种删除等于重新训练一个独立CLS头。

用历史原delta重建原读出，拟合和内部的路由、logits最大差均为0，类别逐项一致；分量与公共偏置及数值残差之和也独立复核。

## 2. 固定干预与输入限制

仅执行事前列明的3个条件：完整保存读出、去掉CLS项、去掉分数项。幅度只用已有未校准1与已有安全k={done['same_safe_k']:.17g}；没有给删除条件重新校准，更没有在验证标签上挑k、权重或阈值。

本轮是当前已学权重下的算术敏感性诊断。删除某项会改变输出分布，不等于该输入普遍无用，也不能替代重新训练的匹配对照。

## 3. 内部122条结果

{table('internal122')}

去CLS时mAP、mAUC高于完整未校准读出，但正确数降至108，Macro-F1也下降；不能只挑排序指标宣称去CLS更好。去分数时排序指标也提高，但仍新增7例错误，未达到保护要求。

安全k下三个条件指标相同，只说明当前分数排序和预测类别均未得到额外改善，不代表logits或概率逐值完全相同。

## 4. 拟合488条同时披露

{table('fit488')}

拟合集中，去掉分数项后沿用原安全k仍新增1例错误，正确数从451降至450，说明原安全系数不能自动保护改变后的分量结构；本轮未重新校准来消除此反例。训练输出仍不是OOF；内部122条也被反复用于开发，上游模型见过610条。以上均为描述性诊断，不是独立泛化或显著性结果。

## 5. 局部方向是否存在抵消

为避免只比较delta正负，本轮固定真实类别与锚点最强错误类别，计算锚点处分类边际对delta的一阶导数，再乘上各分量。

- 内部原错误11条：3条CLS项方向有利、分数项方向不利；2条两项都有利；6条两项都不利。
- 内部原正确111条：19条CLS项有利、分数项不利；21条分数项有利、CLS项不利；35条两项都有利；36条两项都不利。
- 因此，CLS项在57条原正确记录上对这一固定真类边际有负向局部作用；这不意味着57条都被判错。
- 拟合原错误37条中，同类“CLS有利、分数不利”仅7条，另外4条反向、6条共同有利、20条共同不利。不存在全部错误均由分数项抵消CLS的统一机制。

这里的真类标签只用于事后解释。局部一阶边际变化不是有限修正后的正确性保证，更不是历史训练轨迹的因果分解。不能将这3条内部记录的真实标签作为未来选择CLS项的输入。

## 6. 对补救的判断

原假设“CLS的好信号可能被分数项抵消”在少量记录上有局部事实，但固定单独保留CLS时出现7例新增错误，未提供满足收益保护的简单补救方案。仅凭3条有利局部抵消，不能批准一次新的CLS单独适配，更不能直接对它们设计例外规则。

本轮不重新训练、不把k调大、不删除保护记录、不选择有利删除条件。保留历史版本111/122及其完整指标。此结果只限制当前已学权重、固定8维编码及当前优化设置，不否定所有CLS可靠性方法。

## 7. 完整性与交付

首版独立复核错误地要求所有集合的分量删除在安全k下类别不变，触发断言。实际仅内部三组均保持111例，拟合去分数项出现1例新增错误。原脚本及review_attempt1_failure.json保留；v2修正这个范围假设，不更改任何原数组、不重算干预、不训练。独立NumPy AP/AUC、混淆矩阵与Macro指标复算全部12个分组条件，误差≤1e-14；完整读出与原数组逐值一致；610条代数分解恒等关系通过。原输入和小头检查点哈希前后不变。没有生成新训练权重。

- `protocol.json`：固定分解、删除条件、同一幅度与数值核验条件。
- `results/component_and_margin_details.csv`：逐记录分量、共同偏置、数值残差、局部边际方向。
- `results/local_cancellation_summary.csv`：完整方向分组。
- `results/fixed_component_ablation_metrics.csv`、`per_class_metrics.csv`、`metrics_full.json`：完整总体和逐类结果。
- `results/per_sample_changes.csv`及两份固定删除输出NPZ：全样本变化。
- `independent_review_receipt.json`、`完成状态与自审.json`、`SHA256SUMS.txt`：独立复核、执行边界与哈希。

完成后停止，不自动启动任何补救训练。79例开发集和Test未访问。
'''
write(P/'保存权重的CLS贡献与抵消审查报告.md',report)
state=dict(state='COMPLETE_READ_ONLY_COMPONENT_AUDIT',source_review='PASS_SAVED_CHECKPOINT_AND_CACHE_HASHES',logic_review='PASS_FIXED_SAME_K_ABLATIONS_AND_BIAS_ROUNDOFF_ACCOUNTING',unproven_review=['Local cancellation is not a reliable case selector','No safety-preserving CLS-only remedy demonstrated','No general impossibility claim','No independent generalization'],old_reference_not_replaced=True,training_updates=0,model_forward=0,new_k_selected=0,Test=False,DEV79=False,no_next_experiment=True)
write(P/'完成状态与自审.json',json.dumps(state,ensure_ascii=False,indent=2))
files={**c['source_SHA256'],**done['source_SHA256']}
for p in sorted(P.rglob('*')):
    if p.is_file() and '__pycache__' not in p.parts and p.name!='SHA256SUMS.txt':files[str(p)]=sha(p)
write(P/'SHA256SUMS.txt','\n'.join(f'{h}  {p}' for p,h in sorted(files.items()))+'\n')
print(json.dumps(dict(state='REVIEWED_REPORTED_STOPPED',entries=len(files),new_training=False),ensure_ascii=False))
