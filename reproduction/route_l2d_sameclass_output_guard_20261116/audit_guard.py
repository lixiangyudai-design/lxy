"""Fixed output-only counterfactual on saved fit/internal arrays; zero training."""
from pathlib import Path
from datetime import datetime,timezone
import sys,csv,json,hashlib,time
sys.dont_write_bytecode=True
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
from single_label_metrics import evaluate,CLASS_NAMES
O=Path(__file__).resolve().parent;B=O.parent;START=time.perf_counter();READS={}
C=B/'route_l2d_decision_protection_run_20261115'
U=B/'route_l2d_unconstrained_matched_control_20261116'
P=B/'route_l2d_candidate_conditioned_screen_20261115'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reg(p):
    p=Path(p);s=sha(p)
    if p in READS:assert READS[p]==s
    READS[p]=s;return p
def rj(p):return json.loads(reg(p).read_text(encoding='utf-8-sig'))
def rc(p):
    with reg(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def wj(n,x):
    with (O/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(n,rr):
    assert rr
    with (O/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
pins={}
for folder in [C,U,P]:
    for line in reg(folder/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        h,p=line.split('  ',1);key=str(Path(p).resolve())
        if key in pins:assert pins[key]==h
        pins[key]=h
def checked(p):
    p=reg(p);assert sha(p)==pins[str(p.resolve())],p;return p
def load(p):
    with np.load(checked(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
assert sha(O/'single_label_metrics.py')=='8a6baefa2336f7f9cdc4b78c1660c428c7ebc598ae289d5882de61ca415fad37'
reg(O/'single_label_metrics.py')
for folder in [C,U]:
    checked(folder/'protocol.json');checked(folder/'run/completed.json');checked(folder/'run/comparison_metrics.csv')
    rj(checked(folder/'review_receipt.json'))
    assert sha(checked(folder/'run/terminal0200.pt'))==rj(folder/'run/completed.json')['checkpoint_SHA256']
protocol=dict(fixed_at_utc=datetime.now(timezone.utc).isoformat(),
    authorization='User continued the explicitly proposed same-class output restoration counterfactual',
    rule='If argmax(anchor_logits)==argmax(candidate_logits), use COMPLETE original R2 logits; otherwise retain COMPLETE new-version logits',
    fallback='Original R2, not anchor; no new softmax or probability averaging during construction',
    guard_inputs='Two saved branch outputs and saved R2/new outputs only; labels absent from guard function',
    variants=['UNCONSTRAINED','UNCONSTRAINED_GUARDED','CONSTRAINED','CONSTRAINED_GUARDED'],
    subsets=['fit488','internal122'],class_order=list(CLASS_NAMES),
    metrics='Pinned single_label_metrics.py, Softmax mAP/mAUC and Macro P/R/F1',
    no_weight_fitting=True,no_threshold=True,no_parameter_updates=True,no_forward=True,
    no_original_images=True,no_DEV79=True,no_Test=True,no_GPU=True,no_auto_followup=True,
    limits='Exploratory counterfactual on repeatedly used internal122; output stabilization is not independent innovation or reliability-learning evidence',
    script_SHA256=sha(__file__))
wj('protocol.json',protocol)

def guard(anchor,candidate,r2,new):
    # No labels, record names or case-specific lookup.
    same=anchor.argmax(1)==candidate.argmax(1)
    return np.where(same[:,None],r2,new),same

overall=[];perclass=[];records=[];contrasts=[];keycases=[];summary={};alignment={}
for subset,n in [('fit488',488),('internal122',122)]:
    old=load(P/f'run/{subset}_predictions.npz')
    c=load(C/f'run/{subset}_predictions.npz');u=load(U/f'run/{subset}_predictions.npz')
    for key in ['record_ids','labels','anchor_logits','candidate_logits','R2_logits']:
        assert np.array_equal(old[key],c[key]) and np.array_equal(old[key],u[key]),key
    ids=old['record_ids'];assert len(ids)==n and len(set(ids))==n
    A=old['anchor_logits'];D=old['candidate_logits'];R=old['R2_logits']
    assert all(a.shape==(n,4) and np.isfinite(a).all() for a in [A,D,R])
    raw={'UNCONSTRAINED':u['constrained_logits'],'CONSTRAINED':c['constrained_logits']}
    arrays={'R2':R};saved={'record_ids':ids,'labels':old['labels'],'anchor_logits':A,'candidate_logits':D,'R2_logits':R}
    summary[subset]={}
    for name,new in raw.items():
        assert new.shape==(n,4) and np.isfinite(new).all()
        # Verify outputs genuinely select one of their two pinned branches.
        assert (((new==A).all(1))|((new==D).all(1))).all()
        out,same=guard(A,D,R,new)
        independent=np.stack([R[i] if A[i].argmax()==D[i].argmax() else new[i] for i in range(n)])
        assert np.array_equal(out,independent)
        assert np.array_equal(out.argmax(1),new.argmax(1)), 'Guard unexpectedly changed predicted disease'
        assert np.array_equal(out[same],R[same]) and np.array_equal(out[~same],new[~same])
        arrays[name]=new;arrays[name+'_GUARDED']=out
        saved[name+'_logits']=new;saved[name+'_GUARDED_logits']=out
        restored=same&(new!=R).any(1)
        summary[subset][name]=dict(eligible_same_class=int(same.sum()),restored_outputs=int(restored.sum()),
            prediction_changes_due_to_guard=0,guarded_all_logits_bitwise_R2=bool(np.array_equal(out,R)),
            residual_changed_records_vs_R2=int((out!=R).any(1).sum()))
    saved['same_branch_prediction']=same
    with (O/f'{subset}_counterfactual_outputs.npz').open('xb') as f:np.savez_compressed(f,**saved)
    y=old['labels'];mets={};probs={}
    for name,arr in arrays.items():
        met=evaluate(arr,y)['metrics']['softmax'];mets[name]=met
        p=np.exp(arr.astype(float)-arr.astype(float).max(1,keepdims=True));p/=p.sum(1,keepdims=True);probs[name]=p
        pred=arr.argmax(1);cm=np.zeros((4,4),int);np.add.at(cm,(y,pred),1)
        assert cm.tolist()==met['confusion_matrix']
        assert float((pred==y).mean())==met['accuracy']
        ap=np.array([average_precision_score(y==k,p[:,k]) for k in range(4)])
        auc=np.array([roc_auc_score(y==k,p[:,k]) for k in range(4)])
        assert float(ap.mean())==met['mAP'] and float(auc.mean())==met['mAUC']
        if not name.endswith('_GUARDED'):
            source=U if name in ['R2','UNCONSTRAINED'] else C
            r=next(q for q in rc(source/'run/comparison_metrics.csv') if q['subset']==subset and q['model']==name)
            assert all(float(r[k])==met[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'])
        good=R.argmax(1)==y
        overall.append(dict(subset=subset,model=name,correct=int((pred==y).sum()),
            **{k:met[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},
            corrected_vs_R2=int((~good&(pred==y)).sum()),new_errors_vs_R2=int((good&(pred!=y)).sum())))
        for k,cn in enumerate(CLASS_NAMES):
            perclass.append(dict(subset=subset,model=name,class_name=cn,n=met['class_support'][k],AP=met['class_AP'][k],
                AUC=met['class_AUC'][k],Precision=met['class_precision'][k],Recall=met['recall'][k],F1=met['class_F1'][k],
                confusion_matrix_row=json.dumps(met['confusion_matrix'][k])))
    for name in raw:
        guarded=name+'_GUARDED'
        for key in ['mS2','Precision','Recall','F1','accuracy','confusion_matrix']:
            assert mets[name][key]==mets[guarded][key]
        r=summary[subset][name]
        r.update(guarded_correct=int((arrays[guarded].argmax(1)==y).sum()),
            mAP_change_due_to_guard=mets[guarded]['mAP']-mets[name]['mAP'],
            mAUC_change_due_to_guard=mets[guarded]['mAUC']-mets[name]['mAUC'])
        contrasts.append(dict(subset=subset,raw=name,restored=r['restored_outputs'],correct_before=r['guarded_correct'],
            correct_after=r['guarded_correct'],mAP_before=mets[name]['mAP'],mAP_after=mets[guarded]['mAP'],
            mAUC_before=mets[name]['mAUC'],mAUC_after=mets[guarded]['mAUC']))
    for i,rid in enumerate(ids):
        row=dict(subset=subset,record_id=str(rid),true_class=CLASS_NAMES[y[i]],anchor_pred=CLASS_NAMES[A[i].argmax()],
            candidate_pred=CLASS_NAMES[D[i].argmax()],same_branch_prediction=bool(same[i]))
        for name,arr in arrays.items():
            row[name+'_pred']=CLASS_NAMES[arr[i].argmax()]
            for k,cn in enumerate(CLASS_NAMES):
                row[name+'_logit_'+cn]=float(arr[i,k]);row[name+'_prob_'+cn]=float(probs[name][i,k])
        records.append(row)
        if subset=='internal122' and R[i].argmax()==y[i] and arrays['CONSTRAINED_GUARDED'][i].argmax()!=y[i]:
            keycases.append(dict(record_id=str(rid),true_class=CLASS_NAMES[y[i]],same_branch_prediction=bool(same[i]),
                R2_pred=CLASS_NAMES[R[i].argmax()],constrained_pred=CLASS_NAMES[arrays['CONSTRAINED'][i].argmax()],
                guarded_pred=CLASS_NAMES[arrays['CONSTRAINED_GUARDED'][i].argmax()]))
    alignment[subset]=dict(records=n,IDs_labels_branches_R2_bitwise_aligned=True,source_logits_reproduced_metrics=True,
        guard_independent_loop_bitwise_pass=True,guard_predictions_unchanged=True,metrics_independently_checked=True)
wc('metrics_comparison.csv',overall);wc('per_class_metrics.csv',perclass);wc('per_record_changes.csv',records)
wc('guard_contrasts.csv',contrasts)
if keycases:wc('residual_internal_errors.csv',keycases)
wj('guard_summary.json',summary);wj('alignment_and_review.json',alignment)
assert len(keycases)==5 and not any(r['same_branch_prediction'] for r in keycases)
assert summary['internal122']['UNCONSTRAINED']['guarded_all_logits_bitwise_R2']
table=[]
for sub,cn in [('fit488','拟合488'),('internal122','内部122')]:
    for name in ['R2','UNCONSTRAINED','UNCONSTRAINED_GUARDED','CONSTRAINED','CONSTRAINED_GUARDED']:
        r=next(q for q in overall if q['subset']==sub and q['model']==name)
        table.append('|'+ '|'.join([cn,name,str(r['correct'])]+[f'{r[k]*100:.6f}' for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']])+'|')
report=f'''# 同类别输出恢复：固定零训练对照

## 结论

无约束版本恢复16条内部同类别切换后，122条完整四类logits与原R2逐值相同，全部指标恢复原R2；没有新增纠错。

约束版本恢复35条内部同类别切换后，仍为111/122，原有5条新增错误全部保留。它们发生在两分支类别不同的记录上，不属于本规则的恢复范围。

因此，本规则能消除没有类别纠错收益的输出扰动，但不能识别类别冲突时应相信哪条分支。只登记为探索性的工程输出保护，不认定第三独立创新点成立，不自动训练或追加规则。

## 固定构造与来源

输入为已核验的原R2、固定锚点与候选、无约束200步及病例约束200步的预测数组；源文件与检查点按历史SHA256清单核对。无约束缓存继承旧字段名constrained_logits，但本次依据所在实验的协议、检查点及独立复核记录确认其含义，未凭字段名混用版本。

唯一规则：若锚点与候选的argmax类别相同，恢复原R2完整四类logits；否则保留新版本完整logits。回退对象是R2，不是锚点。不修改任何分量、不再次Softmax后融合、不使用真实标签选择记录。

标签只用于构造完成后的评价。guard函数没有标签、记录名或手工病例表输入。用逐条循环独立复核向量化构造，逐值一致；原始三组指标从自己的数组复算与历史值完全一致。对全部10组条件另核对混淆矩阵、正确数和逐类AP/AUC。

## 完整总体指标

指标为百分数；P、R、F1均Macro，mAP/mAUC均为统一评价函数的Softmax口径。UNCONSTRAINED为无约束；CONSTRAINED为病例约束；GUARDED为本次恢复输出。

|集合|条件|正确数|mAP|mAUC|mS2|P|R|F1|Accuracy|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

逐类AP/AUC、P/R/F1、混淆矩阵见per_class_metrics.csv，全部610条记录的各组logits、概率和类别见per_record_changes.csv。

## 直接观察与解释边界

- 无约束版本：拟合恢复59条输出；内部恢复16条输出。内部恢复后与原R2逐值相同，故排序损失在本批数据上可完全由这些同类别切换解释。该结论针对这一固定反事实，不是独立泛化证明。
- 约束版本：拟合恢复149条输出；内部恢复35条输出。恢复前后预测类别、混淆矩阵、正确数、Macro P/R/F1及mS2完全不变；排序指标按实际复算报告，不能预设一律提高。
- 5条内部残留错误均真实wet，4条被判PCV、1条被判dry。这是类别冲突下错误动作的问题，当前规则没有提供新的可靠性判别依据，不能据此宣称解决。
- 规则按两分支预测是否一致决定恢复，没有使用患者身份、眼别、检查次序推断，也没有用真实类别构造推理权重。

## 决策与停止

保留原R2历史结果；不部署替换、不把保留历史候选改写成其已通过完整拟合保护。该保护仅消除同类别输出扰动，不证明任何新纠错机制。

本轮没有训练、反向传播、优化器、模型前向、权重更新、参数搜索、原图访问、79例开发集访问或Test访问。内部122条已反复参与开发，上游来源缺乏完整患者级训练外独立证明，故只作机制分析。

所有新文件在独立目录，原缓存、源码、检查点和历史报告哈希前后保持不变。完成后停止，不自动扩展选择头或将内部错误回填训练。

## 交付

protocol.json；metrics_comparison.csv；per_class_metrics.csv；guard_contrasts.csv；per_record_changes.csv；两集合counterfactual_outputs.npz；residual_internal_errors.csv；guard_summary.json；alignment_and_review.json；source_manifest.csv；execution_log.json；SHA256SUMS.txt及本隔离脚本。
'''
with (O/'同类别输出恢复零训练报告.md').open('x',encoding='utf-8') as f:f.write(report)
for p,h in READS.items():assert sha(p)==h,p
wc('source_manifest.csv',[dict(path=str(p),SHA256_before=h,SHA256_after=sha(p),unchanged=True) for p,h in READS.items()])
wj('execution_log.json',dict(command=f'D:/python/python.exe {__file__}',completed_utc=datetime.now(timezone.utc).isoformat(),
    elapsed_seconds=time.perf_counter()-START,inputs_read=[str(p) for p in READS],new_fits=0,updates=0,autograd=0,
    optimizers=0,model_forward=0,Test=False,DEV79=False,GPU=False,source_hashes_unchanged=True,no_auto_followup=True))
paths=set(READS)|{p for p in O.iterdir() if p.is_file() and p.name!='SHA256SUMS.txt'}
with (O/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for p in sorted(paths,key=lambda p:str(p).lower()):f.write(sha(p)+'  '+str(p)+'\n')
print(json.dumps(dict(summary=summary,residual_internal_errors=len(keycases),updates=0,report=str(O/'同类别输出恢复零训练报告.md')),ensure_ascii=True,indent=2))
