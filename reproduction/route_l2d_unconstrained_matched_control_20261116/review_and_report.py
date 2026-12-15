from pathlib import Path
from datetime import datetime,timezone
import sys,csv,json,hashlib,time
sys.dont_write_bytecode=True
import numpy as np
import torch
from single_label_metrics import evaluate
from decision_projection import affine32
O=Path(__file__).resolve().parent;REF=O.parent/'route_l2d_decision_protection_run_20261115'
P=O.parent/'route_l2d_candidate_conditioned_screen_20261115';START=time.perf_counter();READS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reg(p):
    p=Path(p);v=sha(p)
    if p in READS:assert READS[p]==v
    READS[p]=v;return p
def rj(p):return json.loads(reg(p).read_text(encoding='utf-8-sig'))
def rc(p):
    with reg(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def load(p):
    with np.load(reg(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def wj(n,x):
    with (O/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(n,rr):
    assert rr
    with (O/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
protocol=rj(O/'protocol.json');done=rj(O/'run/completed.json');sealed=rj(O/'run/terminal_sealed.json')
for path,digest in protocol['source_SHA256'].items():assert sha(reg(path))==digest
for name,digest in protocol['script_SHA256'].items():assert sha(reg(O/name))==digest
assert done['updates']==200 and done['new_fits']==1 and done['QP_calls']==0 and done['LP_calls']==0
assert all(rj(O/'run/matched_first_step_receipt.json').values())
for line in reg(REF/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
    digest,path=line.split('  ',1)
    # Pin the actual compared constrained arrays and metrics; don't scan extra assets.
    if Path(path) in [REF/'run/fit488_predictions.npz',REF/'run/internal122_predictions.npz',REF/'run/comparison_metrics.csv']:
        assert sha(reg(path))==digest
cp=reg(O/'run/terminal0200.pt');assert sha(cp)==done['checkpoint_SHA256']==sealed['checkpoint_SHA256']
state=torch.load(cp,map_location='cpu',weights_only=True)
theta=np.r_[state['state_dict']['decision.weight'].numpy().reshape(-1),state['state_dict']['decision.bias'].numpy()]
assert np.array_equal(theta,np.array([float(r['value']) for r in rc(O/'run/parameters.csv')],dtype=np.float32))
tr=rc(O/'run/training_trace.csv');assert len(tr)==200 and [int(r['step']) for r in tr]==list(range(1,201))
base=rj(P/'execution_protocol.json');src=base['sources'];v=load(src['prepared_views'])
controlmetrics=rc(O/'run/comparison_metrics.csv');refmetrics=rc(REF/'run/comparison_metrics.csv')
overall=[];cases=[];contrasts=[];checks=[];summaries={}
names=['no_amd','dry_amd','pcv','wet_amd']
for subset,ik in [('fit488','fit_indices'),('internal122','internal_indices')]:
    z=load(O/f'run/{subset}_predictions.npz');a=load(REF/f'run/{subset}_predictions.npz');old=load(P/f'run/{subset}_predictions.npz')
    for key in ['record_ids','labels','anchor_logits','candidate_logits','R2_logits']:
        assert np.array_equal(z[key],a[key]) and np.array_equal(z[key],old[key]),key
    ix=v[ik];assert np.array_equal(z['record_ids'],v['record_ids'][ix])
    score=affine32(v['R1_R2_candidate_conditioned'][ix],theta)
    out=np.where((score>0)[:,None],z['candidate_logits'],z['anchor_logits'])
    assert np.array_equal(score,z['constrained_score']) and np.array_equal(out,z['constrained_logits'])
    with (O/f'verified_{subset}_control.npz').open('xb') as f:np.savez_compressed(f,record_ids=z['record_ids'],labels=z['labels'],
        logits=out,score=score,adopt=score>0,checkpoint_SHA256=np.array(sha(cp)))
    y=z['labels'];arrays={'R2':z['R2_logits'],'CONSTRAINED':a['constrained_logits'],'UNCONSTRAINED':out}
    preds={n:x.argmax(1) for n,x in arrays.items()};scores={'R2':old['R2_score'],'CONSTRAINED':a['constrained_score'],'UNCONSTRAINED':score}
    mets={}
    for name,logits in arrays.items():
        met=evaluate(logits,y)['metrics']['softmax'];mets[name]=met
        source=refmetrics if name=='CONSTRAINED' else controlmetrics
        r=next(q for q in source if q['subset']==subset and q['model']==name)
        for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:
            assert met[k]==float(r[k]);checks.append(dict(subset=subset,model=name,metric=k,recomputed=met[k],saved=float(r[k]),difference=0.))
        overall.append(dict(subset=subset,model=name,correct=int((preds[name]==y).sum()),
            **{k:met[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']}))
    summaries[subset]={}
    for name in ['CONSTRAINED','UNCONSTRAINED']:
        changed=(scores[name]>0)!=(scores['R2']>0)
        same=preds[name]==preds['R2']
        summaries[subset][name]=dict(action_changes_vs_R2=int(changed.sum()),
            prediction_changes_vs_R2=int((~same).sum()),same_class_action_switches=int((changed&same).sum()),
            corrected_vs_R2=int(((preds['R2']!=y)&(preds[name]==y)).sum()),
            new_errors_vs_R2=int(((preds['R2']==y)&(preds[name]!=y)).sum()))
    for i,rid in enumerate(z['record_ids']):
        row=dict(subset=subset,record_id=str(rid),true_class=names[y[i]])
        for name in arrays:
            row[name+'_pred']=names[preds[name][i]];row[name+'_score']=float(scores[name][i]);row[name+'_adopt']=bool(scores[name][i]>0)
        row['control_right_constrained_wrong']=bool(preds['UNCONSTRAINED'][i]==y[i] and preds['CONSTRAINED'][i]!=y[i])
        row['constrained_right_control_wrong']=bool(preds['CONSTRAINED'][i]==y[i] and preds['UNCONSTRAINED'][i]!=y[i])
        cases.append(row)
    for left,right in [('R2','UNCONSTRAINED'),('R2','CONSTRAINED'),('UNCONSTRAINED','CONSTRAINED')]:
        contrasts.append(dict(subset=subset,reference=left,comparison=right,
            corrected=int(((preds[left]!=y)&(preds[right]==y)).sum()),new_errors=int(((preds[left]==y)&(preds[right]!=y)).sum()),
            mAP_change=mets[right]['mAP']-mets[left]['mAP'],mAUC_change=mets[right]['mAUC']-mets[left]['mAUC']))
wc('three_arm_metrics.csv',overall);wc('three_arm_per_record.csv',cases);wc('pairwise_contrasts.csv',contrasts);wc('metrics_independently_recomputed.csv',checks)
wj('action_change_summary.json',summaries)
internal=summaries['internal122'];no_projection=rj(O/'run/verdict.json')
assert internal['UNCONSTRAINED']['new_errors_vs_R2']==0 and internal['UNCONSTRAINED']['corrected_vs_R2']==0
assert not no_projection['development_screen_passed']
wj('review_receipt.json',dict(state='PASS_MATCHED_CONTROL_RECONSTRUCTION',
    parameters_checkpoint_CSV_equal=True,new_logits_reproduced_bitwise=True,overall42_metrics_reproduced_exactly=True,
    one_control_run=True,control_updates=200,matched_start_and_first_native_step=True,
    only_projection_removed=True,source_hashes_unchanged=True,
    control_internal=internal['UNCONSTRAINED'],constrained_internal=internal['CONSTRAINED'],
    conclusion='Within this fixed deterministic configuration, projection causes additional adverse decision changes; ordinary continuation also degrades ranking',
    no_across_seed_or_patient_generalization_claim=True,old_R2_kept=True,no_more_training=True))
table=[]
for subset,cn in [('fit488','拟合488'),('internal122','内部122')]:
    for name,desc in [('R2','原R2'),('UNCONSTRAINED','无约束续训200步'),('CONSTRAINED','病例约束续训200步')]:
        r=next(q for q in overall if q['subset']==subset and q['model']==name)
        table.append('|'+ '|'.join([cn,desc,str(r['correct'])]+[f'{r[k]*100:.6f}' for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']])+'|')
sw=internal['UNCONSTRAINED']
report=f'''# R2同预算无约束继续训练对照报告

**结论：一组固定200步无约束对照已完成。内部仍为116/122，保留全部R2正确病例；但mAP和mAUC下降。无约束及病例约束两个续训版本均不替换原R2，停止追加实验。**

## 1. 对照是否真正匹配

相同原R2第200步参数、8维输入、9参数头、109条监督与82个拟合ID、FP64权重一次转FP32、Adam学习率0.001、betas=(0.9,0.999)、eps=1e-8、无权重衰减、重新置零动量、种子0、CPU FP32及200步预算。唯一训练干预是取消每步病例保护投影。

原检查点实际参数与初始化CSV逐值核对；两组第1步损失、梯度范数和原生Adam提议位移范数完全一致。无约束控制没有调用LP或QP。为复用核验和评价函数，隔离脚本保留原源码快照；其中原约束训练函数未被调用。

先封存唯一终点，再打开内部预测数组，仅评价终点一次。未访问Test或79例开发集，未运行原EI前向、未提取新特征、未使用GPU。没有网格搜索、追加种子或重试训练。

## 2. 三组完整总体指标

指标单位为百分数。mAP、mAUC为Softmax口径，P、R、F1为Macro。

|数据|条件|正确数|mAP|mAUC|mS2|P|R|F1|Accuracy|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

内部无约束续训相对原R2：正确数不变，没有新增纠错或新增错误；mAP下降0.260140个百分点，mAUC下降0.115435个百分点。病例约束版本相对无约束版本：额外损失5条正确病例，mAP再低0.261328个百分点，mAUC再低0.138102个百分点。

拟合集无约束续训仅增加1条正确；没有恢复此前5条历史保护缺口。病例约束版本恢复这些已知病例，拟合达到460，但内部只有111。这不能用合并两集合的正确数掩盖。

## 3. 为什么116不变，mAP仍下降

无约束内部输出的动作变化为{sw['action_changes_vs_R2']}条，其中保持疾病预测类别不变的动作切换为{sw['same_class_action_switches']}条；疾病预测变化为{sw['prediction_changes_vs_R2']}条。类别标签不变不意味着四类输出分数不变：两种固定动作可以预测同一疾病，却给出不同的四类logits和概率，改变逐类排序，因此mAP、mAUC仍会变化。

这些计数从原R2分数和新终点分数直接复算，不通过重新拟合阈值解释。完整610条动作、分数和类别对照见`three_arm_per_record.csv`，每对方法的纠错与新增错误另见`pairwise_contrasts.csv`。

病例约束的5条内部新增错误，无约束控制全部保持正确。四条从正确候选回退锚点，wet变PCV；一条错误采用候选，wet变dry。两种相反动作错误共存，不能只归因于“采用候选太多”或“太少”。

## 4. 可以归因到哪里，不能归因到哪里

在这组固定起点、种子、优化器和预算的实现对照中，取消投影保住了原R2的116条正确，而加入投影后只有111条，因此新增分类损失与本次投影干预及其后续优化轨迹有关。不能再笼统说只是“又训练了200步”导致这5条分类错误。

另一方面，无投影也发生排序下降，故排序退化不能全部归咎于投影。当前续训监督降低了拟合目标损失，但没有同时改善内部排序。这支持停止普通续训追逐分数，不能据此断言输入绝对没有判别信息、梯度优化必然无效，或所有病例约束方法都无效。

这是单一固定配置的工程对照；没有跨种子、患者独立数据或外部验证证据。内部122已被多轮用于开发，上游特征也不具有完整训练外排除证明，不能用本结果宣称患者级泛化或第三创新点成立。

## 5. 保护条件与决策

无约束版本内部原始保护合同通过，但未达到“不降低原R2的mAP、mAUC”的额外要求；拟合保护合同仍失败，包括PCV召回与5条历史应保护记录等。因此两版本均为NO_GO_REPLACING_R2。

保留旧R2及全部既有结果，不覆盖模型；保留历史候选不等于把其原先未通过的完整拟合保护检查改判为通过。停止继续优化同一109条监督、延长预算、调小约束或利用内部错误回填保护清单。

后续如继续，应先明确推理时哪一种信息能够区分错误采用与错误拒绝这两种风险，并证明它在训练外来源上有效；本轮没有自动开发或训练新模块。

## 6. 完整性和产物

新检查点SHA256：`{done['checkpoint_SHA256']}`。

独立复核从实际新检查点重构参数，并由既有冻结输入重构两集合的终点四类输出，逐值一致；42项总体指标重新计算与保存值完全一致。原输入、检查点、源码、约束版本预测和历史结果哈希未变。

复用评价快照使`run/*_predictions.npz`沿用旧字段名`constrained_logits`和`constrained_score`，本目录中这些字段实际存储无约束控制输出，不能靠名称判断来源。为消除歧义，另保存`verified_fit488_control.npz`及`verified_internal122_control.npz`，字段明确为logits、score、adopt，并嵌入本次检查点哈希；它们由新权重独立重构并与原数组逐值核对，不是复制其他实验结果冒充。

主要文件：protocol.json；run/matched_first_step_receipt.json；run/training_trace.csv；run/terminal_sealed.json；three_arm_metrics.csv；run/per_class_metrics.csv；three_arm_per_record.csv；pairwise_contrasts.csv；metrics_independently_recomputed.csv；review_receipt.json；run/protection_gates.json；run/verdict.json；来源清单和SHA256SUMS.txt。

完成后停止，没有自动追加实验。
'''
with (O/'同预算无约束对照审计报告.md').open('x',encoding='utf-8') as f:f.write(report)
for path,digest in READS.items():assert sha(path)==digest
wc('review_source_manifest.csv',[dict(path=str(path),SHA256_before=digest,SHA256_after=sha(path),unchanged=True) for path,digest in READS.items()])
wj('execution_log.json',dict(command=f'D:/python/python.exe {__file__}',completed_utc=datetime.now(timezone.utc).isoformat(),
    review_seconds=time.perf_counter()-START,training_seconds_including_terminal_evaluation=done['elapsed_seconds'],
    actual_new_fits=1,actual_training_updates=200,review_updates=0,LP_calls=0,QP_calls=0,
    original_model_forward=0,Test=False,DEV79=False,GPU=False,read_files=[str(p) for p in READS]))
paths=set(READS)
for row in rc(O/'run/source_manifest.csv'):paths.add(Path(row['path']))
paths|={p for p in O.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'}
with (O/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for path in sorted(paths,key=lambda q:str(q).lower()):f.write(sha(path)+'  '+str(path)+'\n')
print(json.dumps(dict(state='CONTROL_COMPLETE_REVIEW_PASS_NO_REPLACEMENT',action_changes=summaries,
    report=str(O/'同预算无约束对照审计报告.md')),ensure_ascii=True,indent=2))
