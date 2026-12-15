"""Independent saved-array audit; no model, backward, or new experiment."""
from pathlib import Path
import sys,json,csv,hashlib,datetime
sys.dont_write_bytecode=True
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate,CLASS_NAMES

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def save(name,x):
    with (HERE/name).open('x',encoding='utf-8') as f:
        if isinstance(x,str):f.write(x)
        else:json.dump(x,f,ensure_ascii=False,indent=2)
def main():
    raw=HERE/'verified_download';protocol=read(HERE/'protocol_locked.json');done=read(raw/'completed.json')
    assert done['state']=='COMPLETE_STOPPED' and not done['protection_gate_pass']
    source=ROOT/'reproduction'/protocol['source_run'];z=np.load(source/'verified_download/heldout122_outputs.npz',allow_pickle=False)
    split=read(source/'split_locked.json');y=z['labels'];assert z['ids'].tolist()==split['holdout_ids']
    zero=read(raw/'step0_equivalence.json');assert zero['state']=='PASS_BITWISE' and zero['max_difference']==0
    indices=np.load(raw/'paired_batch_indices.npy',allow_pickle=False);assert indices.shape==(200,8)
    train=np.load(raw/'train488_outputs.npz',allow_pickle=False)
    assert train['ids'].tolist()==split['fit_ids'] and not(set(train['ids'])&set(z['ids']))
    assert np.bincount(train['labels'],minlength=4).tolist()==[124,15,115,234]
    outputs={'FROZEN_BASELINE':{'mean':z['new_EI_MSRA_mean'],'median':z['new_EI_MSRA_median'],'route':z['route']}}
    for arm in protocol['arms']:
        a=np.load(raw/arm/'heldout_step0200.npz',allow_pickle=False)
        assert np.array_equal(a['ids'],z['ids']) and np.array_equal(a['labels'],y)
        outputs[arm]={key:a[key] for key in ['route','mean','median']}
        cp=raw/arm/'router_step0200.pt';receipt=read(raw/arm/'completed.json')
        assert receipt['updates']==200 and receipt['trainable_parameters']==3074 and receipt['checkpoint_SHA256']==sha(cp)
        assert receipt['paired_batches_SHA256']==sha(raw/'paired_batch_indices.npy')
        logs=rows(raw/arm/'training_loss.csv');assert len(logs)==200
        assert [int(r['step']) for r in logs]==list(range(1,201))
        assert all(np.isfinite([float(r[k]) for k in ['total','route_gradient_norm','fusion_CE','route_NLL']]).all() for r in logs)
    summary=rows(raw/'完整指标.csv');class_rows=rows(raw/'逐类指标与混淆矩阵.csv');verified=[];metrics={}
    for arm,data in outputs.items():
        for readout in ['median','mean']:
            actual=evaluate(data[readout],y)['metrics']['softmax'];metrics[(arm,readout)]=actual
            entry=next(r for r in summary if r['arm']==arm and r['readout']==readout)
            delta=max(abs(float(entry[k])-actual[k]) for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'])
            assert delta==0,(arm,readout,delta)
            for c,name in enumerate(CLASS_NAMES):
                cr=next(r for r in class_rows if r['arm']==arm and r['readout']==readout and r['class_name']==name)
                assert json.loads(cr['confusion_row'])==actual['confusion_matrix'][c]
                for key,arr in [('AP','class_AP'),('AUC','class_AUC'),('Precision','class_precision'),('Recall','recall'),('F1','class_F1')]:
                    assert float(cr[key])==actual[arr][c],(arm,name,key)
            verified.append(dict(arm=arm,readout=readout,max_metric_difference=delta,class_metrics_exact=True,confusion_exact=True))
    base=metrics[('FROZEN_BASELINE','median')];a=metrics[('A_ORIGINAL_PRIOR','median')];b=metrics[('B_UNSCALED_CE','median')]
    before=outputs['FROZEN_BASELINE']['median'].argmax(1);after=outputs['B_UNSCALED_CE']['median'].argmax(1)
    trades=[]
    for c,name in enumerate(CLASS_NAMES):
        pick=y==c;trades.append(dict(class_name=name,n=int(pick.sum()),baseline_correct=int((pick&(before==y)).sum()),
            B_correct=int((pick&(after==y)).sum()),corrected=int((pick&(before!=y)&(after==y)).sum()),new_error=int((pick&(before==y)&(after!=y)).sum()),
            baseline_AP=base['class_AP'][c],B_AP=b['class_AP'][c],AP_change_pp=100*(b['class_AP'][c]-base['class_AP'][c])))
    with (HERE/'分类别纠错与损害复核.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(trades[0]));w.writeheader();w.writerows(trades)
    assert sum(r['corrected'] for r in trades)==8 and sum(r['new_error'] for r in trades)==5
    assert np.array_equal(outputs['A_ORIGINAL_PRIOR']['median'].argmax(1),before)
    targets=rows(raw/'训练监督目标分布.csv');target_summary={}
    for arm in protocol['arms']:
        part=[r for r in targets if r['arm']==arm]
        target_summary[arm]={k:sum(int(r[k]) for r in part) for k in ['unique_n','unique_target_CFP','unique_target_OCT','balance_rows','balance_target_CFP','balance_target_OCT']}
    assert target_summary['A_ORIGINAL_PRIOR']['unique_target_CFP']==7
    assert target_summary['B_UNSCALED_CE']['unique_target_CFP']==275
    route_stats={arm:dict(OCT_mean=float(data['route'][:,1].mean(dtype=np.float64)),CFP_preferred=int((data['route'].argmax(1)==0).sum())) for arm,data in outputs.items()}
    report='''# 原路由非对称先验匹配对照报告

## Material Passport
状态：一组两臂固定预算实验完成，缓存来源、训练前等价性、终点输出和所有指标独立复核通过；保护条件未通过。没有新增网络或Test实验。

## 结论
取消非对称先验确实改变了本次路由适配的决策方向：从原来的100/122到103/122，但纠正8例同时新增5例错误，mAP、mAUC和mS2下降，PCV召回下降。原先验是影响模态取舍的一个因素；不能简单删除后宣称问题解决，也不能据此确立第三创新点。

## 固定设计与来源
沿用上一轮488训练、122任务训练外记录及新EI+MSRA检查点。仅补提488的冻结特征；这是用于路由再适配的训练内预测，未冒称OOF。两组从完全相同的原路由权重出发，只有原Linear(1536,2)的3074个参数训练。其余编码器、MoR、INT、MSRA、分类头和缓冲区保持冻结，均值与中心化中位数规则不变。

- A：目标argmin(CE_CFP,0.001×CE_OCT)。
- B：目标argmin(CE_CFP,CE_OCT)。
- 两组均保留完整第二模块后的融合CE，权重1；原路由NLL权重0.1。第一阶段辅助CE权重0.3、第二阶段辅助CE权重1，因分支冻结而是相同常数项，仍记录在训练损失中。
- 同seed0、相同200个batch索引、batch8、SGD lr0.001/momentum0.95/weight_decay0.0001；相同warmup118和cosine5900调度。各200步，不早停，只评价0和200。只有监督目标乘数不同。
- 旧优化器动量未保存，两组均重置；不是原EI优化器状态的精确续跑。适配使用确定性冻结多OCT缓存，不是原在线随机单图增强训练轨迹。该限制适用于两组，因此本次差值仍是本条件下的匹配对照，不能推广为重训完整EI的结论。

训练前：488及122的路由、均值融合logits、中位数融合logits均逐值复现，最大差0。训练过程中不调用上游网络、只对冻结数组读出更新原路由。初始及终点来源文件哈希核对通过。

## 主读出完整指标（百分比）
|条件|正确数|mAP|mAUC|Macro Precision|Macro Recall|Macro F1|mS2|
|---|---:|---:|---:|---:|---:|---:|---:|
'''
    for arm in ['FROZEN_BASELINE','A_ORIGINAL_PRIOR','B_UNSCALED_CE']:
        m=metrics[(arm,'median')];correct=int((outputs[arm]['median'].argmax(1)==y).sum())
        report+=f"|{arm}|{correct}/122|"+'|'.join(f'{m[k]*100:.4f}' for k in ['mAP','mAUC','Precision','Recall','F1','mS2'])+'|\n'
    report+='\n次要均值读出、逐类AP/AUC/Precision/Recall/F1和混淆矩阵完整保存在verified_download内CSV，没有根据次要读出重新选择模型。\n'
    report+='\n## 纠错与保护取舍\n|类别|样本数|原正确|B正确|纠正|新增错误|原AP %|B AP %|\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
    for r in trades:report+='|'+ '|'.join([r['class_name'],str(r['n']),str(r['baseline_correct']),str(r['B_correct']),str(r['corrected']),str(r['new_error']),f"{r['baseline_AP']*100:.4f}",f"{r['B_AP']*100:.4f}"] )+'|\n'
    report+='''
固定9例CFP独有正确中，B纠正8例；固定8例OCT独有正确中，B新增5例错误；92例两路都正确保持正确，13例两路都错误仍然错误。它利用了互补，同时损害了应保护的另一分支。dry召回仍50%，但发生了1例纠错与1例新增错误，不能仅凭逐类召回相同就说没有损害。

mAP下降主要集中在dry排序：dry AP从72.75%降到59.8810%；PCV和wet AP有所提高，但不足以抵消四类等权平均的损失。只有4条dry，AP对个别排序变化敏感，不能将其解释为稳定疾病规律或临床机制。PCV召回从20/29降到18/29；wet从47/58升到52/58。正确数上升和排序指标下降是同时存在的实际结果。

## 训练目标与路由状态
'''
    for arm,s in target_summary.items():
        report+=f"- {arm}：488条唯一训练记录中目标CFP{s['unique_target_CFP']}、OCT{s['unique_target_OCT']}；936平衡行中CFP{s['balance_target_CFP']}、OCT{s['balance_target_OCT']}。\n"
    for arm,s in route_stats.items():report+=f"- {arm}：122条OCT平均权重{s['OCT_mean']:.6f}，倾向CFP的记录{s['CFP_preferred']}条。\n"
    report+='''
A的15条dry训练记录全部以OCT为路由目标；B中14条以CFP为目标。这证明取消先验会实质改变监督，且平均路由由OCT偏重转向更多采用CFP；但不能把训练集真实类别概率较高直接当作推理时分支可靠性。终点权重并非全局常数，也不能说B完全没有病例差异；失败在于没有足够保护OCT独有正确病例。

## 预定保护条件与决策
B正确数和Macro-F1高于A及冻结基线，但mAP不满足“不低于两者”，PCV召回不满足“不低于冻结基线”，因此固定保护条件失败。条件未放宽，没有延长200步、改变先验数值、学习率或选择中间检查点。

本次支持：原非对称先验会影响模态取舍，不只是无关配置。尚未支持：取消先验能同时解决纠错和保护；该规则是原完整训练退化的唯一根因；或这已成为第三独立创新。下一步不应扫更多先验值追逐122例，应先审阅这8例收益与5例损害及其可识别性；本轮停止，不自动增加可靠性头或其他实验。

## 评价范围
122条没有参与本次路由或上游参数学习，但已多次参与历史开发；患者映射未知，dry只有4例，单种子、固定预算。该结果是开发阶段的机制对照，不是新的独立患者泛化或显著性证明。所有终点指标、逐类指标及混淆矩阵在本机独立复算，差值0。原始参数与历史文件未被覆盖，两个新路由检查点及488缓存已独立保存。
'''
    save('原路由监督匹配对照报告.md',report)
    save('独立复算与自审.json',dict(state='VERIFIED_SAVED_OUTPUTS',metric_checks=verified,exact_initial_equivalence=True,paired200_batches=True,
        source_488_122_disjoint=True,target_summary=target_summary,route_stats=route_stats,protection_gate_pass=False,
        significance_claim=False,patient_independence_claim=False,only_local_conditional_causal_contrast=True,
        training_trajectory_replay_claim=False,no_new_module_claim=True,all_outcomes_reported=True,model_forward_in_local_verification=False,Test=False))
    print(json.dumps(dict(state='COMPLETE_VERIFIED',B_correct=103,B_corrected=8,B_new_errors=5,protection_gate_pass=False,route_stats=route_stats),ensure_ascii=False))

if __name__=='__main__':main()
