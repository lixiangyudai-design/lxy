"""CPU-only endpoint, pairing and compact-checkpoint verification."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
import torch
from torch import nn
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1];sys.path.insert(0,str(ROOT))
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate,CLASS_NAMES
from reproduction.smsa_patch_adapter import PatchSMSAAdapter
from reproduction.shared_gate_control_20261019 import tensor_hash
DEST=OUT/'verification'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(8*1024*1024):h.update(b)
    return h.hexdigest()
def save(name,value):
    with (DEST/name).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvsave(name,rows):
    with (DEST/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def softmax(z):
    p=np.exp(z.astype('float64')-z.max(1,keepdims=True));return p/p.sum(1,keepdims=True)

def main():
    torch.set_num_threads(4);assert read(OUT/'train_serial_completed.json')['total_updates']==294
    DEST.mkdir(exist_ok=False);p=read(OUT/'protocol.json')
    references=dict(np.load(OUT/'historical_start_val.npz',allow_pickle=False))
    initial=torch.load(p['initial_adapter_checkpoint'],map_location='cpu',weights_only=True)['adapter_state']
    assert sha(Path(p['initial_adapter_checkpoint']))==p['initial_adapter_sha256']
    assert tensor_hash(initial.items())==p['initial_adapter_state_sha256']
    results={};metrics={};traces={};metric_rows=[];class_rows=[];checks=[];sources={};loss_summaries=[]
    for arm in p['arms']:
        folder=OUT/arm;done=read(folder/'completed.json');init=read(folder/'initialization.json')
        assert not (folder/'failed.json').exists() and done['state']=='completed' and done['iterations']==147
        assert read(OUT/(arm+'_exit.json'))['exit_code']==0 and read(folder/'exit.json')['exit_code']==0
        assert done['base_state_unchanged'] and done['adapter_parameters_changed'] and done['source_inputs_unchanged']
        assert init['base_state_sha256']==p['base_state_sha256'] and init['adapter_state_sha256']==p['initial_adapter_state_sha256']
        pid=read(folder/'started.json')['pid'];proc=Path('/proc')/str(pid)
        assert not (proc.exists() and 'run_trial.py' in (proc/'cmdline').read_bytes().decode(errors='replace'))
        for path,h in init['source_input_sha256'].items():
            if path not in sources:sources[path]=sha(Path(path))
            assert sources[path]==h,path
        cp=Path(done['checkpoint']);assert sha(cp)==done['checkpoint_sha256']
        bundle=torch.load(cp,map_location='cpu',weights_only=True)
        assert bundle['arm']==arm and bundle['base_checkpoint_sha256']==p['base_checkpoint_sha256']
        assert bundle['initial_adapter_sha256']==p['initial_adapter_sha256']
        state=bundle['adapter_state'];expected=nn.ModuleDict({k:PatchSMSAAdapter() for k in ['0','1']})
        expected.load_state_dict(state,strict=True)
        assert len(state)==28 and sum(v.numel() for v in state.values())==198016
        assert all(torch.isfinite(v).all() for v in state.values())
        assert all(torch.count_nonzero(state[k+'.up.weight'])>0 for k in ['0','1'])
        assert tensor_hash(state.items())==done['final_adapter_state']
        checks.append(dict(arm=arm,checkpoint_sha256=done['checkpoint_sha256'],tensors=28,parameters=198016,
            shapes_finite=True,initial_state_exact=True,original_base_runtime_hash_unchanged=True,
            max_change_from_initial=max(float((v-initial[n]).abs().max()) for n,v in state.items())))
        traces[arm]=read(folder/'training_batch_trace.json');assert len(traces[arm])==147
        assert [r['step'] for r in traces[arm]]==list(range(1,148))
        if arm!='CE_ONLY':assert traces[arm]==traces['CE_ONLY']
        loss_rows=list(csv.DictReader((folder/'training_losses.csv').open(encoding='utf-8-sig')))
        meta=read(folder/'batch_contrast_metadata.json')
        assert len(loss_rows)==len(meta)==147
        for i,(row,entry,trace) in enumerate(zip(loss_rows,meta,traces[arm]),1):
            assert int(row['step'])==entry['step']==trace['step']==i
            assert np.isclose(float(row['total_loss']),float(row['original_loss'])+p['loss_weight'][arm]*float(row['SupCon_mean']),rtol=1e-6,atol=1e-6)
            ids=trace['ids'];labels=trace['labels'];keep=[];seen=set()
            for j,rid in enumerate(ids):
                if rid not in seen:keep.append(j);seen.add(rid)
            yy=np.array(labels)[keep];positive=yy[:,None]==yy[None,:];np.fill_diagonal(positive,False)
            for m in ['0','1']:
                mm=entry['contrast_metadata'][m]
                assert mm['retained_slots']==keep and mm['unique_records']==len(keep)
                assert mm['valid_anchors']==int(positive.any(1).sum()) and mm['directed_positive_pairs']==int(positive.sum())
        loss_summaries.append(dict(arm=arm,first_original=float(loss_rows[0]['original_loss']),last_original=float(loss_rows[-1]['original_loss']),
            first_SC=float(loss_rows[0]['SupCon_mean']),last_SC=float(loss_rows[-1]['SupCon_mean']),
            zero_valid_anchor_batches=sum(int(r['valid_anchors'])==0 for r in loss_rows),
            duplicate_record_batches=sum(int(r['unique_records'])<8 for r in loss_rows)))
        for step in [0,147]:
            data=dict(np.load(folder/('validation_step%04d.npz'%step),allow_pickle=False));logged=read(folder/('validation_step%04d.json'%step))
            assert len(data['ids'])==len(set(data['ids']))==79 and data['single'].shape==data['mean'].shape==(79,4)
            assert all(np.array_equal(data[k],references[k]) for k in ['ids','labels','counts'])
            if step==0:assert all(np.array_equal(data[k],references[k]) for k in ['single','mean'])
            results[arm,step]=data;metrics[arm,step]={}
            for kind in ['single','mean']:
                mm=evaluate(data[kind],data['labels'])['metrics']['softmax'];metrics[arm,step][kind]=mm
                for key in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:assert abs(mm[key]-logged['metrics'][kind][key])<1e-10
                assert mm['confusion_matrix']==logged['metrics'][kind]['confusion_matrix']
                metric_rows.append(dict(arm=arm,step=step,input=kind,**{key:100*mm[key] for key in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},correct=int((data[kind].argmax(1)==data['labels']).sum()),N=79))
                for c,cn in enumerate(CLASS_NAMES):
                    class_rows.append(dict(arm=arm,step=step,input=kind,class_name=cn,AP=100*mm['class_AP'][c],AUC=100*mm['class_AUC'][c],
                        Precision=100*mm['class_precision'][c],Recall=100*mm['recall'][c],F1=100*mm['class_F1'][c],
                        support=mm['class_support'][c],confusion_row=json.dumps(mm['confusion_matrix'][c])))
    y=references['labels'];pred={'START':references['mean'].argmax(1)}
    score={'START':references['mean']}
    for arm in p['arms']:pred[arm]=results[arm,147]['mean'].argmax(1);score[arm]=results[arm,147]['mean']
    changes={}
    for target,reference in [('CE_ONLY','START'),('CE_SUPCON','START'),('CE_SUPCON','CE_ONLY')]:
        changes[target+'_vs_'+reference]=dict(corrected=int(((pred[target]==y)&(pred[reference]!=y)).sum()),
            new_errors=int(((pred[target]!=y)&(pred[reference]==y)).sum()),changed=int((pred[target]!=pred[reference]).sum()))
    probabilities={k:softmax(z) for k,z in score.items()};sample_rows=[]
    for i,rid in enumerate(references['ids']):
        row=dict(record_id=str(rid),true_class=CLASS_NAMES[y[i]],OCT_count=int(references['counts'][i]))
        for key in pred:
            row[key+'_pred']=CLASS_NAMES[pred[key][i]]
            for c,cn in enumerate(CLASS_NAMES):row[key+'_p_'+cn]=float(probabilities[key][i,c])
        for target,reference in [('CE_ONLY','START'),('CE_SUPCON','START'),('CE_SUPCON','CE_ONLY')]:
            row[target+'_corrects_'+reference]=bool(pred[target][i]==y[i] and pred[reference][i]!=y[i])
            row[target+'_new_error_vs_'+reference]=bool(pred[target][i]!=y[i] and pred[reference][i]==y[i])
        sample_rows.append(row)
    base=metrics['CE_ONLY',0]['mean'];ce=metrics['CE_ONLY',147]['mean'];sc=metrics['CE_SUPCON',147]['mean']
    correct={key:int((value==y).sum()) for key,value in pred.items()}
    assert correct['START']==69
    protection=bool(sc['mS2']>=base['mS2']-1e-10 and sc['F1']>=base['F1']-1e-10 and np.all(np.array(sc['recall'])>=np.array(base['recall'])-1e-10))
    candidate=bool(correct['CE_SUPCON']>correct['START'] and correct['CE_SUPCON']>correct['CE_ONLY'] and protection)
    summary=dict(state='COMPLETED_AND_VERIFIED_CPU',primary='fixed147 mean',additional_updates_per_arm=147,total_additional_updates=294,
        mean_metrics={'START':base,'CE_ONLY':ce,'CE_SUPCON':sc},correct=correct,changes=changes,
        baseline_protection=protection,candidate_passed=candidate,
        difference_pp={reference:{k:100*(sc[k]-mm[k]) for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']} for reference,mm in [('START',base),('CE_ONLY',ce)]},
        initial_single_and_mean_logits_exact=True,actual147_batches_and_augmented_inputs_paired=True,
        original_base_state_unchanged=True,checkpoints=checks,training_loss_summaries=loss_summaries,
        finish_times={arm:read(OUT/arm/'completed.json')['time'] for arm in p['arms']},no_test=True,
        result_scope='Exploratory reused79; no independent generalization or statistical significance')
    csvsave('comparison_metrics.csv',metric_rows);csvsave('per_class_metrics.csv',class_rows);csvsave('per_sample_changes.csv',sample_rows)
    csvsave('checkpoint_verification.csv',checks);csvsave('source_SHA256.csv',[dict(path=k,sha256=v) for k,v in sorted(sources.items())])
    save('summary.json',summary)
    lines=['## Material Passport','类型：同起点、同预算的监督对比受控筛选；状态：CPU核验通过；范围：探索性seed0、反复开发的79例。','',
        '# 监督对比受控筛选结果','',('通过预先固定的额外分类收益筛选。' if candidate else '未通过预先固定的额外分类收益筛选。'),'',
        '| 条件 | mAP | mAUC | mS2 | Precision | Recall | F1 | Accuracy | 正确数 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key,mm in [('START',base),('CE_ONLY',ce),('CE_SUPCON',sc)]:
        lines.append('| '+key+' | '+' | '.join(f'{100*mm[k]:.4f}' for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'])+f" | {correct[key]}/79 |")
    lines+=['','# 受控条件与预算','',
        '两组均从已训练原MSRA第147步检查点开始，各增加147次更新，使用新的相同SGD优化器及重新开始的原147步warmup/50epoch余弦日程。不是冷启动基线，也不是继续使用历史优化器状态；总额外预算294更新。147步仍只覆盖日程warmup，不能代表充分训练结论。',
        '只训练原198016个MSRA参数。原骨干、INT、分类头、路由和detach均保留；原ProcessorEI.fit和优化器步骤保留，通过独立_backward包装添加损失。CE_ONLY权重0；CE_SUPCON权重0.1、温度0.07，均在运行前固定，无搜索。',
        '训练保留原随机单OCT和平衡1168行；两组147个实际ID、标签及增强张量SHA逐项一致。验证保留原第一阶段锚定/第二阶段全部OCT均值，单图仅作为次要结果。第0步两组single/mean logits均精确复现已有基线。',
        '仅评估0和147，主终点固定147，原Trainer历史best日志不用于主比较。只在对比项按完整ID去重和有效anchor归约，CE全部行保留；两模态分别计算对比损失，不强制跨模态对齐。','',
        '# 纠错、损害和类别','',json.dumps(changes,ensure_ascii=False),'',
        '逐类召回（no_amd/dry/PCV/wet）：'+json.dumps({k:mm['recall'] for k,mm in [('START',base),('CE_ONLY',ce),('CE_SUPCON',sc)]},ensure_ascii=False),
        '完整79例概率、预测、纠错及新增错误见per_sample_changes.csv，逐类AP/AUC/Precision/Recall/F1与混淆矩阵见per_class_metrics.csv。',
        '保护规则要求CE_SUPCON正确数严格超过起点69/79和同预算CE_ONLY，并保护起点mS2、MacroF1及全部类别召回；只减少额外微调退化不能称为超过原基线，只有AP/AUC改善也不能称新增分类纠错。','',
        '# 核验','',
        'CPU独立读取4份端点NPZ并统一Softmax计算8组总体和32组逐类指标，核对原始JSON。CPU严格加载两个compact checkpoint的28张量、形状、198016参数、有限性和非零up，校验SHA及初始/最终适配器状态。原模型参数缓冲区运行前后hash不变，历史输入文件SHA不变，实际训练Python均退出、exit0。',
        '训练loss日志及147次正对/去重元数据复算通过；原模型梯度None，MSRA梯度存在有限。新损失对MSRA连通的前期预检已通过，但连通本身不是有效性证据。','',
        '# 解释边界与停止','',
        '本次0.1是固定工程取值，0.07沿用诊断口径，未证明最优。短期受控收益或无收益均不能外推所有超参数/预算；没有自动改权重、追加训练、换种子或增加模块。',
        'dry只有19条唯一训练记录，平衡重复不增加病例；患者级独立性UNKNOWN，79例已反复开发，seed0在历史Test查看后探索性选择。不宣称独立泛化、统计显著、临床有效或独立创新已经成立。',
        '当前主智能体串行自审：信源核对原始NPZ/检查点/源码SHA和实际训练trace；逻辑区分起点、同预算对照、排名与纠错；未证实信息保持未知、不作因果根因推断。实验完成即停止，服务器保持开启。']
    with (DEST/'监督对比受控筛选报告.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    with (DEST/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:f.write('\n'.join(sha(x)+'  '+x.name for x in sorted(DEST.iterdir()) if x.is_file())+'\n')
    print(json.dumps(dict(state=summary['state'],correct=correct,candidate_passed=candidate,changes=changes,mean_metrics=summary['mean_metrics'])))

if __name__=='__main__':main()
