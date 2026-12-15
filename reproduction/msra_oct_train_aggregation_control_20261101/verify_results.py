"""CPU-only independent saved-output, source, pairing and checkpoint audit."""
from pathlib import Path
import json,csv,hashlib,sys,datetime
import numpy as np
import torch
from torch import nn
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1];sys.path.insert(0,str(ROOT))
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate,CLASS_NAMES
from reproduction.smsa_patch_adapter import PatchSMSAAdapter
from reproduction.shared_gate_control_20261019 import tensor_hash

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(8*1024*1024):h.update(b)
    return h.hexdigest()
def save(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(p,rows):
    with Path(p).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def arr(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def softmax(z):
    x=z.astype('float64');x=np.exp(x-x.max(1,keepdims=True));return x/x.sum(1,keepdims=True)

def main():
    torch.set_num_threads(4);dest=OUT/'verification';dest.mkdir(exist_ok=False)
    p=read(OUT/'protocol.json');assert read(OUT/'train_serial_completed.json')['total_updates']==294
    pre=read(OUT/'preflight/passed.json');assert pre['state']=='passed' and pre['updates']==pre['optimizer_instances']==0
    ref=arr(OUT/'historical_start_val.npz');results={};mm={};checks=[];metrics=[];classes=[];traces={};sources={}
    initial=torch.load(p['initial_adapter_checkpoint'],map_location='cpu',weights_only=True)['adapter_state']
    for arm in p['arms']:
        folder=OUT/arm;done=read(folder/'completed.json');init=read(folder/'initialization.json')
        assert not (folder/'failed.json').exists() and done['state']=='completed' and done['iterations']==147
        assert read(OUT/(arm+'_exit.json'))['exit_code']==read(folder/'exit.json')['exit_code']==0
        assert done['base_state_unchanged'] and done['adapter_parameters_changed'] and done['source_inputs_unchanged']
        assert init['base_state_sha256']==p['base_state_sha256'] and init['adapter_state_sha256']==p['initial_adapter_state_sha256']
        pid=read(folder/'started.json')['pid'];assert not Path('/proc',str(pid)).exists()
        for path,h in init['source_input_sha256'].items():
            if path not in sources:sources[path]=sha(path)
            assert sources[path]==h,path
        cp=Path(done['checkpoint']);assert sha(cp)==done['checkpoint_sha256']
        bundle=torch.load(cp,map_location='cpu',weights_only=True);state=bundle['adapter_state']
        assert bundle['arm']==arm and bundle['base_checkpoint_sha256']==p['base_checkpoint_sha256']
        expected=nn.ModuleDict({k:PatchSMSAAdapter() for k in ['0','1']});expected.load_state_dict(state,strict=True)
        assert len(state)==28 and sum(v.numel() for v in state.values())==198016
        assert all(torch.isfinite(v).all() for v in state.values())
        assert tensor_hash(state.items())==done['final_adapter_state']
        checks.append(dict(arm=arm,checkpoint_sha256=done['checkpoint_sha256'],tensor_count=28,parameters=198016,
            original_base_unchanged=True,finite_shapes_passed=True,max_adapter_change=max(float((v-initial[n]).abs().max()) for n,v in state.items())))
        traces[arm]=read(folder/'training_batch_trace.json');assert len(traces[arm])==147
        assert [r['step'] for r in traces[arm]]==list(range(1,148))
        if arm!='SINGLE':assert traces[arm]==traces['SINGLE']
        loss=list(csv.DictReader((folder/'training_losses.csv').open(encoding='utf-8-sig')))
        assert len(loss)==147 and all(np.isfinite(float(r['total_loss'])) for r in loss)
        gradients=read(folder/'training_gradient_probes.json');assert len(gradients)==84
        assert all(np.isfinite(r['gradient_norm']) and r['gradient_norm']>0 for r in gradients)
        for step in [0,147]:
            a=arr(folder/f'validation_step{step:04d}.npz');logged=read(folder/f'validation_step{step:04d}.json')
            assert a['mean'].shape==a['single'].shape==(79,4) and len(set(a['ids']))==79
            assert all(np.array_equal(a[k],ref[k]) for k in ['ids','labels','counts'])
            if step==0:assert all(np.array_equal(a[k],ref[k]) for k in ['single','mean'])
            results[arm,step]=a
            for kind in ['single','mean']:
                m=evaluate(a[kind],a['labels'])['metrics']['softmax'];mm[arm,step,kind]=m
                for key in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:assert abs(m[key]-logged['metrics'][kind][key])<1e-12
                assert m['confusion_matrix']==logged['metrics'][kind]['confusion_matrix']
                metrics.append(dict(arm=arm,step=step,input=kind,**{key:100*m[key] for key in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},correct=int((a[kind].argmax(1)==a['labels']).sum()),N=79))
                for c,cn in enumerate(CLASS_NAMES):
                    classes.append(dict(arm=arm,step=step,input=kind,class_name=cn,AP=100*m['class_AP'][c],AUC=100*m['class_AUC'][c],
                        Precision=100*m['class_precision'][c],Recall=100*m['recall'][c],F1=100*m['class_F1'][c],confusion_row=json.dumps(m['confusion_matrix'][c])))
    # Train/val formal record separation; no identity inference and no Test reads.
    trainanno=ROOT/'datasplit/mmc-amd_train_balance/anno.txt';valanno=ROOT/'datasplit/mmc-amd_val/anno.txt'
    train_ids={s.split('\t')[0] for s in trainanno.read_text().splitlines()};val_ids={s.split('\t')[0] for s in valanno.read_text().splitlines()}
    assert len(train_ids)==610 and len(val_ids)==79 and not train_ids.intersection(val_ids)
    seen={rid for batch in traces['SINGLE'] for rid in batch['ids']};assert seen<=train_ids and not seen.intersection(val_ids)
    pred={'START':ref['mean'].argmax(1)};scores={'START':ref['mean']};y=ref['labels'];changes={}
    for arm in p['arms']:scores[arm]=results[arm,147]['mean'];pred[arm]=scores[arm].argmax(1)
    for target,base in [('SINGLE','START'),('BAG_MEAN','START'),('BAG_MEAN','SINGLE')]:
        changes[target+'_vs_'+base]=dict(corrected=int(((pred[target]==y)&(pred[base]!=y)).sum()),new_errors=int(((pred[target]!=y)&(pred[base]==y)).sum()),prediction_changes=int((pred[target]!=pred[base]).sum()))
    probabilities={key:softmax(v) for key,v in scores.items()};rows=[]
    for i,rid in enumerate(ref['ids']):
        row=dict(record_id=str(rid),true_class=CLASS_NAMES[y[i]],OCT_count=int(ref['counts'][i]))
        for key in pred:
            row[key+'_prediction']=CLASS_NAMES[pred[key][i]]
            for c,cn in enumerate(CLASS_NAMES):row[key+'_p_'+cn]=float(probabilities[key][i,c])
        for target,base in [('SINGLE','START'),('BAG_MEAN','START'),('BAG_MEAN','SINGLE')]:
            row[target+'_corrects_'+base]=bool(pred[target][i]==y[i] and pred[base][i]!=y[i])
            row[target+'_new_error_vs_'+base]=bool(pred[target][i]!=y[i] and pred[base][i]==y[i])
        rows.append(row)
    start=mm['SINGLE',0,'mean'];single=mm['SINGLE',147,'mean'];bag=mm['BAG_MEAN',147,'mean']
    counts={k:int((v==y).sum()) for k,v in pred.items()}
    protect=bool(bag['mS2']>=start['mS2']-1e-12 and bag['F1']>=start['F1']-1e-12 and np.all(np.array(bag['recall'])>=np.array(start['recall'])-1e-12))
    candidate=counts['BAG_MEAN']>69 and counts['BAG_MEAN']>counts['SINGLE'] and protect
    support=bool(counts['BAG_MEAN']>counts['SINGLE'] and bag['mS2']>=single['mS2']-1e-12 and bag['F1']>=single['F1']-1e-12 and np.all(np.array(bag['recall'])[1:3]>=np.array(single['recall'])[1:3]-1e-12))
    historical=ROOT/'reproduction/msra_supcon_paired_screen_20261101/CE_ONLY'
    oldtrace=read(historical/'training_batch_trace.json');old147=arr(historical/'validation_step0147.npz')
    old_pair=all(a['ids']==b['ids'] and a['labels']==b['labels'] and a['shared_augmented_sha256']==b['augmented_input_sha256'] for a,b in zip(traces['SINGLE'],oldtrace))
    old_exact=bool(np.array_equal(results['SINGLE',147]['mean'],old147['mean']))
    summary=dict(state='COMPLETED_AND_VERIFIED_CPU',correct=counts,mean_metrics={'START':start,'SINGLE':single,'BAG_MEAN':bag},changes=changes,
        baseline_protection=protect,candidate_passed=bool(candidate),train_aggregation_hypothesis_supported_this_run=support,
        paired147_training_inputs=True,train_unique_records=len(train_ids),val_unique_records=len(val_ids),record_disjoint=True,patient_independence='UNKNOWN',
        preflight=pre,checkpoints=checks,additional_updates_per_arm=147,total_additional_updates=294,
        historical_CE_ONLY_common_batches_exact=old_pair,historical_CE_ONLY_endpoint_logits_exact=old_exact,
        no_test=True,stop_after_this_trial=True,finish_times={a:read(OUT/a/'completed.json')['time'] for a in p['arms']})
    table(dest/'comparison_metrics.csv',metrics);table(dest/'per_class_metrics.csv',classes);table(dest/'per_sample_changes.csv',rows)
    table(dest/'checkpoint_verification.csv',checks);table(dest/'source_SHA256.csv',[dict(path=k,sha256=v) for k,v in sources.items()])
    save(dest/'summary.json',summary)
    lines=['## Material Passport','类型：第二阶段训练聚合方式的同起点同预算受控实验；状态：CPU复核通过。','',
        '# 第二步实验结果','',('通过预先固定的超过原基线筛选。' if candidate else '未通过预先固定的超过原基线筛选。'),'',
        '| 条件 | mAP | mAUC | mS2 | Macro Precision | Macro Recall | Macro F1 | Accuracy | 正确数 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key,m in [('START',start),('SINGLE',single),('BAG_MEAN',bag)]:lines.append('| '+key+' | '+' | '.join(f'{100*m[k]:.4f}' for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'])+f' | {counts[key]}/79 |')
    lines+=['','# 受控范围','两组从同一个已训练MSRA检查点开始，均重新建立相同原SGD+147步warmup/7350步日程，各额外147次更新，总294。只评估0和147，固定147为主终点，不挑中间最好点。',
        '仅原198016个MSRA参数可训练，无新模块/损失/权重。分类头、INT投影、原路由及detach保持；原骨干及缓冲不变。完整ProcessorEI.fit保留；受原detach影响，能传到MSRA的是第二阶段辅助CE，不宣称最终融合CE已经连接到MSRA。',
        'SINGLE沿用随机单图。BAG_MEAN固定相同第一阶段随机锚点，第二阶段逐图原I=1计算，排序后post-norm OCT CLS可微均值接入原分类头/路由。每张候选只计一次；单图记录严格恒等。第一阶段训练随机、验证排序首张的差异仍保留。',
        '两组147批实际ID、标签、随机锚点、共有增强输入hash和额外候选增强hash完全一致。额外图像输入增加计算/观察量，所以同更新预算不等于同FLOPs；不将收益单独归于某个池化算子的数学优势。',
        '预检无优化器、无更新，79例可微bag输出精确复现权威均值缓存；28个MSRA参数与每张实际使用的OCT视图均有有限非零梯度，原参数梯度None，全部状态哈希不变。正式两组第0步均精确复现single/mean。','',
        '# 纠错与类别取舍',json.dumps(changes,ensure_ascii=False),'',
        '逐类召回no_amd/dry/PCV/wet：'+json.dumps({k:m['recall'] for k,m in [('START',start),('SINGLE',single),('BAG_MEAN',bag)]},ensure_ascii=False),
        '全部79例详见per_sample_changes.csv，逐类AP/AUC/Precision/Recall/F1及混淆矩阵详见per_class_metrics.csv。','',
        '# 结论边界','本组支持训练聚合假设：'+str(support)+'；超过原基线候选：'+str(candidate)+'。仅减轻相对SINGLE的退化，不能称为超过原69/79基线。未见保护也不能据此证明所有bag训练策略无效。',
        '这是一次短预算、固定种子探索。学习率只覆盖原日程warmup，未改变增强、损失、类别样本多样性或路由。即使有差异，也不足以把所有历史失败归为训练输入不一致，更未证明唯一训练根因。',
        'dry仅19条唯一训练记录，1168平衡行不增加独立病例；训练/验证记录不重叠但患者独立性UNKNOWN。79例反复开发，seed0在历史Test查看后探索选择。不作显著性、独立泛化、临床效果或创新性成立的主张。','',
        '# 核验与停止','CPU检查两个28张量198016参数检查点SHA/形状/有限性、原基底运行hash不变，独立复算8组总体和32组逐类指标；所有历史输入哈希未变，两个实际训练Python退出。',
        '信源自审：源文件和实际输出核验；逻辑自审：区分起点、同预算、排名与纠错；未证实信息自审：不承诺修复或外推。完成后停止，不追加训练、参数搜索、种子或下一项实验；服务器保持开启。']
    with (dest/'第二阶段OCT训练聚合对照报告.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    save(dest/'completion_review.json',dict(state='PASS',source_review='Original hashes, strict initialization, native forward and raw NPZ/checkpoint checked',logic_review='Fixed matched147; all errors and class tradeoffs; extra views increase compute disclosed',unverified_review='No unique-cause, generalization or novelty claim; original detach retained; no Test; no followup'))
    print(json.dumps(dict(correct=counts,candidate_passed=candidate,alignment_hypothesis=support,changes=changes,mean_metrics=summary['mean_metrics'])))

if __name__=='__main__':main()
