"""CPU-only recomputation of fixed endpoints, compact checkpoints and pairing."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
import torch
from torch import nn
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1];sys.path.insert(0,str(ROOT))
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate,CLASS_NAMES
from reproduction.shared_gate_control_20261019 import tensor_hash
from reproduction.smsa_patch_adapter import PatchSMSAAdapter
from reproduction.msra_scale_condition_control_20261031.model_control import StableScaleAdapter
DEST=OUT/'verification'
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(n,z):
    with (DEST/n).open('x',encoding='utf-8') as f:json.dump(z,f,ensure_ascii=False,indent=2)
def csvsave(n,rows):
    assert rows
    with (DEST/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load_prediction(path,logged=None):
    z=dict(np.load(path,allow_pickle=False))
    assert z['single'].shape==z['mean'].shape==(79,4) and len(set(z['ids']))==79
    assert np.isfinite(z['single']).all() and np.isfinite(z['mean']).all()
    metrics={k:evaluate(z[k],z['labels'])['metrics']['softmax'] for k in ['single','mean']}
    if logged:
        for kind in metrics:
            for key in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:
                assert abs(metrics[kind][key]-logged['metrics'][kind][key])<1e-10,(str(path),kind,key)
    return z,metrics
def softmax(x):
    x=x.astype(np.float64);p=np.exp(x-x.max(1,keepdims=True));return p/p.sum(1,keepdims=True)


def main():
    torch.set_num_threads(4)
    assert (OUT/'train_serial_completed.json').exists() and not DEST.exists();DEST.mkdir()
    protocol=read(OUT/'protocol.json');arms=protocol['arms'];results={};sources={};checkpoints=[];traces={};gate_stats=[]
    metric_rows=[];class_rows=[]
    for arm in arms:
        folder=OUT/arm;done=read(folder/'completed.json');init=read(folder/'initialization.json')
        assert not (folder/'failed.json').exists()
        assert done['state']=='completed' and done['iterations']==147
        assert read(OUT/(arm+'_exit.json'))['exit_code']==0
        assert done['base_state_unchanged'] and done['adapter_parameters_changed'] and done['source_inputs_unchanged']
        assert init['base_state_sha256']==protocol['base_state_sha256']
        for path,h in init['source_input_sha256'].items():
            if path not in sources:sources[path]=sha(Path(path))
            assert sources[path]==h,path
        pid=read(folder/'started.json')['pid'];proc=Path('/proc')/str(pid)
        if proc.exists():assert 'run_trial.py' not in (proc/'cmdline').read_bytes().decode()
        cp=Path(done['checkpoint']);assert sha(cp)==done['checkpoint_sha256']
        bundle=torch.load(cp,map_location='cpu',weights_only=True)
        assert bundle['format']=='adapter_only_fixed_base_v1' and bundle['arm']==arm
        assert bundle['base_checkpoint_sha256']==protocol['base_checkpoint_sha256']
        factory=PatchSMSAAdapter if arm=='A_MSRA' else StableScaleAdapter
        expected=nn.ModuleDict({key:factory() for key in ['0','1']})
        initial={n:v.clone() for n,v in expected.state_dict().items()}
        assert tensor_hash(initial.items())==init['adapter_state_sha256']
        state=bundle['adapter_state'];expected.load_state_dict(state,strict=True)
        assert all(torch.isfinite(v).all() for v in state.values())
        count=sum(v.numel() for v in state.values());assert count==(198016 if arm=='A_MSRA' else 204968)
        assert all(torch.count_nonzero(state[k+'.up.weight'])>0 for k in ['0','1'])
        checkpoints.append(dict(arm=arm,sha256=done['checkpoint_sha256'],parameters=count,tensors=len(state),
            base_reference_SHA256=protocol['base_checkpoint_sha256'],base_runtime_state_hash_exact=True,
            adapter_state_shapes_finite=True,max_parameter_change=max(float((v-initial[n]).abs().max()) for n,v in state.items()),
            gate_last_weight_max_change=(max(float((state[k+'.gate.2.weight']-initial[k+'.gate.2.weight']).abs().max()) for k in ['0','1']) if arm!='A_MSRA' else 'NOT_APPLICABLE')))
        traces[arm]=read(folder/'training_batch_trace.json');assert len(traces[arm])==147
        assert [r['step'] for r in traces[arm]]==list(range(1,148))
        if arm!='A_MSRA':assert traces[arm]==traces['A_MSRA']
        results[arm]={}
        for step in [0,147]:
            z,m=load_prediction(folder/('validation_step%04d.npz'%step),read(folder/('validation_step%04d.json'%step)))
            results[arm][step]=(z,m)
            if arm!='A_MSRA':
                a=results['A_MSRA'][step][0]
                assert np.array_equal(z['ids'],a['ids']) and np.array_equal(z['labels'],a['labels'])
                if step==0:assert all(np.array_equal(z[k],a[k]) for k in ['single','mean','counts'])
            for kind in ['single','mean']:
                mm=m[kind];correct=int((z[kind].argmax(1)==z['labels']).sum())
                metric_rows.append(dict(arm=arm,step=step,input=kind,**{k:mm[k]*100 for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},correct=correct,N=79))
                for c,cn in enumerate(CLASS_NAMES):
                    class_rows.append(dict(arm=arm,step=step,input=kind,class_name=cn,support=mm['class_support'][c],
                        Precision=mm['class_precision'][c]*100,Recall=mm['recall'][c]*100,F1=mm['class_F1'][c]*100,
                        AP=mm['class_AP'][c]*100,AUC=mm['class_AUC'][c]*100,confusion_row=json.dumps(mm['confusion_matrix'][c])))
            if arm!='A_MSRA':
                gates=read(folder/('validation_gates_step%04d.json'%step));weights=np.array([g['weights'] for g in gates])
                assert len(weights)==79+int(z['counts'].sum()) and weights.shape[1]==4
                assert np.allclose(weights.sum(1),1,atol=1e-6) and np.all(weights>=0)
                if step==0:assert np.array_equal(weights,np.full_like(weights,.25))
                gate_stats.append(dict(arm=arm,step=step,rows=len(weights),max_deviation_from_uniform=float(np.abs(weights-.25).max()),
                    exact_uniform_rows=int(np.all(weights==.25,axis=1).sum()),mean_weights=json.dumps(weights.mean(0).tolist()),
                    scale_weight_std=json.dumps(weights.std(0).tolist())))
    assert sources[protocol['base_checkpoint']]==protocol['base_checkpoint_sha256']
    assert read(OUT/'B_SELF/initialization.json')['adapter_state_sha256']==read(OUT/'C_INT/initialization.json')['adapter_state_sha256']
    roll,rollm=load_prediction(OUT/'C_INT/context_roll147.npz',read(OUT/'C_INT/context_roll147.json'))
    final={a:results[a][147][0] for a in arms};y=final['A_MSRA']['labels']
    assert all(np.array_equal(roll[k],final['C_INT'][k]) for k in ['ids','labels','counts'])
    probs={a:softmax(final[a]['mean']) for a in arms};pred={a:probs[a].argmax(1) for a in arms}
    cases=[];changes={}
    for target,reference in [('B_SELF','A_MSRA'),('C_INT','A_MSRA'),('C_INT','B_SELF')]:
        changes[target+'_vs_'+reference]=dict(corrected=int(((pred[target]==y)&(pred[reference]!=y)).sum()),
            new_errors=int(((pred[target]!=y)&(pred[reference]==y)).sum()),changed=int((pred[target]!=pred[reference]).sum()))
    for i,rid in enumerate(final['A_MSRA']['ids']):
        row=dict(record_id=str(rid),true_class=CLASS_NAMES[y[i]],OCT_count=int(final['A_MSRA']['counts'][i]))
        for a in arms:
            row[a+'_pred']=CLASS_NAMES[pred[a][i]]
            for c,cn in enumerate(CLASS_NAMES):row[a+'_p_'+cn]=float(probs[a][i,c])
        row['C_corrects_A']=bool(pred['A_MSRA'][i]!=y[i] and pred['C_INT'][i]==y[i])
        row['C_new_error_vs_A']=bool(pred['A_MSRA'][i]==y[i] and pred['C_INT'][i]!=y[i])
        row['C_corrects_B']=bool(pred['B_SELF'][i]!=y[i] and pred['C_INT'][i]==y[i])
        row['C_new_error_vs_B']=bool(pred['B_SELF'][i]==y[i] and pred['C_INT'][i]!=y[i]);cases.append(row)
    cm={a:results[a][147][1]['mean'] for a in arms};correct={a:int((pred[a]==y).sum()) for a in arms}
    protection=bool(cm['C_INT']['mS2']>=cm['A_MSRA']['mS2']-1e-10 and cm['C_INT']['F1']>=cm['A_MSRA']['F1']-1e-10 and np.all(np.array(cm['C_INT']['recall'])>=np.array(cm['A_MSRA']['recall'])-1e-10))
    classification_support=bool(correct['C_INT']>correct['A_MSRA'] and correct['C_INT']>correct['B_SELF'] and protection)
    rolled_labels=np.concatenate([np.roll(y[i:i+8],1) for i in range(0,len(y),8)])
    for kind in ['single','mean']:
        mm=rollm[kind]
        metric_rows.append(dict(arm='C_CONTEXT_ROLL',step=147,input=kind,**{k:mm[k]*100 for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},correct=int((roll[kind].argmax(1)==y).sum()),N=79))
        for c,cn in enumerate(CLASS_NAMES):
            class_rows.append(dict(arm='C_CONTEXT_ROLL',step=147,input=kind,class_name=cn,support=mm['class_support'][c],Precision=mm['class_precision'][c]*100,Recall=mm['recall'][c]*100,F1=mm['class_F1'][c]*100,AP=mm['class_AP'][c]*100,AUC=mm['class_AUC'][c]*100,confusion_row=json.dumps(mm['confusion_matrix'][c])))
    rollpred=roll['mean'].argmax(1)
    rollchange=dict(same_label_context_pairs=int((rolled_labels==y).sum()),total_pairs=79,changed=int((rollpred!=pred['C_INT']).sum()),corrected=int(((rollpred==y)&(pred['C_INT']!=y)).sum()),
        new_errors=int(((rollpred!=y)&(pred['C_INT']==y)).sum()),max_abs_logits_difference=float(np.abs(roll['mean']-final['C_INT']['mean']).max()),
        mAP_difference_pp=(rollm['mean']['mAP']-cm['C_INT']['mAP'])*100)
    historical_path=ROOT/'reproduction/ei_oct_multi_instance_zero_train_20261025/layout_consistent_run/val_per_OCT_CLS.npz'
    historical=np.load(historical_path,allow_pickle=False)
    assert np.array_equal(historical['ids'],final['A_MSRA']['ids']) and np.array_equal(historical['labels'],y)
    historical_compare=dict(source=str(historical_path),sha256=sha(historical_path),
        A147_mean_exact=bool(np.array_equal(historical['mean_logits'],final['A_MSRA']['mean'])),
        A147_mean_max_difference=float(np.abs(historical['mean_logits']-final['A_MSRA']['mean']).max()),
        A147_single_exact=bool(np.array_equal(historical['single_logits'],final['A_MSRA']['single'])))
    summary=dict(state='COMPLETED_AND_VERIFIED',arms=arms,updates_per_arm=147,total_updates=441,primary_endpoint='fixed147 mean',
        rows=metric_rows,changes=changes,protection=protection,extra_INT_classification_support=classification_support,
        context_roll=rollchange,gate_statistics=gate_stats,historical_comparison=historical_compare,
        paired_147_batches_and_augmented_inputs_exact=True,original_base_hash_unchanged_all_arms=True,no_test=True,
        completed_times={a:read(OUT/a/'completed.json')['time'] for a in arms})
    csvsave('comparison_metrics.csv',metric_rows);csvsave('per_class_metrics.csv',class_rows)
    csvsave('per_sample_changes.csv',cases);csvsave('gate_statistics.csv',gate_stats)
    csvsave('checkpoint_verification.csv',checkpoints)
    csvsave('source_SHA256.csv',[dict(path=p,sha256=h) for p,h in sorted(sources.items())])
    save('summary.json',summary)
    title='支持本轮额外分类收益' if classification_support else '未通过本轮额外分类收益筛选'
    lines=['# MSRA尺度条件受控筛选报告','','## Material Passport','Type: paired controlled training screen; status: COMPLETED_AND_VERIFIED; scope: exploratory seed0 reused79 development records.','',
      '## 结论','',title+'。主比较固定为每组第147步的多OCT均值，不使用验证集选择中间点。','',
      '| 条件 | mAP | mAUC | mS2 | Precision | Recall | F1 | Accuracy | 正确数 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in metric_rows:
        if row['step']==147 and row['input']=='mean':lines.append('| '+row['arm']+' | '+' | '.join(f'{row[k]:.4f}' for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'])+f" | {row['correct']}/79 |")
    lines+=['','## 受控条件与真实输入配对','','A原MSRA198016参数；B/C新结构204968参数，参数初值逐值一致。所有组从原EI最佳441步完整checkpoint开始，冻结原EI，保留原Trainer/Accelerate、SGD、损失与50epoch余弦日程（首epoch warmup），只更新147步。该短筛选不是充分训练结论。','',
      '训练保留原随机单OCT，验证同时报告原单图及第一阶段锚定/第二阶段全部OCT均值。三组147个真实训练批次的ID、标签和增强后张量哈希逐项相同。额外均值验证保存并恢复主进程Python/NumPy/CPU/CUDA RNG。','',
      'B以最后block前的当前分支CLS作为条件，已包含原INT影响；C以第一阶段原始跨模态prompt作为条件。因此比较的是额外条件来源与特征层级，不是有/无跨模态交互。原INT、分类头、路由及detach均保留，适配器仍通过第二阶段辅助损失学习。','',
      'B/C控制器及尺度混合统一FP32，骨干BF16/SDPA。不能把相对原MSRA的变化全部归因于INT，必须同时看B对照。', '',
      '## 逐样本及类别取舍','',json.dumps(changes,ensure_ascii=False),'',
      '各类召回：'+json.dumps({a:cm[a]['recall'] for a in arms},ensure_ascii=False),'',
      '## 门控与冻结干预','',json.dumps(gate_stats,ensure_ascii=False),'',
      '仅在训练后的C冻结模型中，将每个固定验证批次的适配器条件循环移位1，不改变原INT输入或任何参数。相对正确配对：'+json.dumps(rollchange,ensure_ascii=False),'',
      '批内移位可能仍把同一真实类别的记录互换，上述same_label_context_pairs据标签事后统计；规则未根据标签制定。该诊断破坏程度有限，也未移除原骨干INT，因此无变化不能证明跨模态信息无用。参数改变可能包含weight decay，不能单凭权重改变认定学会利用INT；概率或门控改变也不等于新增分类纠错。','',
      '## 历史基线核对','',json.dumps(historical_compare,ensure_ascii=False),'',
      '历史缓存只作来源核对，主比较使用本轮新配对的A/B/C固定147步，不以历史最佳点替代本轮失败点。','',
      '## 审计与限制','','小型checkpoint保存适配器及原EI checkpoint SHA，需按记录的arm、源码与原基线共同重建；不是可直接加载到裸EI的完整权重。CPU核对参数键、形状、有限性、计数和SHA，原模型状态在每组运行前后哈希一致。','',
      '单探索性seed0，历史Test查看后选择；79例反复开发，患者独立性未核实，dry仅19条唯一训练记录。不能宣称独立泛化、统计显著或创新性已经成立。147步无收益不能证明方法在任何预算下无效，本轮也不因此自动增加预算。','',
      '## 当前主智能体三级串行自审','','信源：原始缓存和全部6个端点、来源SHA、compact checkpoints、原状态哈希和训练批次trace核验。','逻辑：固定147步主终点，单图/均值分开，准确率与排序变化分开，纠错/新增错误同时报告。','未证实：不把当前分支CLS当纯单模态、不把条件移位敏感性当临床因果，不把短期无收益当原理无效。本轮结束停止，不自动追加训练；服务器保持开启。']
    with (DEST/'MSRA尺度条件受控筛选报告.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    with (DEST/'SHA256SUMS.txt').open('x') as f:f.write('\n'.join(sha(p)+'  '+p.name for p in sorted(DEST.iterdir()) if p.is_file())+'\n')
    print(json.dumps(summary))


if __name__=='__main__':main()
