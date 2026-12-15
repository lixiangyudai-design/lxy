"""Saved-output independent verification only; never construct EI or optimize."""
from pathlib import Path
import csv,hashlib,json,sys
from datetime import datetime,timezone,timedelta
import numpy as np
import torch
H=Path(__file__).resolve().parent;V=H/'verified_download';ROOT=H.parents[1]
sys.dont_write_bytecode=True;sys.path.insert(0,str(H))
from single_label_metrics import evaluate


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,v):
    with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
    with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load(n):
    with np.load(V/n,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}


def main():
    manifest=read(V/'remote_result_manifest.json')
    assert all(sha(V/n)==m['sha256'] for n,m in manifest.items())
    p=read(V/'protocol.json');c=read(V/'completed.json');gate=read(V/'formal_entry_gate.json');post=read(V/'post_training_live_gate.json');fr=read(V/'frozen_state_check.json')
    assert c['state']=='completed' and c['updates']==147 and c['positive_lr_steps']==146
    assert c['loss']=='fusion CE only' and not c['auxiliary_losses'] and c['optimizer_instances']==1
    assert gate['state']=='PASSED_BEFORE_OPTIMIZER_CREATION' and gate['optimizer_instances']==0 and gate['max_forward_abs_difference']==0
    assert gate['label_free_new_feature_intervention_matches_all_paths'] and post['max_abs']==0
    assert fr['before']==fr['after']==p['full_model_state_sha256'] and fr['only_CDRA_updated']
    assert fr['original_parameters_and_buffers_unchanged'] and fr['every_step_exact_tensor_comparison']
    assert read(V/'process_completion_receipt.json')['training_process_not_running']
    expected=read(V/'input_SHA256.json')
    local_verified=[];remote_only=[]
    for remote,digest in expected.items():
        prefix='/root/autodl-tmp/ei_reproduction_20261017/code/'
        local=ROOT/remote[len(prefix):] if remote.startswith(prefix) else None
        if local is not None and local.is_file():
            assert sha(local)==digest,remote;local_verified.append(str(local))
        else:remote_only.append(remote)
    zero=load('validation_step0000.npz');end=load('validation_step0147.npz')
    for key in ['ids','labels','counts']:assert np.array_equal(zero[key],end[key])
    assert len(zero['ids'])==79 and len(set(zero['ids']))==79
    reference=ROOT/'reproduction/ei_raw_patch_region_probe_20261108/val_baseline_reference.npz'
    with np.load(reference,allow_pickle=False) as z:
        assert np.array_equal(zero['ids'],z['ids']) and np.array_equal(zero['labels'],z['labels'])
        assert np.array_equal(zero['logits'],z['baseline_logits'])
    metrics={};comparisons=[];class_rows=[];cls=p['class_order']
    for step,z in [(0,zero),(147,end)]:
        m=evaluate(z['logits'],z['labels'])['metrics']['softmax'];metrics[step]=m
        old=read(V/f'validation_step{step:04d}.json')['metrics']
        for key in m:
            assert np.allclose(np.asarray(m[key]),np.asarray(old[key]),rtol=0,atol=1e-12),key
        row=dict(model='EI+MSRA+mean+centered_median' if step==0 else 'baseline+CDRA_fixed147',step=step)
        row.update({k:100*m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1']})
        row['Accuracy']=100*m['accuracy'];row['correct']=int((z['logits'].argmax(1)==z['labels']).sum());row['N']=79
        comparisons.append(row)
        for i,name in enumerate(cls):
            class_rows.append(dict(step=step,class_name=name,support=m['class_support'][i],AP=100*m['class_AP'][i],AUC=100*m['class_AUC'][i],Precision=100*m['class_precision'][i],Recall=100*m['recall'][i],F1=100*m['class_F1'][i]))
    table('完整指标对比.csv',comparisons);table('逐类别指标.csv',class_rows)
    save('confusion_matrices.json',dict(class_order=cls,rows='true',columns='predicted',baseline=metrics[0]['confusion_matrix'],CDRA147=metrics[147]['confusion_matrix']))
    z0=zero['logits'].astype(np.float64);z1=end['logits'].astype(np.float64)
    def prob(z):
        v=np.exp(z-z.max(1,keepdims=True));return v/v.sum(1,keepdims=True)
    p0,p1=prob(z0),prob(z1);pred0=z0.argmax(1);pred1=z1.argmax(1);labels=zero['labels']
    rows=[]
    for i,rid in enumerate(zero['ids']):
        y=int(labels[i]);competitors=[k for k in range(4) if k!=y]
        b=int(pred0[i]);e=int(pred1[i]);corrected=b!=y and e==y;new_error=b==y and e!=y
        row=dict(record_id=str(rid),true_class=cls[y],OCT_candidates=int(zero['counts'][i]),baseline_prediction=cls[b],CDRA_prediction=cls[e],
                 corrected=corrected,new_error=new_error,prediction_changed=b!=e,
                 true_probability_baseline=p0[i,y],true_probability_CDRA=p1[i,y],
                 true_vs_strongest_wrong_margin_baseline=p0[i,y]-p0[i,competitors].max(),true_vs_strongest_wrong_margin_CDRA=p1[i,y]-p1[i,competitors].max())
        row.update({f'baseline_p_{name}':p0[i,k] for k,name in enumerate(cls)})
        row.update({f'CDRA_p_{name}':p1[i,k] for k,name in enumerate(cls)})
        rows.append(row)
    table('逐样本预测变化.csv',rows)
    gained=sum(x['corrected'] for x in rows);lost=sum(x['new_error'] for x in rows)
    assert gained==c['corrected']==0 and lost==c['new_errors']==1
    changes=[r for r in rows if r['prediction_changed']]
    assert sum(zero['logits'].argmax(1)==labels)==70 and sum(end['logits'].argmax(1)==labels)==69
    logs=[json.loads(line) for line in (V/'training_log.jsonl').read_text().splitlines() if line]
    assert len(logs)==147 and [r['step'] for r in logs]==list(range(1,148))
    assert sum(r['lr']>0 for r in logs)==146 and logs[0]['lr']==0
    for r in logs:
        assert np.isfinite(r['loss']) and all(np.isfinite(v) for v in r['gradient_norms'].values())
        assert r['original_state_equal'] and r['train_inference_equal'] and r['new_OCT_scores_and_second_module_consistent']
        assert max(r['CFP_max_residual_ratio'],r['OCT_max_residual_ratio'])<=p['stop_conditions']['residual_max_relative_L2']
        assert max(r['zero_gradient_streaks'].values())<10
    first_shared=min(r['step'] for r in logs if r['gradient_norms']['shared']>0)
    assert first_shared==3
    monitor=[read(v) for v in sorted(V.glob('status_step*.json'))]
    maxroute=max(x['monitor_max_route_L1_change'] for x in monitor)
    assert all(max(x['new_collapse_fraction_increase'])<0.5 for x in monitor)
    maxrf=max(r['CFP_max_residual_ratio'] for r in logs);maxro=max(r['OCT_max_residual_ratio'] for r in logs)
    trainrows=[]
    for r in logs:trainrows.append(dict(step=r['step'],loss=r['loss'],lr=r['lr'],CFP_gradient=r['gradient_norms']['CFP'],OCT_gradient=r['gradient_norms']['OCT'],shared_gradient=r['gradient_norms']['shared'],CFP_residual_ratio=r['CFP_max_residual_ratio'],OCT_residual_ratio=r['OCT_max_residual_ratio']))
    table('训练损失与梯度监控.csv',trainrows)
    start=torch.load(V/'cdra_step0000.pt',map_location='cpu',weights_only=True)
    final=torch.load(V/'cdra_step0147.pt',map_location='cpu',weights_only=True)
    assert sha(V/'cdra_step0147.pt')==c['endpoint_checkpoint_sha256']
    assert sum(v.numel() for v in final['cdra'].values())==149024
    assert all(torch.isfinite(v).all() for v in final['cdra'].values())
    assert all(torch.count_nonzero(start['cdra'][n])==0 for n in start['cdra'] if n.startswith(('cfp_residual.','oct_residual.')))
    checkpoint_changes={n:dict(shape=list(v.shape),finite=True,changed=not torch.equal(v,start['cdra'][n])) for n,v in final['cdra'].items()}
    assert all(x['changed'] for x in checkpoint_changes.values())
    save('checkpoint_CPU_audit.json',dict(parameters=149024,step=final['step'],SHA256=sha(V/'cdra_step0147.pt'),tensors=checkpoint_changes,original_weights_not_in_checkpoint=True))
    accepted=comparisons[1]['correct']>comparisons[0]['correct'] and all(metrics[147][k]>=metrics[0][k] for k in ['mAP','mAUC','mS2','F1']) and all(a>=b for a,b in zip(metrics[147]['recall'],metrics[0]['recall']))
    assert accepted==c['accepted_development_candidate']==False
    delta={k:100*(metrics[147][k]-metrics[0][k]) for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']}
    completed=datetime.fromtimestamp(c['unix'],timezone(timedelta(hours=8))).isoformat()
    new_error=[r for r in rows if r['new_error']][0]
    save('独立复核与三级自审.json',dict(source_review='PASS: downloaded45file SHA manifest, exact initial baseline arrays, current cache provenance and native image-entry gates',
        logic_review='PASS: only final fusion CE,147 optimizer calls,146 positive-lr calls, original full state exact, endpoint147 fixed,79-case changes and class metrics independently recomputed',
        unverified_review='No mechanism or generalization benefit established. Initial shared zero expected and first nonzero step3 observed. Small routing/residual changes do not prove their causal role in error.',
        verified_remote_files=len(manifest),local_inputs_also_verified=local_verified,remote_only_inputs=remote_only,
        first_shared_nonzero_gradient_step=first_shared,max_CFP_relative_residual=maxrf,max_OCT_relative_residual=maxro,
        max_fixed_monitor_route_L1_change=maxroute,parameter_updates_exceed_budget=False,extra_run=False,no_Test=True,
        accepted_candidate=False,engineering_gates_pass=True,stop=True))
    summary='| 条件 | mAP | mAUC | mS2 | Precision | Recall | F1 | Accuracy | 正确数 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    for row in comparisons:
        summary+='| '+('当前两模块基线' if row['step']==0 else '加CDRA，固定147步')+' | '+' | '.join(f"{row[k]:.4f}" for k in ['mAP','mAUC','mS2','Precision','Recall','F1','Accuracy'])+f" | {row['correct']}/79 |\n"
    report=f'''# CDRA正式入口一致性审查与单组融合监督实验报告

## Material Passport

类型：受控源码接入、工程回归及单组开发筛选。完成时间：{completed}（北京时间）。
结论：工程一致性通过；单组CDRA没有通过预定开发筛选。已停止，不追加训练或搜索。

## 1. 正式入口一致性

新入口为独立`cdra_entry.CDRAEntry`，历史EI源文件未改。图像入口实际调用原`EIFusion.forward()`，保留第一阶段、INT、MSRA、第二阶段及原头和路由，仅在postnorm CLS处通过临时hooks注入CDRA后的特征，并保留原第二模块修正。
缓存入口直接调用同一个原模型的分类头和路由，按历史候选槽位、B条记录批量重算逐图OCT分数；无效槽位被显式mask排除。
训练前在8条正式训练记录核对了真实图像捕获CLS与当前缓存、零初始化读出与权威基线、新逐图分数、原中位数修正和路由。最大前向差为0，检查在优化器创建前完成。
另执行固定、无标签的特征扰动：CFP第0维加0.25，每条记录最后一张OCT第1维加0.25；这是接口测试，不是训练或图像选择。真实原模型读出、正式缓存入口和隔离读出全部逐值相等，证实新分数沿正确路径进入第二模块。
第147步后再次调用公开图像入口，核对训练后的逐图分数、修正、路由和最终输出与缓存入口一致，最大差仍为0。

## 2. 来源与训练配置

基础检查点SHA256：`{p['base_checkpoint_sha256']}`。
MSRA检查点SHA256：`{p['adapter_sha256']}`。
完整原模型状态SHA256：`{p['full_model_state_sha256']}`，训练前后相同。
当前训练逐图CLS SHA256：`{p['train_OCT_sha256']}`；CFP来自同权重配对缓存，610条唯一训练记录ID、标签、offset、候选数与正式标注一致，原平衡采样为1168行。没有将重复行当作新增病例。
冻结原EI全部参数及缓冲区、INT、MSRA、分类头、路由；仅训练149,024参数CDRA，32维瓶颈，两个残差输出头零初始化。
seed0，batch8，147次优化器调用，损失仅为最终融合logits的四类CE，没有分支辅助损失、路由监督或其他新损失。
SGD，lr0.001，momentum0.95，weight_decay0.0001；沿用项目原CosineWithWarmup：warmup147步、总7350步、eta_min1e-7。原调度首步lr为0，因此146次调用学习率为正，没有补额外步骤。
原编码器已冻结，训练使用已有确定性预处理CLS缓存，未重新提取全量图像、未加入新数据增强。这是一组低成本读出适配，不能冒充原始全模型训练流程的同预算比较。
只评第0和147步，固定147为端点，不选中间最佳点。79例是已反复使用的开发集，不是独立评价，未访问Test。

## 3. 完整端点指标

以下均为百分数，mAP和mAUC使用Softmax概率，Precision、Recall、F1使用Macro。

{summary}
mAP变化{delta['mAP']:+.6f}个百分点，mAUC {delta['mAUC']:+.6f}个百分点；mS2 {delta['mS2']:+.6f}个百分点，Macro F1 {delta['F1']:+.6f}个百分点，Accuracy {delta['accuracy']:+.6f}个百分点。
属于排序指标略升、分类决策退化，不能写成整体性能改善。

四类召回率分别为：no_amd 100%→100%，dry 80%→75%，PCV 90%→90%，wet 84.2105%→84.2105%。
相对当前基线纠错{gained}例，新增错误{lost}例；全部预测类别改变记录数为{len(changes)}。
新增错误完整ID：`{new_error['record_id']}`；真实dry，原预测dry，CDRA后wet。
真类概率减最强错误类概率的边际从{new_error['true_vs_strongest_wrong_margin_baseline']:.9f}变为{new_error['true_vs_strongest_wrong_margin_CDRA']:.9f}。该值只描述已保存预测的边界跨越，不证明某个病灶或某一路分支是根因。

## 4. 八项保护条件执行

1. 每步检查输入、特征、分类输出、损失、梯度、CDRA参数及优化器状态有限；未触发NaN或Inf。
2. 原模型全部参数和缓冲区保留GPU快照，每步更新前后逐项torch.equal，端点再比较完整状态SHA；没有变化。
3. 每个CDRA参数要求grad不为None，按CFP、OCT、共享层记录范数和长期零梯度计数。共享层前两步为预期零，首次非零在第{first_shared}步；没有触发10步异常零梯度。
4. 每步将新逐图OCT特征重新经过同一原头，逐值复核新分数袋，再复核中位数修正。
5. 每步训练读出与推理读出logits逐值相等。
6. 固定训练8例的路由监测未触发预先规定的新塌缩或漂移条件，最大L1变化{maxroute:.9f}。全训练过程记录到CFP最大相对残差{100*maxrf:.6f}%、OCT {100*maxro:.6f}%，均未触发10%残差审查线。这些仅为工程监控，不证明路由或残差对所有患者可靠。
7. 训练缓存与原EI基础权重、MSRA权重、类别顺序和正式记录关联已核对。
8. 真实图像正式入口与隔离、缓存读出在训练前和训练后均通过，含新逐图分数、第二模块、原路由。

因此，这次退化没有被发现的断梯度、旧分数误用、冻结失败或数值异常所解释。不能据此推断唯一根因；只证明在这组固定配置和端点下，真实适配导致了开发集新增错误。

## 5. 决策、限制与保存

工程门槛通过不等于候选筛选通过。预先要求净增加正确分类，且mAP、mAUC、mS2、Macro F1和各类召回不低于基线；本轮未满足，CDRA不替换当前两模块基线。
没有辅助损失参与，因而不能把本轮退化归因为“辅助损失与融合损失冲突”；也不能据此证明融合监督普遍无效。
该结论只针对当前架构、seed0、单组147步、现有缓存和反复开发的79例。训练中dry只有19条唯一记录，患者映射未知，均为局限，未被证明是这次退化根因。
本轮不延长训练、不改学习率、不加辅助约束、不调其他模块、不换种子。完整检查点、日志、CSV、来源和失败保护规则保留，等待明确下一步指令。
端点检查点：`verified_download/cdra_step0147.pt`，SHA256：`{c['endpoint_checkpoint_sha256']}`。按固定端点保存，不是验证集挑选的最佳模型。
总运行耗时{c['elapsed_seconds']:.3f}秒，训练进程已退出；CUDA峰值allocated {c['peak_allocated_bytes']}字节、reserved {c['peak_reserved_bytes']}字节，含完整冻结模型及状态快照。没有执行关机或重启。
'''
    with (H/'CDRA正式入口与单组训练审计报告.md').open('x',encoding='utf-8') as f:f.write(report)
    save('final_status.json',dict(state='completed_not_accepted',completed_beijing=completed,engineering_pass=True,formal_entry_pass=True,
         updates=147,positive_lr_steps=146,fusion_only=True,baseline_correct=70,endpoint_correct=69,corrected=0,new_errors=1,
         new_error_record=new_error['record_id'],metric_delta_percentage_points=delta,no_further_training=True,no_Test=True))
    files=[p for p in H.rglob('*') if p.is_file() and p.name not in ['SHA256SUMS.txt','ssh_receipts.jsonl','auth_bridge.py'] and '__pycache__' not in p.parts]
    with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
        for p in sorted(files):f.write(sha(p)+'  '+p.relative_to(H).as_posix()+'\n')
    print(json.dumps(dict(completed=completed,accepted=False,first_shared_gradient=first_shared,new_error=new_error,
         max_residual_CFP=maxrf,max_residual_OCT=maxro,max_monitor_route_L1=maxroute,metrics=comparisons),ensure_ascii=False))


if __name__=='__main__':main()
