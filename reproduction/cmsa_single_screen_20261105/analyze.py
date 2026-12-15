"""Independent local verification of downloaded small CMSA screen artifacts."""
from pathlib import Path
import csv,datetime,hashlib,importlib.util,json,math
import numpy as np
import torch
from sklearn.metrics import average_precision_score,roc_auc_score,confusion_matrix,precision_recall_fscore_support
H=Path(__file__).resolve().parent;D=H/'verified_download';R=H.parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def arr(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def write(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def prob(z):
 z=z.astype(np.float64);v=np.exp(z-z.max(1,keepdims=True));return v/v.sum(1,keepdims=True)
m=read(D/'delivery_manifest.json');c=read(D/'completed.json');f=read(D/'frozen_state_check.json');p=read(H/'run_config.json')
assert all(sha(D/n)==v['sha256'] and (D/n).stat().st_size==v['bytes'] for n,v in m['files'].items())
assert c['state']=='completed' and c['updates']==147 and c['selected_step']==147 and c['validation_steps']==[0,147]
assert read(D/'pipeline_exit.json')['exit_code']==0 and not m['actual_python_alive']
assert f['before']==f['after']==p['original_model_state'] and f['new_buffers_before']==f['new_buffers_after'] and f['new_before']!=f['new_after']
assert sha(D/'cmsa_step0147.pt')==c['checkpoint_sha256'] and sha(D/'cmsa_step0000.pt')==c['initial_checkpoint_sha256']
cp0=torch.load(D/'cmsa_step0000.pt',map_location='cpu',weights_only=True);cp=torch.load(D/'cmsa_step0147.pt',map_location='cpu',weights_only=True)
import sys
sys.path.insert(0,str(H))
from adapter_runtime import IsolatedBottleneckCMSA
op=IsolatedBottleneckCMSA();op.load_state_dict(cp['cmsa_state'],strict=True);assert sum(v.numel() for v in op.parameters())==236097
assert cp['step']==147 and cp['original_model_state']==p['original_model_state'] and cp['config_sha256']==sha(H/'run_config.json')
assert all(torch.isfinite(v).all() for v in cp['cmsa_state'].values()) and all(torch.count_nonzero(op.up[k].weight)>0 for k in ['O','F'])
for name,_ in op.named_buffers():assert torch.equal(cp0['cmsa_state'][name],cp['cmsa_state'][name])
lines=(D/'training.jsonl').read_text().splitlines();trace=[json.loads(x) for x in lines];assert len(trace)==147 and [x['step'] for x in trace]==list(range(1,148))
assert trace[0]['lr_before']==0 and c['first_effective_update']==2 and c['inner_nonzero_checked_before_update']==3
assert all(math.isfinite(v) for row in trace for v in row['losses'].values()) and all(row['original_gradients_none'] for row in trace)
assert all(row['group_gradient_norms']['down']>0 and row['group_gradient_norms']['core']>0 for row in trace[2:])
expected=read(H/'input_manifest.json');assert all(c['inputs'][n]==v for n,v in expected.items())
ref=arr(R/'cmsa_frozen_ei_equivalence_20261105/server24498_payload/reference_live_outputs.npz');a=arr(D/'validation_step0000.npz');b=arr(D/'validation_step0147.npz')
assert np.array_equal(a['ids'],ref['ids']) and np.array_equal(b['ids'],ref['ids']) and np.array_equal(a['labels'],ref['labels']) and np.array_equal(b['labels'],ref['labels'])
assert np.array_equal(a['logits'],ref['median']) and np.array_equal(a['counts'],ref['counts']) and np.array_equal(b['counts'],ref['counts'])
spec=importlib.util.spec_from_file_location('audited_single_metrics',R/'demo_metric_audit_20261022/single_label_metrics.py');mm=importlib.util.module_from_spec(spec);spec.loader.exec_module(mm)
scores={'EI_MSRA_SINGLE':ref['single'],'EI_MSRA_MEAN':ref['mean'],'EI_MSRA_CENTERED_MEDIAN':ref['median'],'PLUS_CMSA_STEP147':b['logits']};metrics={};classes=p['class_order'];y=ref['labels'];n=len(y)
for name,z in scores.items():
 v=mm.evaluate(z,y)['metrics']['softmax'];pr=prob(z);pred=pr.argmax(1);cm=confusion_matrix(y,pred,labels=range(4));rec=np.diag(cm)/cm.sum(1);tn=n-cm.sum(0)-cm.sum(1)+np.diag(cm);sp=tn/(n-cm.sum(1));s2=2*rec*sp/(rec+sp)
 pp,rr,ff,_=precision_recall_fscore_support(y,pred,labels=range(4),average=None,zero_division=0)
 independent=dict(mAP=np.mean([average_precision_score(y==k,pr[:,k]) for k in range(4)]),mAUC=np.mean([roc_auc_score(y==k,pr[:,k]) for k in range(4)]),Precision=pp.mean(),Recall=rr.mean(),F1=ff.mean(),accuracy=(pred==y).mean(),mS2=s2.mean())
 assert all(abs(v[k]-float(x))<1e-12 for k,x in independent.items()) and cm.tolist()==v['confusion_matrix'];metrics[name]=v
for step,name in [(0,'EI_MSRA_CENTERED_MEDIAN'),(147,'PLUS_CMSA_STEP147')]:
 stored=read(D/f'validation_step{step:04d}.json')['metrics'];assert all(abs(stored[k]-metrics[name][k])<1e-12 for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'])
summary=[];pc=[]
for name,v in metrics.items():
 z=scores[name];summary.append(dict(model=name,**{k:100*v[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},correct=int((z.argmax(1)==y).sum()),N=n))
 for k,label in enumerate(classes):pc.append(dict(model=name,**{'class':label},support=v['class_support'][k],AP=100*v['class_AP'][k],AUC=100*v['class_AUC'][k],Precision=100*v['class_precision'][k],Recall=100*v['recall'][k],F1=100*v['class_F1'][k]))
write('完整指标对比.csv',summary);write('逐类指标.csv',pc)
base=ref['median'].argmax(1);final=b['logits'].argmax(1);ps={k:prob(v) for k,v in scores.items()};details=[]
for i,rid in enumerate(ref['ids']):
 row=dict(record_id=str(rid),true_class=classes[int(y[i])],OCT_count=int(ref['counts'][i]),single_prediction=classes[int(ref['single'][i].argmax())],mean_prediction=classes[int(ref['mean'][i].argmax())],baseline_median_prediction=classes[int(base[i])],CMSA_prediction=classes[int(final[i])],corrected_vs_current=bool(base[i]!=y[i] and final[i]==y[i]),new_error_vs_current=bool(base[i]==y[i] and final[i]!=y[i]),changed_class=bool(base[i]!=final[i]))
 for name in ['EI_MSRA_CENTERED_MEDIAN','PLUS_CMSA_STEP147']:
  for k,label in enumerate(classes):row[name+'_'+label+'_prob']=float(ps[name][i,k])
 details.append(row)
write('逐样本预测变化.csv',details)
write('训练损失与梯度.csv',[dict(step=row['step'],lr_before=row['lr_before'],lr_after=row['lr_after'],**row['losses'],**{k+'_grad_norm':v for k,v in row['group_gradient_norms'].items()}) for row in trace])
save('混淆矩阵.json',{name:v['confusion_matrix'] for name,v in metrics.items()})
corrections=[x for x in details if x['corrected_vs_current']];harms=[x for x in details if x['new_error_vs_current']]
rules=dict(correct_ge71=int((final==y).sum())>=71,mAP_gt_current_baseline=metrics['PLUS_CMSA_STEP147']['mAP']>metrics['EI_MSRA_CENTERED_MEDIAN']['mAP'],mS2_ge_baseline=metrics['PLUS_CMSA_STEP147']['mS2']>=metrics['EI_MSRA_CENTERED_MEDIAN']['mS2'],MacroF1_ge_baseline=metrics['PLUS_CMSA_STEP147']['F1']>=metrics['EI_MSRA_CENTERED_MEDIAN']['F1'],all_class_recalls_ge_baseline=all(v>=w for v,w in zip(metrics['PLUS_CMSA_STEP147']['recall'],metrics['EI_MSRA_CENTERED_MEDIAN']['recall'])))
assert rules==c['rules'] and all(rules.values())==c['accepted']
save('独立复核与三级自审.json',dict(status='VERIFIED_COMPLETED',checkpoint_SHA=True,checkpoint_shapes_finite=True,original_frozen_state=True,new_BN_statistics_unchanged=True,all147_training_rows_checked=True,inner_gradients_nonzero_from3=True,all79_predictions_recomputed=True,metrics_max_tolerance=1e-12,source_SHA=True,accepted=c['accepted'],rules=rules,corrected=len(corrections),new_errors=len(harms),reviews=[dict(stage='信源',result='PASS',evidence='Protected sources, exact initialization, CPU checkpoint, source and deliverySHA, actual training and raw predictions'),dict(stage='逻辑',result='PASS',evidence='Endpoint147 only, same79 samples, independent softmax metric and confusion matrix calculations, complete errors and harms'),dict(stage='未证实信息',result='PASS_WITH_LIMITS',evidence='One fixed seed/operator initialization, repeated developer79, patient independence unknown, no significance or clinical/generalization/novelty claim')],next='STOP_NO_NEW_EXPERIMENT'))
labels={'EI_MSRA_SINGLE':'EI＋MSRA单图','EI_MSRA_MEAN':'＋多OCT均值','EI_MSRA_CENTERED_MEDIAN':'＋中心化中位数（当前基线）','PLUS_CMSA_STEP147':'＋CMSA，第147步'}
table=['| 条件 | mAP | mAUC | mS2 | Precision | Recall | F1 | Accuracy | 正确数 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for row in summary:table.append('| '+labels[row['model']]+' | '+' | '.join(f'{row[k]:.4f}' for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'])+f" | {row['correct']}/79 |")
ma=metrics['EI_MSRA_CENTERED_MEDIAN'];mb=metrics['PLUS_CMSA_STEP147'];dt={k:100*(mb[k]-ma[k]) for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']}
changes='\n'.join('- '+x['record_id']+'：'+x['true_class']+'；'+x['baseline_median_prediction']+' → '+x['CMSA_prediction'] for x in details if x['changed_class']) or '无最终预测类别变化。'
report=f'''# CMSA单组147步短程训练审计报告

## Material Passport
状态：训练完成且独立复核通过；开发候选筛选{'通过' if c['accepted'] else '未通过'}。完成时间：{m['completed_time']}。当前主智能体串行执行，无子智能体。

## 结果

仅运行一个固定配置、147次更新，只在0和147步正式评价，选定终点147，没有按验证集挑中间最高点。下表全部为同一79条开发验证记录，单位为百分数；mAP、mAUC使用Softmax概率，Precision、Recall、F1为Macro。

'''+ '\n'.join(table)+f'''

相对当前中位数基线，百分点差：{json.dumps(dt,ensure_ascii=False)}。

相对当前基线纠正{len(corrections)}例、新增错误{len(harms)}例，净变化{len(corrections)-len(harms):+d}例。最终类别变化如下，全部保留在逐样本CSV，不只报告有利案例：

{changes}

当前基线四类召回（no_amd、dry、PCV、wet）：{[100*x for x in ma['recall']]}；CMSA终点：{[100*x for x in mb['recall']]}。逐类AP、AUC、Precision、Recall、F1及全部混淆矩阵已保存。

## 固定配置与实际训练

仅训练新增236097个CMSA瓶颈参数，原EI、INT、MSRA、分类头和路由参数全部冻结。CMSA位于MSRA之后、原最后Transformer block之前；保留前缀及INT，原生下游路径重放，第一阶段锚点不变，固定CFP只保留第0候选输出，全部OCT均值及中位数读出保留。

正式训练复用1168条平衡采样行（各类292行），610条唯一训练记录，batch8，seed0打乱；平衡重复不是新病例。使用确定性原评估预处理，不使用随机训练增强，以与前向及梯度预检保持一致。每批重新计算冻结前缀，因为CLS缓存不能替代CMSA所需patch特征。

沿用SGD：lr0.001、momentum0.95、weight_decay0.0001，原CosineWithWarmup总7350步、预热147步，不按短程预算压缩学习率计划。第1次更新学习率为0，首次有效升维更新为第{c['first_effective_update']}步；第{c['inner_nonzero_checked_before_update']}步更新前确认down与core梯度有限非零，之后各步均通过检查。只计147次优化器调用，没有额外预检更新。

整体随机种子为0；新增模块初始化仍沿用此前独立接口测试固定的20261105种子，未更换初始化或增加种子。CMSA全程eval，但新增参数仍有梯度并更新：BN运行统计固定、仿射参数可训练，MHA Dropout关闭。这是本次适配的明确设置，不是作者完整FGDL训练协议。

损失保持原配置及detach。最终融合CE和路由监督不能直接更新CMSA；实际梯度来自两路第二阶段辅助CE，没有删除detach、添加对比损失或额外模块。中位数修正仍为最终读出，OCT辅助监督仍用原生均值分类分数。

## 核验

第0步79例最终logits与权威中位数基线逐值一致，均值分数亦一致。原模型全部参数和缓冲区前后状态哈希为{f['before']}；所有原梯度为None，未进入优化器。新增模块参数确实改变，BN缓冲区前后逐项相等。全部训练损失和梯度有限；未访问Test。

终点检查点为cmsa_step0147.pt，仅包含新增模块和优化器状态，不下载或复制原大型模型。SHA256：{c['checkpoint_sha256']}。本地CPU严格读取检查点，确认键、形状、有限性、两路升维权重非零以及所有BN缓冲区与初始检查点相等。

实际训练Python PID {m['actual_python_pid']}已退出，pipeline exit=0，无failed.json。核心流程耗时{c['elapsed_seconds']:.2f}秒，峰值reserved显存{c['peak_reserved_bytes']/2**30:.3f}GiB。该时间包含初始化及两次79例评价，不是纯部署FPS。

## 固定筛选与解释边界

规则在启动前固定：至少71/79正确，mAP严格高于当前基线，mS2与Macro-F1不下降，四类召回分别不低于当前基线。实际规则：{json.dumps(rules,ensure_ascii=False)}。结论：{'通过本轮开发候选筛选' if c['accepted'] else '未通过本轮开发候选筛选'}。

这是单组短程开发筛查，不能据此判断所有CMSA训练配置的效果。若只改变概率或排序而未增加净正确分类，应明确为排序变化；任何下降也不能在没有受控诊断时归因为语义错位或某个病灶机制。被冻结原路由仍会因输入特征改变而输出不同权重，参数冻结不等于输出固定。

79例已多轮用于开发，患者级独立性尚未核实；无多种子、统计显著性、独立泛化、临床有效或独立创新结论。{'可保留为后续独立评价的开发候选，但不得直接认定为最终方法。' if c['accepted'] else '保留结果并停止，不追加训练、换参、挑点或启动其他方案。'}服务器保持开启。

## 三级串行自审

信源：源码、配置、完整基线权重引用、检查点CPU读取、训练日志、原始预测和下载SHA均已核验。

逻辑：严格区分训练完成、开发筛选与独立泛化；复核全部指标、类别召回、纠错与新增错误，不以辅助指标替代固定接受规则。

未证实信息：不声称改善根因、显著性或新颖性；失败规则如实保留，不追加预算。本轮结束。
'''
with (H/'CMSA单组短程训练审计报告.md').open('x',encoding='utf-8') as x:x.write(report)
save('execution_log.json',dict(status='completed_and_verified',completed=m['completed_time'],actual_pid=m['actual_python_pid'],exit_code=0,training_updates=147,selected_step=147,validation_steps=[0,147],source_inputs=c['inputs'],real_training_runs=1,independent_CPU_checkpoint_read=True,independent_all79_metric_check=True,no_Test=True,no_search=True,no_extension=True,next='STOP_WAIT_USER'))
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as x:
 for file in sorted(H.rglob('*')):
  if file.is_file() and '__pycache__' not in file.parts and file.name!='SHA256SUMS.txt':x.write(sha(file)+'  '+file.relative_to(H).as_posix()+'\n')
print(json.dumps(dict(status='completed_verified',accepted=c['accepted'],metrics=summary,delta_current_pp=dt,corrected=len(corrections),new_errors=len(harms),completed=m['completed_time']),ensure_ascii=False))
