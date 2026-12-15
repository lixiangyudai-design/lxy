"""Independent saved-output and small-checkpoint audit. No model forward or Test."""
from pathlib import Path
import csv,hashlib,importlib.util,json,math,sys
import numpy as np
import torch
from sklearn.metrics import confusion_matrix,average_precision_score,roc_auc_score,precision_recall_fscore_support
H=Path(__file__).resolve().parent;D=H/'verified_download';P=H.parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def arr(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def write(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def probability(z):
 z=z.astype(np.float64);v=np.exp(z-z.max(1,keepdims=True));return v/v.sum(1,keepdims=True)
manifest=read(D/'delivery_manifest.json');c=read(D/'completed.json');f=read(D/'frozen_state_check.json');config=read(H/'run_config.json');pre=read(D/'preflight_passed.json')
assert all(sha(D/n)==v['sha256'] and (D/n).stat().st_size==v['bytes'] for n,v in manifest['files'].items())
assert c['state']=='completed' and c['updates']=={'A_FINAL_CE':147,'B_CE_KL':147} and c['selected_step']==147 and read(D/'pipeline_exit.json')['exit_code']==0 and not manifest['actual_python_alive']
assert f['original_before']==f['original_after']==config['original_model_state'] and f['all_original_parameters_buffers_equal'] and f['all_original_gradients_none']
assert all(v==f['initial_new_buffers'] for v in f['final_new_buffers'].values())
assert all(c['inputs'][n]==v for n,v in read(H/'input_manifest.json').items())
sys.path.insert(0,str(H));from adapter_runtime import IsolatedBottleneckCMSA
states={}
for arm,result in c['results'].items():
 assert sha(D/f'{arm}_step0147.pt')==result['checkpoint_sha256']
 cp=torch.load(D/f'{arm}_step0147.pt',map_location='cpu',weights_only=True);zero=torch.load(D/f'{arm}_step0000.pt',map_location='cpu',weights_only=True)
 op=IsolatedBottleneckCMSA();op.load_state_dict(cp['cmsa_state'],strict=True)
 assert sum(v.numel() for v in op.parameters())==236097 and cp['step']==147 and cp['config_sha256']==sha(H/'run_config.json') and cp['original_model_state']==config['original_model_state']
 assert all(torch.isfinite(v).all() for v in cp['cmsa_state'].values()) and all(torch.count_nonzero(op.up[k].weight)>0 for k in ['F','O'])
 assert all(torch.equal(cp['cmsa_state'][n],zero['cmsa_state'][n]) for n,_ in op.named_buffers());states[arm]=zero['cmsa_state']
assert all(torch.equal(v,states['B_CE_KL'][n]) for n,v in states['A_FINAL_CE'].items())
trace=[json.loads(x) for x in (D/'training.jsonl').read_text().splitlines()];assert len(trace)==147 and [x['step'] for x in trace]==list(range(1,148))
old_trace=[json.loads(x) for x in (P/'cmsa_single_screen_20261105/verified_download/training.jsonl').read_text().splitlines()]
assert len(old_trace)==147
for row,old in zip(trace,old_trace):
 assert row['ids']==old['record_ids'] and row['labels']==old['labels'] and row['counts']==old['candidate_counts']
 for arm,v in row['arms'].items():
  assert v['original_gradients_none'] and math.isfinite(v['CE']) and math.isfinite(v['KL']) and math.isfinite(v['loss']) and v['lr_before']==old['lr_before']
  assert all(g is not None and math.isfinite(g) for g in v['gradients'].values())
  if row['step']>=3:assert v['group_gradients']['core']>0 and v['group_gradients']['down']>0
ann=P.parent/'datasplit/mmc-amd_train_balance/anno.txt';tids={s.split('\t')[0] for s in ann.read_text().splitlines()};vids={s.split('\t')[0] for s in (P.parent/'datasplit/mmc-amd_val/anno.txt').read_text().splitlines()}
assert len(tids)==610 and not tids&vids and all(set(row['ids'])<=tids and not set(row['ids'])&vids for row in trace)
for arm,v in pre['checks'].items():assert v['logits_exact'] and v['KL']==0 and v['CE_gradient']['norm']>0 and v['parameter_updates']==0
ref=arr(P/'cmsa_frozen_ei_equivalence_20261105/server24498_payload/reference_live_outputs.npz');old=arr(P/'cmsa_single_screen_20261105/verified_download/validation_step0147.npz');outputs={}
for arm in c['results']:
 z=arr(D/f'{arm}_validation_step0147.npz');zero=arr(D/f'{arm}_validation_step0000.npz');outputs[arm]=z
 assert all(np.array_equal(z[k],ref[k]) and np.array_equal(zero[k],ref[k]) for k in ['ids','labels','counts']) and np.array_equal(zero['logits'],ref['median'])
scores={'EI_MSRA_SINGLE':ref['single'],'EI_MSRA_MEAN':ref['mean'],'CURRENT_MEDIAN':ref['median'],'PREVIOUS_CMSA_AUX':old['logits'],**{a:z['logits'] for a,z in outputs.items()}}
spec=importlib.util.spec_from_file_location('audited_metrics',P/'demo_metric_audit_20261022/single_label_metrics.py');mm=importlib.util.module_from_spec(spec);spec.loader.exec_module(mm)
y=ref['labels'];n=len(y);classes=config['class_order'];metrics={};overall=[];perclass=[];casebook=[];comparisons={};basepred=ref['median'].argmax(1);baseprob=probability(ref['median'])
for name,z in scores.items():
 m=mm.evaluate(z,y)['metrics']['softmax'];pr=probability(z);pred=pr.argmax(1);cm=confusion_matrix(y,pred,labels=range(4));tp=np.diag(cm);rec=tp/cm.sum(1);tn=n-cm.sum(0)-cm.sum(1)+tp;sp=tn/(n-cm.sum(1));p,r,ff,_=precision_recall_fscore_support(y,pred,labels=range(4),zero_division=0)
 independent=dict(mAP=np.mean([average_precision_score(y==k,pr[:,k]) for k in range(4)]),mAUC=np.mean([roc_auc_score(y==k,pr[:,k]) for k in range(4)]),mS2=np.mean(2*rec*sp/(rec+sp)),Precision=p.mean(),Recall=r.mean(),F1=ff.mean(),accuracy=(pred==y).mean())
 assert all(abs(m[k]-float(v))<1e-12 for k,v in independent.items()) and cm.tolist()==m['confusion_matrix'];metrics[name]=m
 correct=int((pred==y).sum());fixed=int(((basepred!=y)&(pred==y)).sum());harms=int(((basepred==y)&(pred!=y)).sum());KL=float(np.mean(np.sum(baseprob*(np.log(baseprob)-np.log(pr)),1)))
 overall.append(dict(model=name,**{k:100*m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},correct=correct,N=79,corrected_vs_baseline=fixed,new_errors_vs_baseline=harms,mean_KL_baseline_to_model=KL));comparisons[name]=dict(correct=correct,corrected=fixed,new_errors=harms,KL_to_baseline=KL)
 for k,label in enumerate(classes):perclass.append(dict(model=name,**{'class':label},support=m['class_support'][k],AP=100*m['class_AP'][k],AUC=100*m['class_AUC'][k],Precision=100*m['class_precision'][k],Recall=100*m['recall'][k],F1=100*m['class_F1'][k]))
 if name in outputs:
  for i,rid in enumerate(ref['ids']):
   row=dict(arm=name,id=str(rid),true_class=classes[int(y[i])],OCT_count=int(ref['counts'][i]),baseline_prediction=classes[int(basepred[i])],new_prediction=classes[int(pred[i])],corrected=bool(basepred[i]!=y[i] and pred[i]==y[i]),new_error=bool(basepred[i]==y[i] and pred[i]!=y[i]),changed=bool(basepred[i]!=pred[i]))
   for k,label in enumerate(classes):row['baseline_'+label]=float(baseprob[i,k]);row['new_'+label]=float(pr[i,k])
   casebook.append(row)
for arm,result in c['results'].items():
 for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:assert abs(result['metrics'][k]-metrics[arm][k])<1e-12
 m=metrics[arm];b=metrics['CURRENT_MEDIAN'];rules=dict(correct_ge71=comparisons[arm]['correct']>=71,mAP_gt_baseline=m['mAP']>b['mAP'],mS2_ge_baseline=m['mS2']>=b['mS2'],MacroF1_ge_baseline=m['F1']>=b['F1'],all_class_recalls_ge_baseline=all(x>=w for x,w in zip(m['recall'],b['recall'])))
 assert rules==result['rules'] and all(rules.values())==result['accepted']
write('完整指标对比.csv',overall);write('逐类指标.csv',perclass);write('逐样本纠错与新增错误.csv',casebook);save('混淆矩阵.json',{a:m['confusion_matrix'] for a,m in metrics.items()})
probes=read(D/'gradient_probes.json');probe_summary=[dict(arm=x['arm'],step=x['step'],CE_grad=x['CE_gradient']['norm'],KL_grad=x['KL_gradient']['norm'],KL_CE_ratio=x['KL_CE_norm_ratio'],cosine=x['cosine'],initial_roundoff_only=x['initial_roundoff_only']) for x in probes];write('CE与KL梯度对照.csv',probe_summary)
loss_rows=[]
for row in trace:
 for arm,v in row['arms'].items():loss_rows.append(dict(arm=arm,step=row['step'],CE=v['CE'],KL=v['KL'],total=v['loss'],lr_before=v['lr_before'],lr_after=v['lr_after'],**{k+'_gradient':g for k,g in v['group_gradients'].items()}))
write('训练损失与梯度.csv',loss_rows)
save('独立复核与三级自审.json',dict(status='VERIFIED',file_SHA_pass=True,CPU_checkpoint_shapes_finite=True,identical_initial_states=True,all147_pairs_verified=True,shared_frozen_input_capture=True,ids_labels_counts_lr_match_previous147=True,previous_pixel_SHA_comparison='NOT_AVAILABLE; prior deterministic run did not store full input SHA',train_val_ids_disjoint=True,all79_softmax_metrics_independently_recomputed=True,original_model_frozen=True,new_BN_buffers_frozen=True,results=comparisons,acceptance={a:r['accepted'] for a,r in c['results'].items()},reviews=[dict(stage='信源',status='PASS',evidence='Source/input/deliverySHA, CPU checkpoints, actual training logs and rawNPZ'),dict(stage='逻辑',status='PASS',evidence='A/B differ only KLweight0/1; matched minibatches; identical teacher; forward unchanged; CEgradient connected; initialKLzero expected; endpoint only'),dict(stage='未证实信息',status='PASS_WITH_LIMITS',evidence='No lambda tuning; one short paired trial on reused79; no generalization/significance/root-cause/novelty claim')],next='STOP_NO_ADDITIONAL_TRAINING'))
names={'EI_MSRA_SINGLE':'EI＋MSRA单图','EI_MSRA_MEAN':'＋均值池化','CURRENT_MEDIAN':'＋中位数修正（基线）','PREVIOUS_CMSA_AUX':'上一轮CMSA辅助CE','A_FINAL_CE':'A：最终融合CE','B_CE_KL':'B：最终融合CE＋KL'}
table=['| 条件 | mAP | mAUC | mS2 | Precision | Recall | F1 | Accuracy | 正确数 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for row in overall:table.append('| '+names[row['model']]+' | '+' | '.join(f'{row[k]:.4f}' for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'])+f" | {row['correct']}/79 |")
facts=[]
for arm in outputs:
 changes=[x for x in casebook if x['arm']==arm and x['changed']];change_text='；'.join(x['id']+'（'+x['true_class']+'）：'+x['baseline_prediction']+'→'+x['new_prediction'] for x in changes) or '无类别变化'
 facts.append(f"- {arm}：纠正{comparisons[arm]['corrected']}例、新增{comparisons[arm]['new_errors']}例；四类召回{[100*x for x in metrics[arm]['recall']]}；筛选{'通过' if c['results'][arm]['accepted'] else '未通过'}。变化：{change_text}。")
ratio=[x for x in probe_summary if x['arm']=='B_CE_KL' and x['step']!=1]
text=f'''# CMSA最终融合监督与基线保持约束：受控验证报告

## Material Passport
状态：训练完成，独立核验通过。完成时间：{manifest['completed_time']}。主智能体独立串行，无子智能体。开发筛选与独立泛化结论分开。

## 固定实验

两组各147次优化器更新，共294次；只在0和147步验证，选终点147，没有中途选点。两组从同一零升维CMSA初始化重新开始，未从上一轮失败终点续训。

A只用最终融合交叉熵；B用相同CE加KL(原冻结基线预测||新模型预测)，lambda=1、T=1、batchmean，KL采用FP64计算。lambda是启动前固定的工程设置，未用79例拟合，也未证明最优。两组均不优化原辅助CE，因此A/B唯一差异为KL项；与历史辅助CE实验属于训练目标不同的背景对照。

原EI、INT、MSRA、分类头、路由参数及全部缓冲区冻结，原源码未修改。独立实验脚本只绕过融合分数到CMSA的梯度截断，前向数值不变；路由输入detach及路由权重停止梯度保持。路由参数冻结不保证输入改变后的路由数值不变。本轮没有将路由固定为原预测权重。

教师为当前EI＋MSRA＋全部OCT均值＋中心化中位数基线，使用同一训练输入的原始冻结输出，完全停止梯度；不是额外数据、额外训练教师或验证标签指导。没有按教师正确与否筛选记录。教师在训练集上的输出属于训练内预测，这里用于训练正则，不是训练外评价证据。

两组只训练236097个新增参数，全程eval保持BN运行统计固定、MHA Dropout关闭，BN仿射参数可训练。1168行原平衡训练记录、610唯一记录，每类292行，batch8、整体seed0打乱，沿用原确定性预处理。模块初始化仍为此前固定的20261105种子，未换初始化。SGD lr0.001、momentum0.95、wd0.0001，原147步warmup、7350总步数计划。第一步lr0，首次有效更新2，内层非零梯度检查3。没有额外预检更新、搜索或追加预算。

## 核验与真实执行

训练前使用每类2条唯一训练记录做零更新梯度检查，CE梯度有限非零、初始内层零梯度符合零升维设计；KL损失为0，仅有FP64舍入量级梯度残差。两组各自79例第0步logits与权威中位数基线逐值一致。实际每步共用一次冻结前缀和教师计算，输入与教师SHA记录在日志，原始像素、标签和顺序不存在组间差异。

两组147步的ID、标签、候选数量和学习率还与上一轮辅助CE日志逐项一致；上一轮没有完整像素SHA，不能声称已逐字节比较旧实验全部输入。所有训练记录ID与验证记录ID不重叠；患者级独立性依然未知。

完整原模型状态前后为{f['original_before']}，无原参数梯度。两组新增参数均改变，BN缓冲区与初始逐项相等。小型检查点已本地CPU读取并核验SHA、键、形状、有限性、两路升维非零。实际Python PID {manifest['actual_python_pid']}已退出，exit=0，无failed.json。

流程耗时{c['elapsed_seconds']:.2f}秒，峰值reserved显存{c['peak_reserved_bytes']/2**30:.3f}GiB；包含预检、两组训练和四次79例评价，不是纯训练或部署FPS。

## 同一79例开发验证结果

全部为百分数，mAP与mAUC使用Softmax概率，Precision、Recall、F1为Macro。原始NPZ和全部逐样本变化可独立复算。

'''+ '\n'.join(table)+'\n\n'+ '\n'.join(facts)+f'''

完整逐类AP、AUC、Precision、Recall、F1、混淆矩阵和158条组别逐样本记录均已保存。保护规则固定为至少71/79正确，mAP严格优于基线，mS2、Macro-F1与每类召回不低于基线；实际规则见completed.json，不事后更改。

## KL是否真正作用

B组第3、49、98、147步的CE/KL梯度诊断为：{json.dumps(ratio,ensure_ascii=False)}。

初始KL为0是教师与学生相同的预期，不是未接通。更新后KL及梯度是否足够大，要依据这些实测值判断；负余弦表示该训练批次的保持目标与标签目标方向相抵，不自动证明设计错误。不能将单批梯度方向推广为整个训练过程的因果结论。

验证预测相对基线的平均KL：A={comparisons['A_FINAL_CE']['KL_to_baseline']:.9g}，B={comparisons['B_CE_KL']['KL_to_baseline']:.9g}。距离更小只表示预测更接近基线，不等于纠错更多；保护约束也可能保留基线错误。A/B差异须结合总体、逐类和逐样本结果，不能只凭某项指标上涨认定有效。

## 结论与停止

两组开发筛选：{json.dumps({a:r['accepted'] for a,r in c['results'].items()},ensure_ascii=False)}。结果不支持自动追加训练、调lambda、放宽保护条件或针对两例验证错误设计规则。若B未通过，本次固定lambda1和短预算补救没有得到合格候选；不能外推所有正则化方案无效。若通过，也只允许保留开发候选，不能认定独立泛化或创新成立。

79例已反复开发，患者身份映射未核实，本轮无Test访问、统计显著性、多种子或临床有效性结论。所有历史文件保持，服务器保持开启。本轮结束，等待用户审阅，不自动运行下一项实验。

## 三级串行自审

信源：实际源码、输入SHA、原始训练日志、NPZ、CPU检查点与下载清单均已核验。逻辑：两组唯一差异KL权重、同输入同预算、初始化等价、分类梯度与保持梯度分开检查，明确完整错误取舍。未证实信息：不将相关性写为唯一根因、不将开发筛选写成独立泛化、不预设保持约束一定成功。
'''
with (H/'CMSA融合监督与基线保持受控验证报告.md').open('x',encoding='utf-8') as x:x.write(text)
save('execution_log.json',dict(state='completed_verified',completed=manifest['completed_time'],actual_python_pid=manifest['actual_python_pid'],exit_code=0,updates=c['updates'],selected_step=147,validation_steps=[0,147],inputs=c['inputs'],all_original_files_unchanged=True,no_Test=True,no_search=True,no_extension=True,next='STOP_WAIT_USER'))
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as x:
 for file in sorted(H.rglob('*')):
  if file.is_file() and '__pycache__' not in file.parts and file.name!='SHA256SUMS.txt':x.write(sha(file)+'  '+file.relative_to(H).as_posix()+'\n')
print(json.dumps(dict(status='completed_verified',completed=manifest['completed_time'],summary=overall,accepted={a:r['accepted'] for a,r in c['results'].items()},KL_probes_B=ratio),ensure_ascii=False))
