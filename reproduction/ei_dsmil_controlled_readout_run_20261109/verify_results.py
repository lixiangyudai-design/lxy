"""CPU artifact/metric recomputation only; no new model forward or training."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,csv,hashlib,importlib.util
import numpy as np
import torch
H=Path(__file__).resolve().parent;V=H/'verified_download'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvout(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def stat(sd):
 h=hashlib.sha256()
 for n,v in sorted(sd.items()):h.update(n.encode());h.update(v.cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
spec=importlib.util.spec_from_file_location('metric',H/'single_label_metrics.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
c=read(V/'completed.json');assert c['state']=='completed' and read(V/'pipeline_exit.json')['exit_code']==0
assert c['updates_per_arm']=={'CLS':200,'MEAN_QUERY':200,'FULL':200}
split=read(H/'split_locked.json');hold=np.array(split['holdout_indices'])
ref=H.parent/'ei_dsmil_patch_interface_20261108/verified_download/train_metadata.npz'
with np.load(ref,allow_pickle=False) as z:ids=z['ids'][hold];y=z['labels'][hold];basez=z['baseline_logits'][hold]
values={'BASE':mod.evaluate(basez,y)['metrics']['softmax']};zs={'BASE':basez};states={};corrections={};checkpoints={}
basepred=basez.argmax(1)
for mode in ['CLS','MEAN_QUERY','FULL']:
 for step in ['0000','0200']:
  with np.load(V/f'{mode}_step{step}.npz',allow_pickle=False) as z:
   assert np.array_equal(ids,z['ids']) and np.array_equal(y,z['labels']);logits=z['logits'].copy()
  if step=='0000':assert np.array_equal(logits,basez)
  recalc=mod.evaluate(logits,y)['metrics']['softmax'];reported=read(V/f'{mode}_step{step}.json')
  for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy','recall','class_AP','class_AUC','class_precision','class_F1']:
   assert np.allclose(recalc[k],reported[k],rtol=0,atol=1e-12),(mode,step,k)
  assert recalc['confusion_matrix']==reported['confusion_matrix']
  if step=='0200':values[mode]=recalc;zs[mode]=logits
 receipt=read(V/f'{mode}_completed.json');file=V/f'{mode}_checkpoint0200.pt';assert sha(file)==receipt['sha256']
 bundle=torch.load(file,map_location='cpu',weights_only=True);sd=bundle['state_dict'];states[mode]=sd
 assert sum(t.numel() for t in sd.values())==read(H/'fixed_protocol.json')['parameters'][mode]
 assert all(torch.isfinite(t).all() for t in sd.values())
 assert stat(sd)==bundle['final_sha256'] and bundle['final_sha256']!=bundle['initial_sha256']
 checkpoints[mode]=dict(sha256=sha(file),state_final=stat(sd),changed=True)
 pred=logits.argmax(1);pred=zs[mode].argmax(1)
 corrections[mode]=dict(correct=int((pred==y).sum()),fixed=int(((basepred!=y)&(pred==y)).sum()),new_errors=int(((basepred==y)&(pred!=y)).sum()),changed=int((pred!=basepred).sum()))
with (V/'training_loss.csv').open() as f:lossrows=list(csv.DictReader(f))
assert len(lossrows)==600
for arm in ['CLS','MEAN_QUERY','FULL']:assert [int(r['step']) for r in lossrows if r['arm']==arm]==list(range(1,201))
with (V/'initial_two_step_gradients.csv').open(encoding='utf-8-sig') as f:grads=list(csv.DictReader(f))
for arm in ['MEAN_QUERY','FULL']:
 for branch in ['0','1']:
  q=[float(r['norm']) for r in grads if r['arm']==arm and r['step']=='2' and r['parameter'].startswith('branches.'+branch+'.bag.q.')]
  assert len(q)==4 and sum(q)>0
aux_same=all(torch.equal(t,states['MEAN_QUERY'][n]) for n,t in states['FULL'].items() if '.instance.' in n)
assert aux_same
rows=[];classes=[]
for name,m in values.items():
 pred=zs[name].argmax(1);rows.append(dict(model=name,correct=int((pred==y).sum()),N=122,**{k:100*m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},fixed_vs_base=0 if name=='BASE' else corrections[name]['fixed'],new_errors_vs_base=0 if name=='BASE' else corrections[name]['new_errors']))
 for i,cl in enumerate(mod.CLASS_NAMES):classes.append(dict(model=name,Class=cl,support=m['class_support'][i],recall=100*m['recall'][i],precision=100*m['class_precision'][i],F1=100*m['class_F1'][i],AP=100*m['class_AP'][i],AUC=100*m['class_AUC'][i],confusion_row=json.dumps(m['confusion_matrix'][i])))
csvout('comparison_metrics.csv',rows);csvout('per_class_metrics.csv',classes)
changes=[]
for i,rid in enumerate(ids):
 d=dict(record_id=str(rid),label=int(y[i]))
 for name,z in zs.items():
  pred=int(z[i].argmax());d[name+'_prediction']=pred;d[name+'_logits']=json.dumps(z[i].tolist())
  if name!='BASE':d[name+'_fix']=bool(basepred[i]!=y[i] and pred==y[i]);d[name+'_new_error']=bool(basepred[i]==y[i] and pred!=y[i])
 changes.append(d)
csvout('per_sample_changes.csv',changes)
full=values['FULL'];base=values['BASE'];others=list(values.values())[:3]
gate=dict(correct_above_all=all(corrections['FULL']['correct']>int((zs[k].argmax(1)==y).sum()) for k in ['BASE','CLS','MEAN_QUERY']),F1_above_all=all(full['F1']>values[k]['F1'] for k in ['BASE','CLS','MEAN_QUERY']),mAP_protected=full['mAP']>=base['mAP'],mS2_protected=full['mS2']>=base['mS2'],all_recalls_protected=all(a>=b for a,b in zip(full['recall'],base['recall'])))
assert gate==c['internal_gate'] and not all(gate.values())
assert (V/'val79_NOT_RUN.json').exists()
nc=zs['MEAN_QUERY'].argmax(1);fp=zs['FULL'].argmax(1)
save('independent_verification.json',dict(metric_recalculation=True,all_six_prediction_ID_label_alignment=True,initial_logits_exact=True,three200_update_sequences_verified=True,checkpoints=checkpoints,query_after_first_update_nonzero_both_modalities=True,FULL_MEANQUERY_instance_parameters_exact=True,FULL_vs_MEANQUERY=dict(changed=int((fp!=nc).sum()),fixed=int(((nc!=y)&(fp==y)).sum()),new_errors=int(((nc==y)&(fp!=y)).sum())),gate=gate,val79_trained_evaluation='NOT_RUN',corrections=corrections,original_EI_loaded=False,verification_forward_calls=0))
done=datetime.fromtimestamp(c['completed_unix'],timezone(timedelta(hours=8))).isoformat()
table='\n'.join('|'+str(r['model'])+'|'+str(r['correct'])+'/122|'+ '|'.join(f"{r[k]:.4f}" for k in ['mAP','mAUC','mS2','F1','accuracy'])+'|' for r in rows)
report=f'''# DSMIL三组固定预算读出筛选结果

完成时间：{done}。三组各200次更新、相同批次顺序与固定配置均完成，流水线exit=0。**训练执行成功，候选筛选未通过；停止，不续训、不调参、不评价训练后79例。**

## 本轮结果：仅122例内部开发集

| 条件 | 正确数 | mAP% | mAUC% | mS2% | Macro-F1% | Accuracy% |
|---|---:|---:|---:|---:|---:|---:|
{table}

这里不是此前79例的结果，不能把113/122与原70/79直接比较。当前原EI+MSRA+均值池化+第二模块保持，未加载或训练原EI；本轮只对冻结缓存上的新增诊断读出拟合。

## 分类取舍及主要机制比较

完整DSMIL相对基线：纠错{corrections['FULL']['fixed']}例、新增错误{corrections['FULL']['new_errors']}例，净正确数增加{corrections['FULL']['correct']-int((basepred==y).sum())}例；完整逐样本记录已保存。

基线与FULL的四类召回分别为{[round(v*100,6) for v in base['recall']]}与{[round(v*100,6) for v in full['recall']]}。PCV从25/29降至24/29，wet从50/58升至54/58，no_amd与dry保持31/31、4/4。总体正确数的增加伴随PCV损失，mAP亦未保护，不能只报净增加。

更关键的是：取消类别关键选择的MEAN_QUERY达到114/122，完整DSMIL为113/122。两组实例分类器参数逐值相同；其辅助max读出在相同输入上的函数也相同，未通过额外监督数量制造差别。完整方案相比MEAN_QUERY变化{int((fp!=nc).sum())}例，纠错{int(((nc!=y)&(fp==y)).sum())}例，新增错误{int(((nc==y)&(fp!=y)).sum())}例。完整方案mAP仅比该对照高{(full['mAP']-values['MEAN_QUERY']['mAP'])*100:.6f}个百分点，不能把排序微差当成额外分类收益。

**当前证据不支持类别关键实例选择是有效增量。** 局部全局查询读出与完整读出都可能带来部分纠错，但本次对照并未证明关键选择机制优于更简单参照，且二者均有PCV取舍。因此不自动把MEAN_QUERY换成新候选继续开发。

## 核验和停止规则

- 初始化三组在122例上逐值复现原基线；不是仅沿用旧预检。
- 全部600条更新日志连续、无追加预算；同一固定seed0和batch8顺序。
- 两模态query在首次有效更新后的第2步反向均获得有限、非零梯度，计入原200步预算，没有额外预检更新。
- 三份小型新读出检查点SHA256、形状、有限性与最终state哈希已在CPU核验；原EI大权重未下载。
- 已由各NPZ独立复算统一Softmax指标、Macro PRF、混淆矩阵及召回，并核对JSON；完整CSV在本目录。
- 筛选条件：{gate}。未按mS2另挑点、未根据79例选择权重。
- 原输入缓存和运行源码的前后SHA256在完成回执中验证不变；原基线作为冻结z0保留，新读出增量并不保证训练后决策无损。
- 本轮耗时约{c['elapsed_seconds']:.2f}秒，GPU峰值预留{c['peak_reserved_bytes']/2**20:.1f}MiB；不含本机准备、文件传输或其他实验成本。

## 原因能解释到哪里

直接观察到的失败原因是**关键选择未超过同参数非关键查询对照，同时PCV召回与mAP保护条件未满足**。本轮不是梯度断路，也不是此前Softmax接口数值失败。

为何某个关键Patch导致某例错误，还未做证据干预，不能从结果直接断定为噪声Patch、病灶错误定位或特定病理因素。200次小批次是预先固定的有限筛查，不证明所有DSMIL配置均无效；同时不能以训练可能不足为理由自动延长预算。

122例已被上游EI训练见过，不是完整OOF；dry仅4个内部评价样本，患者映射未知，79例反复开发。没有显著性、独立泛化或第三创新成立结论。

本轮到此停止。保留所有源码、结果及失败的筛选结论，服务器保持开启。
'''
with (H/'DSMIL三组受控读出筛选报告.md').open('x',encoding='utf-8') as f:f.write(report)
print(json.dumps(dict(gate=gate,metrics=rows,corrections=corrections,FULL_vs_MEANQUERY_changes=int((fp!=nc).sum())),ensure_ascii=False))
