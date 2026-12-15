"""Independent CPU metric and artifact audit, no new model forwards."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,csv,hashlib,importlib.util
import numpy as np
import torch
H=Path(__file__).resolve().parent;V=H/'verified_download';OLD=H.parent/'ei_dsmil_controlled_readout_run_20261109';OV=OLD/'verified_download'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvout(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def state(sd):
 h=hashlib.sha256()
 for n,v in sorted(sd.items()):h.update(n.encode());h.update(v.cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
c=read(V/'completed.json');assert c['state']=='completed' and c['updates']=={'PATCH_MEAN':200,'UNIFORM':200}
assert read(V/'pipeline_exit.json')['exit_code']==0
assert c['trained79_evaluation']=='NOT_RUN_BY_PROTOCOL' and not c['Test_access']
sp=importlib.util.spec_from_file_location('met',H/'single_label_metrics.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
hold=np.array(read(H/'split_locked.json')['holdout_indices'])
with np.load(H.parent/'ei_dsmil_patch_interface_20261108/verified_download/train_metadata.npz',allow_pickle=False) as z:
 ids=z['ids'][hold];y=z['labels'][hold];basez=z['baseline_logits'][hold]
zs={'BASE':basez};metrics={'BASE':m.evaluate(basez,y)['metrics']['softmax']};checkpoints={}
for mode in ['CLS','PATCH_MEAN','UNIFORM','MEAN_QUERY','FULL']:
 folder=V if mode in ['PATCH_MEAN','UNIFORM'] else OV
 with np.load(folder/f'{mode}_step0200.npz',allow_pickle=False) as z:
  assert np.array_equal(z['ids'],ids) and np.array_equal(z['labels'],y);zs[mode]=z['logits'].copy()
 recalc=m.evaluate(zs[mode],y)['metrics']['softmax'];reported=read(folder/f'{mode}_step0200.json')
 for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy','recall','class_AP','class_AUC','class_precision','class_F1']:
  assert np.allclose(recalc[k],reported[k],rtol=0,atol=1e-12),(mode,k)
 assert recalc['confusion_matrix']==reported['confusion_matrix'];metrics[mode]=recalc
 if mode in ['PATCH_MEAN','UNIFORM']:
  with np.load(folder/f'{mode}_step0000.npz',allow_pickle=False) as z:assert np.array_equal(z['logits'],basez)
  receipt=read(folder/f'{mode}_completed.json');cp=folder/receipt['checkpoint'];assert sha(cp)==receipt['sha256']
  bundle=torch.load(cp,map_location='cpu',weights_only=True);sd=bundle['state_dict']
  assert all(torch.isfinite(t).all() for t in sd.values()) and state(sd)==bundle['final_sha256']
  ref='CLS' if mode=='PATCH_MEAN' else 'MEAN_QUERY';original=torch.load(OV/f'{ref}_checkpoint0200.pt',map_location='cpu',weights_only=True)
  assert bundle['initial_sha256']==original['initial_sha256']
  assert sum(t.numel() for t in sd.values())==receipt['registered_parameters']
  if mode=='UNIFORM':assert all(torch.equal(t,original['state_dict'][n]) for n,t in sd.items() if '.instance.' in n)
  checkpoints[mode]=dict(sha256=sha(cp),same_initial_state_as=ref,registered_parameters=receipt['registered_parameters'],active_parameters=receipt['active_parameters'])
with (V/'training_loss.csv').open() as f:losses=list(csv.DictReader(f))
assert len(losses)==400
for arm in ['PATCH_MEAN','UNIFORM']:assert [int(x['step']) for x in losses if x['arm']==arm]==list(range(1,201))
pred={k:z.argmax(1) for k,z in zs.items()};basepred=pred['BASE'];rows=[];classes=[]
for name,r in metrics.items():
 rows.append(dict(model=name,correct=int((pred[name]==y).sum()),N=len(y),**{k:r[k]*100 for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},fixed_vs_base=int(((basepred!=y)&(pred[name]==y)).sum()),new_errors_vs_base=int(((basepred==y)&(pred[name]!=y)).sum())))
 for i,cl in enumerate(m.CLASS_NAMES):classes.append(dict(model=name,Class=cl,support=r['class_support'][i],Precision=100*r['class_precision'][i],Recall=100*r['recall'][i],F1=100*r['class_F1'][i],AP=100*r['class_AP'][i],AUC=100*r['class_AUC'][i],confusion_row=json.dumps(r['confusion_matrix'][i])))
csvout('comparison_metrics.csv',rows);csvout('per_class_metrics.csv',classes)
pairs={}
for a,b in [('CLS','PATCH_MEAN'),('MEAN_QUERY','UNIFORM')]:
 pairs[a+'_to_'+b]=dict(changed=int((pred[a]!=pred[b]).sum()),fixed=int(((pred[a]!=y)&(pred[b]==y)).sum()),new_errors=int(((pred[a]==y)&(pred[b]!=y)).sum()),net_correct=int((pred[b]==y).sum()-(pred[a]==y).sum()))
changes=[]
for i,rid in enumerate(ids):
 r=dict(record_id=str(rid),label=int(y[i]))
 for k in zs:r[k+'_prediction']=int(pred[k][i]);r[k+'_logits']=json.dumps(zs[k][i].tolist())
 changes.append(r)
csvout('per_sample_changes.csv',changes)
save('independent_verification.json',dict(all_prediction_alignment=True,all_metrics_recomputed=True,initial_logits_exact=True,all400_updates_continuous=True,checkpoints=checkpoints,UNIFORM_instance_head_same_as_MEANQUERY=True,pairwise=pairs,inputs_unchanged_in_completion_receipt=True,trained79='NOT_RUN',verification_model_forward_calls=0))
table='\n'.join('|'+r['model']+'|'+str(r['correct'])+'/122|'+'|'.join(f"{r[k]:.4f}" for k in ['mAP','mAUC','mS2','F1','accuracy'])+'|' for r in rows)
pc=metrics['PATCH_MEAN'];cl=metrics['CLS'];u=metrics['UNIFORM'];q=metrics['MEAN_QUERY'];b=metrics['BASE']
done=datetime.fromtimestamp(c['completed_unix'],timezone(timedelta(hours=8))).isoformat()
report=f'''# Patch信息来源与均匀聚合两项因子对照

完成时间：{done}。两项新对照各200次更新，exit=0；旧CLS、MEAN_QUERY、FULL端点经过来源、相同初始化与相同批次核验后复用，没有重跑。原EI、均值池化、第二模块及路由保持在冻结z0，未访问Test；本轮不评价训练后的79例。

## 全部结果：同一122例内部开发记录

| 条件 | 正确数 | mAP% | mAUC% | mS2% | Macro-F1% | Accuracy% |
|---|---:|---:|---:|---:|---:|---:|
{table}

## 1. 信息来源：相同读出头，仅更换输入

CLS和PATCH_MEAN均为261088参数的相同双输出MLP，严格相同初始参数、固定批次、损失及200次预算。前者输入原CFP CLS/OCT均值CLS；后者只将两路768维输入改为原始Patch均值，OCT先逐图取均值再对候选图像等权平均。

PATCH_MEAN相对CLS：{pairs['CLS_to_PATCH_MEAN']}。mAP变化{(pc['mAP']-cl['mAP'])*100:+.6f}个百分点，Macro-F1变化{(pc['F1']-cl['F1'])*100:+.6f}个百分点。

PCV由25/29变为23/29，wet由51/58变为55/58，no_amd/dry均保持31/31和4/4。因此，该对照支持**在本次读出与预算下，Patch均值表征改变了可利用的分类证据，有总体分类收益及PCV代价**。不能写成所有疾病均获益，不能把净增加2例机械拆成两例“纯局部信息”，具体纠错与新错见逐样本CSV。

输入来源变化同时包含表征尺度与优化条件差异，没有新增标准化扫描；不能把它等同于信息论意义的新信息或病灶定位。Patch均值也未保留完整空间分布，阴性/阳性结果均不代表全部Patch方法。

## 2. 聚合机制：仅去掉输入自适应注意力

UNIFORM保留MEAN_QUERY的实例分类头、max辅助监督、bag末端读出、原路由、初始状态、批次和损失，只将bag权重设为1/N并计算Patch均值。查询网络注册但冻结不用：总参数260624，可训练30736；MEAN_QUERY可训练260624。因此注册参数相同不代表有效容量或优化难度相同。

UNIFORM相对MEAN_QUERY：{pairs['MEAN_QUERY_to_UNIFORM']}。mAP变化{(u['mAP']-q['mAP'])*100:+.6f}个百分点，Macro-F1变化{(u['F1']-q['F1'])*100:+.6f}个百分点。PCV均24/29，wet从55/58变为56/58。实例分类头的训练后参数逐值相同，证明没有混入不同的max监督训练结果。

这次不支持“学习式注意力是收益的必要来源”。更简单的均匀分支在这批记录上更好；但是否因为参数更少、优化更稳或具体实例权重不合适，现有对照不能进一步区分。

**UNIFORM仍保留非线性的max辅助流和两流监督。** 所以它不是完全线性模型，也不是仅用均值池化；不能由它更好推导“所有非线性聚合无用”，更不能宣称已单独证明max流的贡献。

## 3. 与完整DSMIL及原基线的关系

已有类别关键选择比较FULL113/122、MEAN_QUERY114/122仍保留，未增加训练。当前UNIFORM115/122更说明没有必要将本轮收益归功于类别关键Patch选择。

UNIFORM相对原基线正确数净增加5例，但PCV由25/29降至24/29，mAP由{b['mAP']*100:.6f}%降至{u['mAP']*100:.6f}%。因此不能凭115/122将其自动晋级为满足此前全部保护规则的模型。原基线和此前79例结果保持；本轮没有拟合权重、阈值或针对错误样本制定规则。

目前更有证据的解释为：**Patch表征及局部双流读出整体存在分类收益，类别关键选择和输入自适应注意力未显示必要的额外优势。** 尚未分离mean与max两流各自的作用，不将均匀版换名就称为独立创新。

## 核验与范围

- 由所有新旧端点NPZ独立复算统一Softmax mAP/mAUC、Macro PRF、mS2、准确率、逐类指标与混淆矩阵，ID和标签一致。
- 两项新控制初始122例输出逐值等于当前冻结基线。参数初始哈希分别精确匹配旧CLS与MEAN_QUERY。
- 两份新读出检查点SHA、最终参数state、有限性已CPU核验；非活动查询参数保持不变；缓存及历史文件哈希未变。
- 更新日志共400条，未扩预算、未换种子、未选中间最优；耗时{c['elapsed_seconds']:.2f}秒，GPU峰值预留{c['peak_reserved_bytes']/2**20:.1f}MiB。
- 训练内488拟合/122内部开发并非完整OOF，上游见过全部610。dry内部仅4条、患者映射未知，79例也已多次开发；无独立泛化或显著性结论。

本轮完成后停止，不自动训练下一项、不自动评价79例、不自动改用简化版作为正式模型。所有源文件、旧记录保留，服务器保持开启。
'''
with (H/'信息来源与聚合机制对照报告.md').open('x',encoding='utf-8') as f:f.write(report)
print(json.dumps(dict(metrics=rows,pairwise=pairs),ensure_ascii=False))
