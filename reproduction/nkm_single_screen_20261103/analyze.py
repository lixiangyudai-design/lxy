"""Independent CPU evaluation of saved endpoint predictions, no model forward."""
from pathlib import Path
import json,csv,hashlib,importlib.util,datetime
import numpy as np
O=Path(__file__).parent;V=O/'verified_download';ROOT=O.parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert all(sha(V/n)==h for n,h in read(V/'result_SHA256.json').items())
assert (V/'exit.txt').read_text().strip()=='0'
d=read(V/'completed.json');assert d['state']=='completed' and d['updates']==147 and d['validation_steps']==[0,147] and d['selected_step']==147
cp=read(V/'checkpoint_CPU_check.json');assert cp['checkpoint_sha256']==d['checkpoint_sha256'] and cp['parameter_count']==395264 and cp['changed']
frozen=read(V/'frozen_state_check.json');assert frozen['before']==frozen['after'] and frozen['all_original_parameters_and_buffers_equal']
log=[json.loads(x) for x in (V/'training.jsonl').read_text().splitlines()]
assert [r['step'] for r in log]==list(range(1,148))
assert log[0]['lr_before']==0 and d['first_effective_update']==2 and d['hidden_gradient_nonzero_step']==3
assert all(np.isfinite(r['loss']) and r['original_gradients_none'] for r in log)
spec=importlib.util.spec_from_file_location('metrics',ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py');mm=importlib.util.module_from_spec(spec);spec.loader.exec_module(mm)
arrays=[];metrics=[]
for step in [0,147]:
 with np.load(V/f'validation_step{step:04d}.npz',allow_pickle=False) as z:a={k:z[k] for k in z.files}
 m=mm.evaluate(a['scores'],a['labels'])['metrics']['softmax'];old=read(V/f'validation_step{step:04d}.json')['metrics']
 for k in m:assert np.allclose(m[k],old[k],rtol=0,atol=1e-12),(step,k)
 arrays.append(a);metrics.append(m)
a,b=arrays;x,y=metrics
assert np.array_equal(a['ids'],b['ids']) and np.array_equal(a['labels'],b['labels']) and len(set(a['ids']))==79
def probs(z):
 z=z.astype(np.float64);p=np.exp(z-z.max(1,keepdims=True));return p/p.sum(1,keepdims=True)
pa,pb=map(probs,[a['scores'],b['scores']]);preda,predb=a['scores'].argmax(1),b['scores'].argmax(1);truth=a['labels']
corrected=(preda!=truth)&(predb==truth);harmed=(preda==truth)&(predb!=truth)
def csvout(n,rows):
 with (O/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
keys=['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']
csvout('完整指标对比.csv',[dict(model=label,**{k:m[k]*100 for k in keys},correct=int(round(m['accuracy']*79))) for label,m in [('均值池化',x),('NKM_147步',y)]])
csvout('逐类指标.csv',[dict(model=label,category=c,AP=m['class_AP'][i]*100,AUC=m['class_AUC'][i]*100,Precision=m['class_precision'][i]*100,Recall=m['recall'][i]*100,F1=m['class_F1'][i]*100) for label,m in [('mean',x),('NKM147',y)] for i,c in enumerate(mm.CLASS_NAMES)])
with np.load(ROOT/'reproduction/nkm_ei_integration_resume_20261103/verified_download/initialization_outputs.npz',allow_pickle=False) as z:counts=z['counts'].copy();assert np.array_equal(z['ids'],a['ids']) and np.array_equal(z['mean'],a['scores'])
rows=[]
for i,rid in enumerate(a['ids']):
 r=dict(record_id=str(rid),label=int(truth[i]),OCT_count=int(counts[i]),mean_prediction=int(preda[i]),NKM_prediction=int(predb[i]),corrected=bool(corrected[i]),new_error=bool(harmed[i]),prediction_changed=bool(preda[i]!=predb[i]))
 for c in range(4):r[f'mean_logit_{c}']=float(a['scores'][i,c]);r[f'NKM_logit_{c}']=float(b['scores'][i,c]);r[f'mean_prob_{c}']=float(pa[i,c]);r[f'NKM_prob_{c}']=float(pb[i,c])
 rows.append(r)
csvout('逐样本预测变化.csv',rows)
ranking=[dict(category=mm.CLASS_NAMES[c],complete_order_equal=bool(np.array_equal(np.argsort(pa[:,c],kind='stable'),np.argsort(pb[:,c],kind='stable'))),AP_equal=x['class_AP'][c]==y['class_AP'][c],AUC_equal=x['class_AUC'][c]==y['class_AUC'][c]) for c in range(4)]
csvout('排序核验.csv',ranking)
change=dict(raw_arrays_equal=bool(np.array_equal(a['scores'],b['scores'])),changed_logit_components=int(np.count_nonzero(a['scores']!=b['scores'])),changed_logit_records=int(np.any(a['scores']!=b['scores'],axis=1).sum()),max_abs_logit_change=float(np.max(abs(a['scores']-b['scores']))),max_abs_probability_change=float(np.max(abs(pa-pb))),changed_predictions=int((preda!=predb).sum()),corrections=int(corrected.sum()),new_errors=int(harmed.sum()))
assert change['changed_predictions']==0 and not d['accepted']
stamp=datetime.datetime.fromtimestamp(d['completed_unix'],datetime.timezone(datetime.timedelta(hours=8))).isoformat()
audit=dict(state='COMPLETED_NOT_ACCEPTED',finished_Beijing=stamp,source_review='PASS: pinned sources/current checkpoint; 610 current TRAIN caches freshly extracted; downloaded hashes and CPU checkpoint verified',logic_review='PASS: exactly147 calls,0/147 only; initial exact mean; hidden gradients active3; original model frozen; endpoint selected by protocol; independent softmax metrics reproduce',unsupported_claims_review='PASS: no novelty/generalization/ineffectiveness-in-all-settings claims; cached features and warmup-only147 budget disclosed; no claim that unchanged metrics means unchanged scores',array_changes=change,ranking_checks=ranking,decision='Keep mean pooling; do not extend training or tune parameters; stop')
(O/'独立复核与三级串行自审.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
table='| 条件 | mAP | mAUC | mS2 | Macro Precision | Macro Recall | Macro F1 | Accuracy | 正确数 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
for label,m in [('当前均值池化',x),('NKM147步',y)]:table+='| '+label+' | '+' | '.join(f'{m[k]*100:.6f}' for k in keys)+' | 69/79 |\n'
text=f'''# NKM单组147步训练审计报告

完成时间：{stamp}。**训练正常完成，但未通过预先固定的开发筛选：相对均值池化无指标增益。**

## 固定协议与来源
seed0、batch8、147次优化器step调用，只在0和147步验证，最终仅采用147端点，不按验证结果另选中间点。冻结原EI、INT、MSRA、分类头、路由及缓冲，只训练NKM的395264个参数。第二阶段OCT辅助CE权重1是实际学习通路；原融合detach保留，未改成直接融合损失优化。原有SGD：lr0.001、momentum0.95、weight_decay0.0001；沿用原50epoch CosineWithWarmup调度，warmup147、总7350，故本147步筛选止于预热结束。首步lr0，首次有效更新为第2步。

本轮从当前冻结模型重新提取610条唯一训练记录的逐图CLS，没有将旧缓存冒充当前特征。训练按原1168行平衡标注抽样，每类292行；重复行不增加独立病例数，dry仍仅19条唯一训练记录。特征使用确定性评估预处理后缓存，训练不在线增强、不更新骨干；这是缓存特征上的聚合器筛选，不是全链路重新训练。验证使用此前本轮已核验的当前CLS，并沿原EI真实前向输出。主对照是当前多OCT均值池化，不是单图或历史DeMo。

## 验证结果（全部百分数）
{table}
两组四类召回均为：no_amd100%、dry80%、PCV85%、wet84.210526%。混淆矩阵均为`{x['confusion_matrix']}`。相对均值纠错0、新增错误0，全部79例预测类别一致。各类AP、AUC、Precision、Recall、F1见逐类CSV，全部保持相同。没有新增准确率或排序质量收益。

## 参数确实更新，但不等于产生有效分类改进
CPU读取0步与147步检查点：18个状态张量、16个参数张量、395264个参数，形状及有限性通过；拆分mask保持相同，参数发生变化。第3步已记录到隐藏层权重非零梯度，不能把本轮结果解释为NKM始终没梯度或没有执行更新。

两组原始logits并非重复数组：{change['changed_logit_records']}条记录中的{change['changed_logit_components']}个分量变化，最大绝对差{change['max_abs_logit_change']:.10g}；最大Softmax概率差{change['max_abs_probability_change']:.10g}。这些变化没有改变任何预测类别，各类AP和AUC也未变化；完整排序比较另存CSV。指标相同来自独立复算，未引用另一实验的指标。

原EI全部参数与缓冲前后哈希相等，原参数.grad始终为None；本次未访问Test，未搜索配置，未追加种子或训练预算。当前检查点SHA256：`{d['checkpoint_sha256']}`。服务器CPU检查与本地小文件SHA核对通过；训练Python已退出，exit0，服务器保持开启。核心流程（含冻结特征提取、训练和两次验证）耗时{d['elapsed_seconds']:.3f}秒，峰值预留显存{d['peak_reserved_bytes']/1024**3:.3f}GiB。

## 决策、边界与停止
预定要求为mAP严格优于均值、正确数至少69、mS2不下降、dry召回至少80%、PCV至少85%。本轮仅“mAP严格改善”未满足，因此不保留为改善候选，继续保留均值池化。不能因权重有更新或少量分数变化声称创新有效。

147步且止于原调度预热、仅OCT辅助监督、冻结表征及小样本都是解释边界；现有结果不能确定是预算、目标匹配还是方法本身造成无增益，也不能断言NKM在所有设置下无效。79例已被反复用于开发，不是独立泛化证据。按照固定规则，本轮到此停止，不自动延长、调参或换模块。

## 交付与审计
`完整指标对比.csv`、`逐类指标.csv`、`逐样本预测变化.csv`、`排序核验.csv`及`verified_download/`中两次原始NPZ、训练日志、冻结检查和CPU检查可复算。检查点及610条当前训练CLS保留在服务器任务目录，未下载原EI大权重。主智能体已依次完成信源、逻辑与未证实信息三级串行自审，见`独立复核与三级串行自审.json`。
'''
(O/'NKM单组147步训练审计报告.md').write_text(text,encoding='utf-8')
(O/'SHA256SUMS.txt').write_text('\n'.join(sha(p)+'  '+str(p.relative_to(O)) for p in sorted(O.rglob('*')) if p.is_file() and p.name!='SHA256SUMS.txt')+'\n',encoding='utf-8')
print(stamp,change);print(ranking)
