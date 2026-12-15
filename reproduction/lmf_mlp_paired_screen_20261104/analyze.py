"""Read saved arrays/checkpoints only; no model forward, training or new selection."""
from pathlib import Path
from collections import Counter
import csv,datetime,hashlib,importlib.util,json,math
import numpy as np
H=Path(__file__).resolve().parent;D=H/'verified_download';ROOT=H.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def arr(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def equal(a,b):
 if isinstance(a,dict):assert set(a)==set(b);[equal(a[k],b[k]) for k in a]
 elif isinstance(a,list):assert len(a)==len(b);[equal(x,y) for x,y in zip(a,b)]
 elif isinstance(a,(float,int)):assert abs(a-b)<1e-12,(a,b)
 else:assert a==b
manifest=read(D/'remote_delivery_manifest.json');done=read(D/'completed.json');cfg=read(H/'run_config.json')
assert manifest['exit0'] and manifest['pid_exited'] and done['updates_total']==2940 and not (D/'failed.json').exists()
for name,v in manifest['files'].items():assert sha(D/name)==v['sha256'],name
for name in ['train.py','bimodal_lmf.py','run_config.json','input_manifest.json','launch_review.json']:assert sha(H/name)==sha(D/name)
sourcechecks=[]
for path,digest in read(D/'protected_inputs_final.json')['hashes'].items():
 if '/code/' not in path:continue
 local=ROOT/path.split('/code/',1)[1]
 if local.is_file():assert sha(local)==digest;sourcechecks.append(str(local))
assert read(D/'protected_inputs_final.json')['all_files_unchanged']
spec=importlib.util.spec_from_file_location('metrics',ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py');mm=importlib.util.module_from_spec(spec);spec.loader.exec_module(mm)
pre=H.parent/'lmf_integration_zero_train_20261104/verified_download';barr=arr(pre/'baseline_reproduction.npz');labels=barr['labels'];ids=barr['ids'];bp=barr['mean'].argmax(1)
b=mm.evaluate(barr['mean'],labels)['metrics']['softmax'];equal(b,read(D/'baseline_metrics.json'))
data=arr(pre/'paired_train_CLS.npz');assert len(set(data['ids']))==610 and not set(data['ids'])&set(ids)
classes=cfg['class_order'];metrics_keys=['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'];overview=[];times=[];classrows=[];samples=[];errorrows=[];summaries={};sequences={};trained=[]
def mr(name,step,m,correct):return dict(model=name,step=step,**{k:m[k]*100 for k in metrics_keys},correct=correct)
overview.append(mr('EI_MSRA_MEAN','baseline',b,69))
def perclass(name,step,m):
 for k,c in enumerate(classes):classrows.append(dict(model=name,step=step,class_name=c,support=m['class_support'][k],AP=m['class_AP'][k]*100,AUC=m['class_AUC'][k]*100,Precision=m['class_precision'][k]*100,Recall=m['recall'][k]*100,F1=m['class_F1'][k]*100,confusion_row=json.dumps(m['confusion_matrix'][k])))
perclass('EI_MSRA_MEAN','baseline',b)
for group in ['LMF','MLP']:
 g=D/group;records=[];probabilities={};outputs={}
 for step in cfg['validation_steps']:
  z=arr(g/f'validation_step{step:04d}.npz');assert np.array_equal(z['ids'],ids) and np.array_equal(z['labels'],labels)
  assert z['scores'].shape==(79,4) and np.isfinite(z['scores']).all()
  m=mm.evaluate(z['scores'],labels)['metrics']['softmax'];receipt=read(g/f'validation_step{step:04d}.json');equal(m,receipt['metrics'])
  correct=int((z['scores'].argmax(1)==labels).sum());assert correct==receipt['correct']
  zz=z['scores'].astype('float64');prob=np.exp(zz-zz.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
  loss=float(-np.log(prob[np.arange(79),labels]).mean());assert abs(loss-receipt['val_loss'])<1e-5
  record=dict(step=step,metrics=m,correct=correct,receipt=receipt);records.append(record);probabilities[step]=prob;outputs[step]=z['scores']
  times.append(dict(**mr(group,step,m,correct),val_loss=receipt['val_loss'],train_unique_loss=receipt['train_unique_loss'],train_unique_correct=receipt['train_unique_correct']))
 best=max(records,key=lambda x:x['metrics']['mAP']);completed=read(g/'completed.json');assert best['step']==completed['selected_step']==done['groups'][group]['selected_step']
 assert sha(g/f"checkpoint_step{best['step']:04d}.pt")==completed['selected_checkpoint_sha256']
 summaries[group]=dict(selected=best,endpoint=records[-1]);trained.append(dict(group=group,selected_step=best['step'],selected_TRAIN_correct=best['receipt']['train_unique_correct'],endpoint_TRAIN_correct=records[-1]['receipt']['train_unique_correct']))
 logs=[json.loads(s) for s in (g/'training.jsonl').read_text().splitlines()];assert [r['step'] for r in logs]==list(range(1,1471))
 for r in logs:
  step=r['step']-1
  ratio=step/147 if step<147 else .0001+.9999*.5*(1+math.cos(math.pi*(step-147)/(1470-147)))
  assert abs(r['lr_before']-.001*ratio)<1e-15
  assert len(r['indices'])==8 and all(0<=i<610 for i in r['indices']) and np.isfinite(r['loss'])
  assert len(r['gradient_norms'])==4 and all(np.isfinite(v) and v>=0 for v in r['gradient_norms'].values())
 seq=np.asarray([r['indices'] for r in logs],dtype='<i8');digest=hashlib.sha256(seq.tobytes()).hexdigest();assert digest==completed['ordered_batch_indices_sha256'];sequences[group]=seq
 for which,record in [('selected',best),('endpoint',records[-1])]:
  step=record['step'];m=record['metrics'];probs=probabilities[step];pred=outputs[step].argmax(1);corrected=(bp!=labels)&(pred==labels);newerr=(bp==labels)&(pred!=labels)
  assert int(corrected.sum()-newerr.sum())==record['correct']-69
  overview.append(dict(**mr(group+'_'+which,step,m,record['correct']),corrected_vs_mean=int(corrected.sum()),new_errors_vs_mean=int(newerr.sum())))
  perclass(group+'_'+which,step,m)
  for i,rid in enumerate(ids):
   row=dict(group=group,point=which,step=step,record_id=str(rid),true_class=classes[labels[i]],baseline_prediction=classes[bp[i]],prediction=classes[pred[i]],corrected=bool(corrected[i]),new_error=bool(newerr[i]),prediction_changed=bool(pred[i]!=bp[i]))
   for c in range(4):row['p_'+classes[c]]=float(probs[i,c]);row['logit_'+classes[c]]=float(outputs[step][i,c])
   row['true_minus_strongest_other']=float(probs[i,labels[i]]-np.max(np.delete(probs[i],labels[i])))
   samples.append(row)
   if row['prediction_changed']:errorrows.append(row.copy())
  record['corrected']=int(corrected.sum());record['new_errors']=int(newerr.sum());record['dry_to_wet']=int(((labels==1)&(pred==3)).sum());record['pcv_to_wet']=int(((labels==2)&(pred==3)).sum())
assert np.array_equal(sequences['LMF'],sequences['MLP'])
table('完整指标对比.csv',[{**row,'corrected_vs_mean':row.get('corrected_vs_mean',0),'new_errors_vs_mean':row.get('new_errors_vs_mean',0)} for row in overview])
table('全部验证时点指标.csv',times);table('逐类指标与混淆矩阵.csv',classrows);table('逐样本预测变化.csv',samples)
if errorrows:table('预测改变与错误明细.csv',errorrows)
table('训练拟合状态.csv',trained)
lm=summaries['LMF']['selected'];ml=summaries['MLP']['selected'];assert not done['LMF_candidate']
completed_time=datetime.datetime.fromtimestamp(done['completed_unix'],datetime.timezone(datetime.timedelta(hours=8))).isoformat()
review=[dict(order=1,type='信源',passed=True,evidence='83 downloaded new-task files verified by SHA. Original source/config/cache/weight hashes checked before/after on server; matching local inputs independently checked. CPU selected-checkpoint shapes/count/finite passed. Exit0 and actual PID exited.'),dict(order=2,type='逻辑',passed=True,evidence='All22 validation NPZ recomputed with shared softmax metrics and matched JSON. Max raw valmAP and selected checkpoints independently checked. Exact2940 updates, matching batch sequences and LR schedule checked. Baseline retained, endpoint not confused with best.',limitation='Readout-only frozen features; same budget is not proof of equal convergence across architectures.'),dict(order=3,type='未证实信息',passed=True,evidence='Both fail candidate criteria; no automatic repair or seed search. No Test/backbone inference. Small repeated validation and task-fitted TRAIN caches do not support independence, significance or universality. Training/development gap observed; root cause not proven.')]
save('独立复核与三级串行自审.json',dict(state='COMPLETED_NO_GO',serial_reviews=review,completed_time=completed_time,local_files_checked=sourcechecks,no_new_inference=True,no_Test=True,LMF_candidate=False))
def fmtline(title,record):
 m=record['metrics'];return f"|{title}|{record['step']}|{m['mAP']*100:.4f}|{m['mAUC']*100:.4f}|{m['mS2']*100:.4f}|{m['Precision']*100:.4f}|{m['Recall']*100:.4f}|{m['F1']*100:.4f}|{m['accuracy']*100:.4f}|{record['correct']}/79|"
report=f'''## Material Passport
类型：固定预算、单seed0、冻结特征的LMF与相近参数MLP对照。状态：运行成功；候选筛选未通过；NO-GO。
完成时间：{completed_time}。

# 结论
不保留LMF为第二模块候选。本轮LMF最佳mAP低于原均值基线和参数匹配MLP；两组新头均损害dry与PCV召回。保留EI＋MSRA＋多OCT均值池化，不追加预算、换种子或调参。该结论限于本轮读出适配方案，不是证明所有低秩融合均无效。

# 固定协议
610条唯一训练记录的同版本成对CLS，类别155/19/144/292；按原1168平衡行（每类292行）训练。79例开发验证，固定类别顺序no_amd、dry_amd、pcv、wet_amd。TRAIN特征来自已在当前任务拟合的模型，不是OOF；患者级身份独立性未知。
LMF rank4有24616参数，MLP为1536→16→4、GELU，共24660参数，相差44。新头取代原预测读出，原头/路由只保留为基线；未做残差或概率融合。输入均为经过INT/MSRA的两路postnorm CLS，OCT已均值聚合，不能称为独立单模态证据。
每组1470步、seed0、batch8、FP32、CE、SGD lr0.001/momentum0.95/weight_decay0.0001。147步预热，本轮1470步内余弦衰减至1e-7；不同于原7350总步调度，启动前已固定，不依据新验证成绩选择。第一步lr0、首次参数改变由运行记录确认。两组完整批次序列逐值相同。
仅在0、147至1470共11点验证，按未舍入Softmax mAP最大点选择，精确并列取最早。最终1470点单列，不按Accuracy或F1另挑点。不实例化EI，无原模型前向或反向，无原参数更新；不是完整EI重训。

# 指标（百分数）
|模型|选点|mAP|mAUC|mS2|Macro Precision|Macro Recall|Macro F1|Accuracy|正确数|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|EI＋MSRA＋均值|既有|{b['mAP']*100:.4f}|{b['mAUC']*100:.4f}|{b['mS2']*100:.4f}|{b['Precision']*100:.4f}|{b['Recall']*100:.4f}|{b['F1']*100:.4f}|{b['accuracy']*100:.4f}|69/79|
{fmtline('LMF最佳',lm)}
{fmtline('MLP最佳',ml)}
{fmtline('LMF终点',summaries['LMF']['endpoint'])}
{fmtline('MLP终点',summaries['MLP']['endpoint'])}

LMF最佳相对均值：mAP {(lm['metrics']['mAP']-b['mAP'])*100:+.4f}、mAUC {(lm['metrics']['mAUC']-b['mAUC'])*100:+.4f}、mS2 {(lm['metrics']['mS2']-b['mS2'])*100:+.4f}、Macro F1 {(lm['metrics']['F1']-b['F1'])*100:+.4f}、Accuracy {(lm['metrics']['accuracy']-b['accuracy'])*100:+.4f}个百分点。LMF相对MLP的mAP {(lm['metrics']['mAP']-ml['metrics']['mAP'])*100:+.4f}个百分点，虽正确数多2例，仍未证明乘性交互优于普通读出。

# 逐类及逐样本取舍
基线四类召回为100/80/85/84.2105%；LMF最佳为100/65/70/84.2105%；MLP最佳为100/60/65/84.2105%。
LMF相对基线纠正{lm['corrected']}例、新增{lm['new_errors']}例错误，净少6例；MLP纠正{ml['corrected']}例、新增{ml['new_errors']}例，净少8例。逐样本明细包含完整记录ID、概率、logits、预测与纠错标记，无选择性汇报。
基线dry→wet为2例、PCV→wet为2例；LMF最佳分别{lm['dry_to_wet']}、{lm['pcv_to_wet']}例；MLP最佳分别{ml['dry_to_wet']}、{ml['pcv_to_wet']}例。不能只用总正确数解释全部类别取舍。

# 为什么本轮未通过
直接观察：两种新头都能显著降低训练损失，终点LMF在610条训练记录上正确{summaries['LMF']['endpoint']['receipt']['train_unique_correct']}例、MLP正确{summaries['MLP']['endpoint']['receipt']['train_unique_correct']}例，开发验证仍分别58与61例。LMF训练损失从{summaries['LMF']['selected']['receipt']['train_unique_loss']:.6f}（最佳441）降至{summaries['LMF']['endpoint']['receipt']['train_unique_loss']:.6f}，但验证mAP从87.6510%降至83.2862%。这表明“没有梯度或完全学不动”不能解释结果；存在明显训练与开发验证表现差距，延长当前训练没有被本轮证据支持。
合理解释：替换原读出没有自动继承原头与路由判别边界；小量唯一dry记录、训练内特征、独立新分类头与训练目标均可能影响迁移。训练/验证差距与过拟合相容，但单次两组对照不能把根因唯一归于参数量、乘法结构、CE、特征不足、采样或患者交叉。
原EI权重本轮未载入训练进程，因此退化发生在新头读出与预测上，不是MSRA或骨干本轮被破坏。相近参数MLP也下降，不支持“只需换成LMF便能解决当前融合瓶颈”。

# 接受规则和审核
预先要求正确至少70/79、mAP严格高于均值、mS2与Macro F1不降、四类召回不低于均值；LMF还需mAP高于MLP且正确数不少于MLP。两组均未通过基线保护，LMF也未通过结构mAP对照。
完整22个验证NPZ独立复算与JSON逐项一致，选点、检查点SHA、训练步数、batch顺序及学习率均已核对。CPU选中检查点检查形状、参数量及有限性通过。原源码/配置/缓存/权重文件前后哈希未变；没有对未实例化原模型冒称本轮计算图梯度检查。
训练核心实际耗时{done['elapsed_seconds']:.3f}秒，峰值预留显存{done['peak_reserved_bytes']/2**30:.3f}GiB；仅为小头缓存训练，不包括前轮特征提取或本轮报告准备。退出码0，训练PID {manifest['pid']}已退出，无failed.json；服务器保持开启。
信源、逻辑、未证实信息由当前主智能体串行自审。79例反复开发、单探索种子、患者身份未知、无Test，不作独立泛化、显著性或创新成立的主张。不得因短程最佳点低于基线而强行换指标选点。

# 停止
保留全部结果和当前均值基线。本轮完成后停止，不自动补救、追加训练、扫描超参或更换模块。再次研究需要新的问题证据和明确授权。
'''
with (H/'LMF与MLP单组对照审计报告.md').open('x',encoding='utf-8') as f:f.write(report)
save('analysis_summary.json',dict(completed=completed_time,decision='NO_GO',baseline=b,groups=summaries,LMF_candidate=False,server_kept_on=True))
files=[p for p in H.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in ['SHA256SUMS.txt']]
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
 for p in sorted(files):f.write(sha(p)+'  '+p.relative_to(H).as_posix()+'\n')
print(json.dumps(dict(state='COMPLETED_NO_GO',time=completed_time,LMF_step=lm['step'],LMF_correct=lm['correct'],LMF_corrections=lm['corrected'],LMF_new_errors=lm['new_errors'],MLP_step=ml['step'],MLP_correct=ml['correct'],MLP_corrections=ml['corrected'],MLP_new_errors=ml['new_errors'],report=str(H/'LMF与MLP单组对照审计报告.md')),ensure_ascii=False))
