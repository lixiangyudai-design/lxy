"""Independent saved-output audit. No fitting, original model, GPU or79/Test."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json,csv,hashlib,time,importlib.util
from datetime import datetime,timezone,timedelta
import numpy as np,torch
from torch.nn import functional as F
H=Path(__file__).resolve().parent;R=H.parent;D=H/'verified_download';READ={};T=time.monotonic()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):READ[str(p)]=sha(p);return json.loads(p.read_text(encoding='utf-8-sig'))
def arr(p):
 READ[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,x):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
def readcsv(p):
 READ[str(p)]=sha(p)
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
torch.set_num_threads(4)
p=load(H/'protocol.json');done=load(H/'completed_fit.json');receipt=load(D/'completed_summary.json');gate=load(H/'internal_gate.json');pre=load(H/'preflight_fit.json')
assert done['state']=='completed' and done['total_steps']==250 and not (H/'failed_fit_continuation.json').exists()
recovery=load(H/'download_verification_recovery.json');fail=load(H/'failed_fit.json')
assert 'FileNotFoundError' in fail['traceback'] and recovery['prior_optimizer_updates']==0
for n,w in done['inputs'].items():assert sha(Path(n))==w,n;READ[n]=w
data=arr(D/'train_relation_descriptors.npz');images=arr(D/'per_image_statistics.npz');out=arr(H/'outputs_step0050.npz')
assert np.array_equal(data['ids'],out['ids']) and np.array_equal(data['labels'],out['labels']) and np.array_equal(data['baseline_logits'],out['baseline_logits'])
assert len(set(data['ids']))==610 and np.array_equal(images['ids'],data['ids'])
off=images['offsets'];assert off.shape==(611,) and off[-1]==952 and np.array_equal(np.diff(off),data['counts'])
for j,a in enumerate(['MEANVAR','CROSS','SHUFFLED_CROSS']):
 av=np.stack([images['OCT'][off[i]:off[i+1],j].mean(0) for i in range(610)])
 recon=np.concatenate([images['CFP'][:,j],av],1).astype(np.float32)
 assert np.array_equal(recon,data[a]),a
for k in ['Q_CFP','Q_OCT']:assert np.allclose(images[k].T@images[k],np.eye(7),atol=1e-14,rtol=0)
assert np.allclose(images['cross_sketch'].T@images['cross_sketch'],np.eye(14),atol=1e-14,rtol=0)
fit=out['fit_indices'];hold=out['holdout_indices'];assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold)
split=load(H/'split_locked.json');assert data['ids'][fit].tolist()==split['fit_ids'] and data['ids'][hold].tolist()==split['holdout_ids']
schedule=load(H/'fixed_batch_schedule.json');assert all(set(b)<=set(fit) for b in schedule['batches'])
glob=arr(R/'ei_oct_detail_information_control_20261109/verified_download/train_features.npz')
for k in ['ids','labels','baseline_logits']:assert np.array_equal(glob[k],data[k])
cp=H/'heads_step0050.pt';assert sha(cp)==done['checkpoint_SHA256'];READ[str(cp)]=sha(cp)
checkpoint=torch.load(cp,map_location='cpu',weights_only=True);common=np.concatenate([glob['global_CFP'],glob['global_OCT']],1);ranks={}
with torch.inference_mode():
 for a in p['arms']:
  aux=np.zeros((610,28),np.float32) if a=='GLOBAL' else data[a]
  raw=np.concatenate([common,aux],1).astype(np.float64);mu=raw[fit].mean(0);sd=raw[fit].std(0);sd=np.where(sd>=1e-8,sd,1.)
  n=checkpoint['normalization'][a]
  assert np.array_equal(n['mean'].numpy(),mu) and np.array_equal(n['std'].numpy(),sd)
  st=checkpoint['states'][a];assert st['weight'].shape==(4,1564) and st['bias'].shape==(4,) and all(torch.isfinite(v).all() for v in st.values())
  x=torch.from_numpy(((raw-mu)/sd).astype(np.float32));z=(torch.from_numpy(data['baseline_logits'])+F.linear(x,st['weight'],st['bias'])).numpy()
  assert np.array_equal(z,out[a]),a
  ranks[a]=int(np.linalg.matrix_rank(x[fit,1536:].numpy().astype(np.float64),tol=1e-5))
old=load(H/'full_metrics.json');spec=importlib.util.spec_from_file_location('metric',H/'single_label_metrics.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
metrics={};rows=[];cases=[];labels=data['labels'];preds={a:out[a].argmax(1) for a in p['arms']};bp=out['baseline_logits'].argmax(1)
for tag,ix in [('fit488',fit),('internal122',hold)]:
 metrics[tag]={}
 for a,z in {'FROZEN_BASELINE':out['baseline_logits'],**{a:out[a] for a in p['arms']}}.items():
  m=mod.evaluate(z[ix],labels[ix])['metrics']['softmax'];metrics[tag][a]=m
  for k,v in m.items():assert np.allclose(np.asarray(v),np.asarray(old[tag][a][k]),atol=1e-14,rtol=0),(tag,a,k)
  pred=z[ix].argmax(1);y=labels[ix]
  rows.append(dict(split=tag,arm=a,correct=int((pred==y).sum()),N=len(ix),**{k:100*m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},fixes=int(((pred==y)&(bp[ix]!=y)).sum()),new_errors=int(((pred!=y)&(bp[ix]==y)).sum())))
for i in hold:
 if any(preds[a][i]!=bp[i] for a in p['arms']):
  cases.append(dict(record_id=str(data['ids'][i]),true_class=mod.CLASS_NAMES[labels[i]],baseline=mod.CLASS_NAMES[bp[i]],
   **{a:mod.CLASS_NAMES[preds[a][i]] for a in p['arms']},cross_fix=bool(preds['CROSS'][i]==labels[i] and bp[i]!=labels[i]),cross_new_error=bool(preds['CROSS'][i]!=labels[i] and bp[i]==labels[i])))
loss=readcsv(H/'training_loss.csv');assert len(loss)==250
for a in p['arms']:
 r=[v for v in loss if v['arm']==a];assert [int(v['step']) for v in r]==list(range(1,51));assert all(np.isfinite(float(v['loss'])) and float(v['gradient_norm'])>0 for v in r)
grad=readcsv(H/'initial_gradients.csv');assert all(float(v['auxiliary_gradient'])>0 for v in grad if v['arm']!='GLOBAL')
assert float(next(v for v in grad if v['arm']=='GLOBAL')['auxiliary_gradient'])==0
relation={a:dict(prediction_differences=int((preds['CROSS'][hold]!=preds[a][hold]).sum()),cross_correct_control_wrong=int(((preds['CROSS'][hold]==labels[hold])&(preds[a][hold]!=labels[hold])).sum()),control_correct_cross_wrong=int(((preds[a][hold]==labels[hold])&(preds['CROSS'][hold]!=labels[hold])).sum())) for a in p['arms'] if a!='CROSS'}
mm=metrics['internal122'];refs=['FROZEN_BASELINE','GLOBAL','MEANVAR','OLD4','SHUFFLED_CROSS']
count={a:int(((bp if a=='FROZEN_BASELINE' else preds[a])[hold]==labels[hold]).sum()) for a in ['FROZEN_BASELINE']+p['arms']}
checks=dict(correct_strictly_above_all=all(count['CROSS']>count[a] for a in refs),MacroF1_strictly_above_all=all(mm['CROSS']['F1']>mm[a]['F1'] for a in refs),mAP_protected=mm['CROSS']['mAP']>=mm['FROZEN_BASELINE']['mAP']-1e-12,mS2_protected=mm['CROSS']['mS2']>=mm['FROZEN_BASELINE']['mS2']-1e-12,recalls_protected=all(a>=b-1e-12 for a,b in zip(mm['CROSS']['recall'],mm['FROZEN_BASELINE']['recall'])))
assert checks==gate['checks'] and count==gate['correct']
assert not gate['passed'] and not gate['new79evaluation']
audit=dict(state='PASS',image_to_record_all_exact=True,all610saved_head_reconstruction_bitwise=True,all_metrics_match=True,
 input_alignment=True,normalization_fit_only=True,seed_projections_orthonormal=True,all250updates_accounted=True,all_auxiliary_gradients_nonzero=True,
 rank_at_tol_1e5=ranks,cross_vs_controls=relation,previous_preflight_failure_preserved=True,previous_failure_updates=0,
 original_model_forward=0,backward=0,new_fit_updates=0,Test=False,new79evaluation=False)
save('independent_verification.json',audit);table('metrics_independent.csv',rows);table('internal_changed_cases.csv',cases);save('metrics_independent_full.json',metrics)
save('review_final_1_sources.json',dict(state='PASS',inputs=READ,cached_model_state=p['frozen_state'],new_checkpoint_read=False,remote_raw_hashes='Verified before and after CPU summary; original npy not downloaded',prior_failure='download typo and missing receipt; actual archive matched server machine receipt'))
save('review_final_2_logic.json',dict(state='PASS',decision='NO_GO',reasons=gate['checks'],comparisons=relation,rank_note='6260 nominal each,GLOBAL feweractive;OLD4 theoretical centered mean/cov redundancy remains; empirical rank includes FP32 rounding'))
save('review_final_3_unverified.json',dict(state='PASS',not_claimed=['all768covarianceuseless','fullRiemGCPineffective','noadditionalinformationinPatch','independentgeneralization','causalPCVmechanism','clinicalfeaturecorrelations'],limits=p['limits']))
names={'FROZEN_BASELINE':'冻结两模块基线','GLOBAL':'全局CLS读出','MEANVAR':'CLS＋通道均值和方差','OLD4':'CLS＋旧四类响应统计','CROSS':'CLS＋通道交叉关系','SHUFFLED_CROSS':'CLS＋打乱通道交叉关系'}
md='''# 完整Patch通道交叉关系：固定匹配对照报告

## Material Passport

本轮只读既有正式训练集Patch和小型来源缓存。服务器CPU生成统计，本机CPU拟合5个零初始化诊断头；未运行原EI模型、未提取新特征、未使用GPU、未读取Test；未读取新的79例候选预测。所有新文件独立保存。

## 决策

**NO-GO。通道交叉关系没有超过均值/方差、旧四类响应或打乱关系对照，不进入79例评价，不启动完整RiemGCP，不更换投影维数或延长训练。** 该否决只针对本次固定低维描述和线性读出，不宣称所有通道关系无用。

## 固定设计与信息区别

使用610条记录的完整postnorm Patch：610张CFP、952张OCT，每图1024×768，排除CLS、4个register、INT，来源状态277f569862b5e079fd1a30dd8a56e43e0881f03149339fd3ce5fadc780e6f8dc。完整4.9GB训练Patch在服务器按既有SHA256前后核验，未下载图像或权重。

每模态固定非学习QR投影768→7（seed0/1），所有记录使用同一套投影，不按标签选择通道。均值＋方差组每图14维；交叉关系取7通道的21个非对角协方差，再以固定QR21→14（seed2）压缩；负对照逐通道独立打乱图内1024个位置，再算相同交叉关系。各图先独立统计，OCT再在原候选图间等权平均，两模态拼成28维。旧统计直接复用已核验的原四类中心化响应均值与协方差28维。

所有组共用1536维全局CLS，附加28维，总1564维；Linear1564→4共6260参数，零初始化后加到冻结两模块分数。全局对照28维为零，有效参数6148；旧四类统计有代数冗余。因此相同名义参数不等于所有组有效容量相等；交叉关系与打乱关系是主要容量匹配对照。矩阵平方根、BN、ReLU与学习降维均未引入；本次检验信息入口，不是完整RiemGCP复现。

复用488拟合、122内部留出及原200×8批次顺序，连续4批合并为50×32；seed0，Adam0.001、无权重衰减，0.5倍逆拟合类计数加权CE，各50次更新，合计250。只在第0和50步评价，未选择中间点。标准化只用488条。

## 内部122条结果（百分数）

|组别|正确数|mAP|mAUC|mS2|Macro Precision|Macro Recall|Macro F1|Accuracy|纠错/新增错误|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
'''
for r in rows:
 if r['split']=='internal122':md+='|'+names[r['arm']]+'|'+str(r['correct'])+'/122|'+'|'.join(f'{r[k]:.4f}' for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'])+f"|{r['fixes']}/{r['new_errors']}|\n"
cm=metrics['internal122']['CROSS']['confusion_matrix'];cross=metrics['internal122']['CROSS'];baseline=metrics['internal122']['FROZEN_BASELINE']
md+=f'''
通道关系组相对冻结基线纠正3例、新增3例，净增0；mAP下降{100*(baseline['mAP']-cross['mAP']):.4f}个百分点。四类召回仍为100%、100%、86.2069%、86.2069%，与基线相同；相同混淆矩阵不意味着相同逐样本预测。

交叉关系与打乱关系的逐样本预测差异为{relation['SHUFFLED_CROSS']['prediction_differences']}例；与均值/方差组差异{relation['MEANVAR']['prediction_differences']}例。两者的输出分数并不要求逐值相同，但没有显示交叉关系的额外纠错价值。交叉关系相对打乱关系mAP差仅{100*(cross['mAP']-metrics['internal122']['SHUFFLED_CROSS']['mAP']):.8f}个百分点，不能称为实质收益或显著性。

交叉关系混淆矩阵（行真类，列预测，no_amd/dry/PCV/wet）：

```text
{json.dumps(cm)}
```

全部拟合组为487/488，内部留出仅110或111；拟合性能不能代替额外信息证据。所有样本和类别取舍见per_sample_changes.csv、internal_changed_cases.csv、per_class_metrics.csv，未只保留有利案例。

## 核验与容量限制

打乱通道后，逐通道均值/方差最大浮点差{receipt['shuffle_marginal_max_abs']:.4e}；图内共同位置置换本不会改变协方差，因此没有用这种无效操作作负对照。投影和压缩矩阵正交、原输入只读、952张OCT图到610条记录的统计平均逐值复算通过。所有保存诊断头在CPU无梯度重建610条输出逐值一致；指标与250条更新日志独立核验通过。

拟合特征按tol=1e-5得到的28维辅助数值rank：{json.dumps(ranks)}。旧四类中心化响应具有理论冗余，FP32舍入与标准化会影响数值rank；不能把该rank当作独立疾病因素个数，也不能声称各组有效容量完全一致。通道关系、均值/方差和打乱关系均测得28，但相同rank仍不代表同样的统计学习难度。

## 执行异常如实保留

首次本机解压校验命令手抄哈希多写一位，校验未通过；随后误启动拟合预检，因completed_summary.json未解压而退出。failed_fit.json及原脚本保留，尚未创建头或优化器，更新0次。之后下载服务器机器可读summary_zip_receipt.json，确认实际压缩包与服务器SHA完全相同，再按包内清单核验全部7文件。使用独立的fit_after_download_verification.py继续原封不动的固定拟合逻辑；不改原协议、投影、损失、预算或门槛，250次实际更新仅运行一组。不是数据哈希真实不一致后放宽校验。后续检查点重建和统计复算不训练。

## 能说明什么，不能说明什么

- 事实：该7维投影和14维交叉关系描述，在固定读出协议下没有比破坏共同变化的负对照多纠正样本，也没有超过全局或旧四类统计。
- 合理解释：这些关系可能没有稳定增量，或压缩与线性读出未能利用它；原全局特征亦可能已经包含相关信息。
- 不能判断：完整768维协方差或其他学习表征是否有用；不能认定疾病病灶共现是已证实瓶颈，不能把失败归因到唯一的采样、维度或优化根因。
- 边界：上游见过610条，122只对新头留出，不是全链OOF；dry只有4条内部记录，患者身份独立性UNKNOWN。79例此前反复开发。本轮不声称泛化、显著性、临床价值或独立创新成立。

**停止决定**：保留原两模块基线，结束本套通道关系读出。没有依据继续直接移植完整RiemGCP或增加新注意力来追逐结果。后续需用户新指令，本轮不自动启动其他方案。
'''
now=datetime.now(timezone(timedelta(hours=8))).isoformat();md+=f'\n完成时间：{now}。服务器CPU统计耗时{receipt["elapsed_seconds"]:.4f}秒，5组CPU拟合与检查共{done["elapsed_seconds"]:.4f}秒；GPU使用0，服务器保持开启。\n'
with (H/'Patch通道关系匹配对照审计报告.md').open('x',encoding='utf-8') as f:f.write(md)
save('final_status.json',dict(state='COMPLETED_NO_GO',completed=now,independent_verification='PASS',decision='STOP_NO79_NO_NEW_MODULE',original_model_forward=0,original_model_updates=0,GPU_used=False,head_updates=250,preflight_failed_updates=0,Test=False,new79evaluation=False,keep_server_on=True,elapsed_audit_seconds=time.monotonic()-T))
assert all(sha(Path(n))==w for n,w in READ.items())
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:f.write('\n'.join(f'{sha(v)}  {v.name}' for v in sorted(H.iterdir()) if v.is_file() and v.name!='SHA256SUMS.txt' and v.suffix!='.zip')+'\n'+'\n'.join(f'{w}  INPUT:{n}' for n,w in READ.items())+'\n')
print(json.dumps(audit,ensure_ascii=False))
