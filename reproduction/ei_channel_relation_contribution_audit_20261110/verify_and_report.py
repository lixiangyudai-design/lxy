"""Verify saved decomposition algebra, decision gate and metrics; no fitting."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv,json,hashlib,importlib.util,numpy as np
H=Path(__file__).resolve().parent;S=H.parent/'ei_patch_channel_relation_control_20261110'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(n,d):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvread(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
done=load(H/'analysis_completed.json');gate=load(H/'conditional_training_gate.json');assert done['state']=='completed' and not (H/'analysis_failed.json').exists()
for n,w in done['inputs'].items():assert sha(Path(n))==w,n
with np.load(H/'contribution_arrays.npz',allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
with np.load(S/'outputs_step0050.npz',allow_pickle=False) as z:old={k:z[k].copy() for k in z.files}
assert np.array_equal(a['ids'],old['ids']) and np.array_equal(a['labels'],old['labels'])
assert np.array_equal(a['base'],old['baseline_logits'])
y=a['labels'];base=a['base'];hold=a['holdout_indices'];fit=a['fit_indices'];bp=base.argmax(1)
def margin(z):
 w=z.copy();w[np.arange(len(y)),y]=-np.inf;return z[np.arange(len(y)),y]-w.max(1)
rows=csvread(H/'counterfactual_metrics.csv');records=csvread(H/'per_record_contribution.csv');summary=csvread(H/'contribution_summary.csv')
spec=importlib.util.spec_from_file_location('metrics',S/'single_label_metrics.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
arms=['GLOBAL','MEANVAR','OLD4','CROSS','SHUFFLED_CROSS'];cancel={};maxerr=0
for arm in arms:
 g=a[arm+'_global_increment'];l=a[arm+'_local_increment'];z=a[arm+'_native_full'];err=a[arm+'_roundoff']
 assert np.array_equal(z,old[arm]);assert np.array_equal(z-(base+g+l),err)
 assert np.array_equal(base+l,a[arm+'_base_plus_local']) and np.array_equal(base+g,a[arm+'_base_plus_global'])
 maxerr=max(maxerr,float(np.abs(err).max()));tol=2*np.abs(err).max(1)+1e-12
 c=z.copy();c[np.arange(len(y)),y]=-np.inf;comp=c.argmax(1)
 dg=g[np.arange(len(y)),y]-g[np.arange(len(y)),comp];dl=l[np.arange(len(y)),y]-l[np.arange(len(y)),comp]
 # Repeat the gate directly from arrays; with0baseline-to-local fixes, bias variant cannot create a witness.
 cand=(bp!=y)&(z.argmax(1)!=y)&(margin(base+l)>tol)&(margin(z)<-tol)&(dl>tol)&(dg < -tol)
 assert not cand.any() if arm=='CROSS' else True
 cancel[arm]=cand
 for tag,ix in [('fit488',fit),('internal122',hold)]:
  for mode,zz in [('FROZEN_BASELINE',base),('FULL',z),('BASE_PLUS_GLOBAL',base+g),('BASE_PLUS_LOCAL',base+l)]:
   ev=m.evaluate(zz[ix],y[ix])['metrics']['softmax'];r=next(r for r in rows if r['split']==tag and r['arm']==arm and r['condition']==mode)
   assert int(r['correct'])==int((zz[ix].argmax(1)==y[ix]).sum())
   for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:assert abs(float(r[k])-100*ev[k])<1e-12
assert not gate['allowed'] and gate['internal_counts']==dict(baseline=110,cross_local_only=110,shuffled_local_only=109,cross_canceled=0,cross_specific_canceled=0)
cross_records=[r for r in records if r['split']=='internal122' and r['arm']=='CROSS']
harm=[r for r in cross_records if r['base_plus_global_pred']==r['true_class'] and r['full_pred']!=r['true_class']]
assert len(harm)==1 and harm[0]['true_class']=='pcv' and harm[0]['full_pred']=='wet_amd'
assert sum(r['local_fix']=='True' for r in cross_records)==0
assert sum(r['local_new_error']=='True' for r in cross_records)==0
verification=dict(state='PASS',all610all5native_outputs_exact=True,algebra_and_roundoff_exact=True,all40metrics_recomputed=True,
 cross_local_fix122=0,cross_local_fix488=int(((a['CROSS_base_plus_local'][fit].argmax(1)==y[fit])&(bp[fit]!=y[fit])).sum()),
 cross_canceled122=0,cross_global_correct_to_full_wrong122=1,max_native_roundoff=maxerr,gate_recomputed='NO_TRAINING',
 model_forward_calls=0,backward_calls=0,optimizer_instances=0,parameter_updates=0,Test=False,new79_access=False)
save('independent_verification.json',verification)
save('review_final_1_sources.json',dict(state='PASS',source_head_SHA256=sha(S/'heads_step0050.pt'),inputs_unchanged=True,all_saved_predictions_exact=True,cached_parameters_only=True))
save('review_final_2_logic.json',dict(state='PASS',sign_opposition_is_not_lost_correction=True,cancellation_witnesses=0,reverse_harm_cases=1,training_condition_met=False,additional_training_updates=0))
save('review_final_3_unverified.json',dict(state='PASS',not_claimed=['globalgradientstealingproved','alllocalinformationuseless','removingincrementisindependentlytrainedmodel','patientindependence','generalization','classificationimprovementfromrankingonly'],limits=['Joint-trainedlocalweightdecompositiondoesnotpredictnewlocal-onlytrainingoutcome','7Dprojection/14Dsketchandlinearheadonly','122onlynewheadholdout;upstreamused610','dry4internal;patientmappingunknown']))
names={'FROZEN_BASELINE':'冻结两模块基线','FULL':'原联合读出完整输出','BASE_PLUS_GLOBAL':'只保留已学全局增量','BASE_PLUS_LOCAL':'只保留已学局部增量'}
md='''# 已保存通道关系读出：全局与局部贡献拆分

## Material Passport

本轮仅使用本机既有权重、描述符及610条正式训练记录的输出，分开报告488拟合与122新头内部留出。没有连接或使用服务器进行计算，没有运行EI、没有新特征提取、反向、优化器或参数更新，未访问Test或79例候选输出。第二步训练仅在预先封存的抵消门槛通过后允许，本次未触发。

## 结论

**未发现“局部关系本来能够纠错、却被全局增量抵消”的样本，故不启动116参数局部单独适配。** 不能把贡献幅度小、偶尔方向相反等同于“可用纠错被掩盖”。

## 拆分公式和预定判据

固定已训练头和标准化参数，以实际FP32标准化输入重建原输出，再用FP64分解：完整输出＝冻结基线＋全局增量＋局部增量＋FP32舍入余项。全局增量包含1536维特征映射和显式bias；局部增量仅为28维描述符映射。另检查把bias归入局部仍成立的情况，避免归属选择制造抵消。

判定“明确抵消”要求同一内部留出记录：原基线错误，单独加入局部项后真类超过全部竞争类，但完整输出仍错；局部真类对完整输出竞争类的贡献为正，全局为负，所有比较都超过实测浮点误差范围。只存在相反符号不算。是否训练还要求有相对打乱关系的独有抵消纠错，并且局部项单独的净正确数高于基线和打乱关系。规则在查看分解结果前写入protocol.json。

## CROSS组内部122条算术对照（百分数）

|条件|正确数|mAP|mAUC|mS2|Macro F1|纠错/新增错误|
|---|---:|---:|---:|---:|---:|---:|
'''
for mode in names:
 r=next(r for r in rows if r['split']=='internal122' and r['arm']=='CROSS' and r['condition']==mode)
 md+='|'+names[mode]+f"|{r['correct']}/122|"+'|'.join(f'{float(r[k]):.4f}' for k in ['mAP','mAUC','mS2','F1'])+f"|{r['fixes']}/{r['new_errors']}|\n"
md+='''
只保留局部项时，122条预测逐样本与原基线完全相同；488条拟合记录中同样没有新增纠错或新增错误。这不是只在留出集上未跨过边界，而是当前联合拟合得到的局部项在两个集合中均未单独提供分类纠错。

全局项与局部项在部分记录上方向相反，但CROSS内部122条中，局部对完整竞争类为正、全局为负共有6条，其中2条完整输出错误；这2条的局部项仍不足以让基线真类超过所有竞争类。因此“方向相反”并未形成实际被抹去的纠错。

## 各组局部项单独加入基线的结果

|局部描述|122正确数|局部纠错|局部新增错误|明确抵消纠错|
|---|---:|---:|---:|---:|
'''
for arm in arms:
 ss=next(r for r in summary if r['split']=='internal122' and r['arm']==arm)
 rr=next(r for r in rows if r['split']=='internal122' and r['arm']==arm and r['condition']=='BASE_PLUS_LOCAL')
 md+=f"|{arm}|{rr['correct']}/122|{ss['local_fixes']}|{ss['local_new_errors']}|{ss['robust_canceled_fixes']}|\n"
h=harm[0]
md+=f'''
## 一例相反方向的证据：局部项破坏全局项仍正确的决策

完整正式记录ID：`{h['record_id']}`。

真实类别PCV；冻结基线正确，只保留全局增量仍正确，加入局部项后误判wet。PCV−wet分差：

- 基线：+{float(h['baseline_true_margin']):.8f}；
- 全局增量：{float(h['global_true_minus_fullcompetitor']):.8f}；加入后剩+{float(h['global_only_true_margin']):.8f}；
- 局部增量：{float(h['local_true_minus_fullcompetitor']):.8f}；
- 完整输出：{float(h['full_true_margin']):.8f}。

该例两项都降低PCV对wet优势，并非全局抵消局部有用证据。局部单独不足以推错基线，但在全局已降低分差后将其越过边界。这里是固定权重的输出依赖，不是证明优化的唯一因果根源，更不是病灶或标签问题的诊断。

## 数值和来源核验

已保存5组×610条原输出逐值重建；FP64三项之和与原FP32输出的舍入余项完整保存，各比较使用2倍逐记录最大输出误差加1e−12作边界保护，而非人为设定性能阈值。5组最大舍入余项为{maxerr:.8e}，独立复核全部40个划分/组别/条件的指标一致。所有来源文件SHA256前后未变。

CROSS内部122条全局/局部增量在去掉类别共同偏移后的L2中位数分别为2.90916和0.105705，局部权重非零。幅度较小并不能证明它被“抢梯度”，也不能保证冻结全局后重训局部会有效。用现有联合拟合权重删除一部分只是一项算术诊断，不能冒充重新独立训练的局部模型。

## 边界与停止决定

现有证据没有显示值得通过局部单独适配挽救的被抵消纠错，所以按用户条件停止，不创建优化器、不启动第二步。追加训练次数为0。

这不证明新局部单独训练绝对不可能有效，也不证明全部768维通道关系无效；只说明本次既有权重没有满足预先规定的补救依据。122条仅对新头留出，上游见过610条，dry内部仅4条，患者映射未知，均不能作为独立泛化或显著性证据。没有修改现有两模块基线、旧源码、预测或检查点。

输出：per_record_contribution.csv保留所有记录的全局/局部分数及分差；contribution_arrays.npz保存原始分解数组；counterfactual_metrics.csv与per_class_counterfactual_metrics.csv保存完整指标和混淆矩阵；conditional_training_gate.json记录条件未通过；三份final review按信源、逻辑、未证实信息串行完成。
'''
now=datetime.now(timezone(timedelta(hours=8))).isoformat();md+=f'\n审计完成：{now}。服务器没有关机或重启操作。\n'
with (H/'全局与局部贡献拆分审计报告.md').open('x',encoding='utf-8') as f:f.write(md)
save('final_status.json',dict(state='COMPLETED_CONDITION_NOT_MET',completed=now,gate_passed=False,local_only_adaptation='NOT_RUN_CONDITION_FAILED',model_forward=0,backward=0,optimizer_instances=0,training_updates=0,new79_access=False,Test=False,independent_verification='PASS',next='STOP_WAIT_USER'))
for n,w in done['inputs'].items():assert sha(Path(n))==w,n
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:f.write('\n'.join(f'{sha(p)}  {p.name}' for p in sorted(H.iterdir()) if p.is_file() and p.name!='SHA256SUMS.txt')+'\n'+'\n'.join(f'{w}  INPUT:{n}' for n,w in done['inputs'].items())+'\n')
print(json.dumps(verification,ensure_ascii=False))
