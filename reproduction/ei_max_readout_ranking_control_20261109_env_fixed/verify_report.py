"""Independent CPU verification of the two fixed objective arms and full report."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,hashlib,time,importlib.util
import numpy as np,pandas as pd,torch
H=Path(__file__).resolve().parent;V=H/'verified_download';R=H.parent;T=time.monotonic()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def put(n,s):
 with (H/n).open('x',encoding='utf-8') as f:f.write(s)
def js(n,d):put(n,json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False))
def csv(n,d):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:d.to_csv(f,index=False)
def state(sd):
 h=hashlib.sha256()
 for n,v in sorted(sd.items()):h.update(n.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def softmax(z):
 a=z.astype(float)-z.max(1,keepdims=True);p=np.exp(a);return p/p.sum(1,keepdims=True)
def losses(z,y,w):
 a=z.astype(float);lp=a-np.logaddexp.reduce(a,axis=1)[:,None];per=-lp[np.arange(len(y)),y];terms=[]
 for c in range(4):
  p=lp[y==c,c];n=lp[y!=c,c]
  if len(p) and len(n):terms.append(float(np.logaddexp(0,n[None,:]-p[:,None]).mean()))
 return dict(CE=float(per.mean()),classweighted_CE=float(np.sum(w[y]*per)/w[y].sum()),ranking_loss=float(np.mean(terms)))
def main():
 manifest=read(V/'download_manifest.json')
 for n,meta in manifest.items():assert (V/n).stat().st_size==meta['bytes'] and sha(V/n)==meta['sha256'],n
 completed=read(V/'completed.json');pc=read(V/'post_run_process_check.json');assert completed['state']=='completed' and completed['updates']=={'CE':200,'CE_RANK':200} and completed['inputs_unchanged'] and completed['CE_historical_reproduction_exact']
 assert read(V/'pipeline_exit.json')['exit_code']==0 and pc['training_process_exited'] and pc['failed_absent'] and pc['exit_code']==0
 assert completed['parameters_each']==6152 and completed['no79'] and completed['no_Test'] and not completed['original_EI_loaded']
 for n,w in read(H/'payload_SHA256.json').items():assert sha(H/n)==w,n
 old=R/'ei_dsmil_factor_controls_20261109/verified_download/UNIFORM_checkpoint0200.pt';assert sha(old)==read(H/'reference_pins.json')['ei_dsmil_factor_controls_20261109/UNIFORM_checkpoint0200.pt']
 hist=torch.load(old,map_location='cpu',weights_only=True)['state_dict'];checkpoints={}
 for arm in ['CE','CE_RANK']:
  r=read(V/(arm+'_completed.json'));p=V/r['checkpoint'];assert sha(p)==r['sha256'];b=torch.load(p,map_location='cpu',weights_only=True);sd=b['state_dict'];assert len(sd)==4 and sum(v.numel() for v in sd.values())==6152 and b['step']==200
  assert all(tuple(sd[f'branches.{i}.weight'].shape)==(4,768) and tuple(sd[f'branches.{i}.bias'].shape)==(4,) for i in range(2))
  assert all(torch.isfinite(v).all() for v in sd.values()) and state(sd)==b['final_sha256']==r['final_sha256']
  assert b['initial_sha256']==completed['initial_sha256'];checkpoints[arm]=sd
  if arm=='CE':assert all(torch.equal(sd[f'branches.{i}.{k}'],hist[f'branches.{i}.instance.fc.0.{k}']) for i in range(2) for k in ['weight','bias'])
 assert any(not torch.equal(checkpoints['CE'][n],checkpoints['CE_RANK'][n]) for n in checkpoints['CE'])
 # Verify preserved zero-update environment failure; it did not consume any training step.
 faildir=R/'ei_max_readout_ranking_control_20261109/failed_attempt_download';failure=torch.load(faildir/'failure_state.pt',map_location='cpu',weights_only=True)
 assert all(torch.count_nonzero(v)==0 for v in failure['state_dict'].values()) and len(pd.read_csv(faildir/'training_loss.csv'))==0
 assert sha(H/'train_once.py')==sha(R/'ei_max_readout_ranking_control_20261109/train_once.py') and sha(H/'max_readout.py')==sha(R/'ei_max_readout_ranking_control_20261109/max_readout.py')
 spec=importlib.util.spec_from_file_location('unified',H/'single_label_metrics.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 split=read(H/'split_locked.json');w=(1/np.array(split['fit_class_counts'],dtype=np.float32)).astype(float)
 Z={};IDS={};Y={};allmetrics={};records=[];classrows=[];cases=[]
 for part in ['internal','fit']:
  for arm in ['BASE','CE','CE_RANK']:
   filename='BASE_'+part+'.npz' if arm=='BASE' else arm+('_step0200.npz' if part=='internal' else '_fit_step0200.npz')
   with np.load(V/filename,allow_pickle=False) as z:ids=z['ids'];y=z['labels'];logits=z['logits']
   idx=split['holdout_indices'] if part=='internal' else split['fit_indices'];expected_ids=split['holdout_ids'] if part=='internal' else split['fit_ids'];assert ids.tolist()==expected_ids and len(set(ids))==len(ids)
   if part in IDS:assert np.array_equal(IDS[part],ids) and np.array_equal(Y[part],y)
   else:IDS[part]=ids;Y[part]=y
   Z[part,arm]=logits;rr=m.evaluate(logits,y)['metrics']['softmax'];ll=losses(logits,y,w);allmetrics[part,arm]=dict(rr,**ll)
   if arm!='BASE':
    reported=read(V/(filename[:-4]+'.json'))
    for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy','CE','classweighted_CE','ranking_loss']:assert abs(allmetrics[part,arm][k]-reported[k])<1e-11,(part,arm,k)
    assert rr['confusion_matrix']==reported['confusion_matrix']
   pred=logits.argmax(1);base=Z[part,'BASE'].argmax(1);ce=Z.get((part,'CE'),Z[part,'BASE']).argmax(1)
   records.append(dict(split=part,arm=arm,N=len(y),correct=int((pred==y).sum()),**{k:100*rr[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},**ll,fixed_vs_base=int(((base!=y)&(pred==y)).sum()),new_vs_base=int(((base==y)&(pred!=y)).sum()),fixed_vs_CE=None if arm=='BASE' else int(((ce!=y)&(pred==y)).sum()),new_vs_CE=None if arm=='BASE' else int(((ce==y)&(pred!=y)).sum())))
   for c,cl in enumerate(m.CLASS_NAMES):classrows.append(dict(split=part,arm=arm,Class=cl,N=int((y==c).sum()),correct=int(((y==c)&(pred==y)).sum()),AP=100*rr['class_AP'][c],AUC=100*rr['class_AUC'][c],Precision=100*rr['class_precision'][c],Recall=100*rr['recall'][c],F1=100*rr['class_F1'][c],confusion_row=json.dumps(rr['confusion_matrix'][c])))
  for arm in ['CE','CE_RANK']:
   with np.load(V/(arm+'_step0000.npz'),allow_pickle=False) as z:assert np.array_equal(z['logits'],Z['internal','BASE']) and np.array_equal(z['ids'],IDS['internal'])
  y=Y[part];p0=Z[part,'BASE'].argmax(1);pce=Z[part,'CE'].argmax(1);pr=Z[part,'CE_RANK'].argmax(1);probs={a:softmax(Z[part,a]) for a in ['BASE','CE','CE_RANK']}
  for i,rid in enumerate(IDS[part]):
   row=dict(split=part,id=str(rid),label=int(y[i]),class_name=m.CLASS_NAMES[y[i]],BASE_prediction=int(p0[i]),CE_prediction=int(pce[i]),CE_RANK_prediction=int(pr[i]),original_CE_fix=bool(p0[i]!=y[i] and pce[i]==y[i]),old_CE_error=bool(pce[i]!=y[i]),rank_fixed_CE=bool(pce[i]!=y[i] and pr[i]==y[i]),rank_new_error_vs_CE=bool(pce[i]==y[i] and pr[i]!=y[i]),rank_still_wrong=bool(pr[i]!=y[i]))
   for a in ['BASE','CE','CE_RANK']:
    z=Z[part,a];other=z[i].copy();other[y[i]]=-np.inf;row[a+'_true_vs_other_margin']=float(z[i,y[i]]-other.max())
    for c,cl in enumerate(m.CLASS_NAMES):row[a+'_probability_'+cl]=float(probs[a][i,c]);row[a+'_logit_'+cl]=float(z[i,c])
   cases.append(row)
 rows=pd.DataFrame(records);cs=pd.DataFrame(cases);cr=pd.DataFrame(classrows)
 assert np.array_equal(Z['internal','CE'],np.load(R/'ei_patch_full_stream_objective_audit_20261109/MAX_FULL.npz',allow_pickle=False)['logits'])
 log=pd.read_csv(V/'training_loss.csv');assert log.groupby('arm').size().to_dict()=={'CE':200,'CE_RANK':200} and np.isfinite(log[['loss','half_CE','half_rank']]).all().all()
 for arm,g in log.groupby('arm'):
  assert g['step'].tolist()==list(range(1,201));assert np.allclose(g['loss'],g['half_CE']+(0 if arm=='CE' else .1*g['half_rank']),rtol=1e-6,atol=1e-8)
 grads=pd.read_csv(V/'first_step_gradients.csv');assert len(grads)==2 and np.isfinite(grads[['half_CE_grad_norm','half_rank_grad_norm','cosine','weighted_rank_vs_CE_norm_ratio']]).all().all()
 coverage=pd.read_csv(V/'training_pair_coverage.csv');assert len(coverage)==400
 for c in range(4):assert np.array_equal(coverage[coverage['arm']=='CE'][f'class{c}_n'].values,coverage[coverage['arm']=='CE_RANK'][f'class{c}_n'].values)
 csv('comparison_metrics.csv',rows);csv('per_class_metrics.csv',cr);csv('per_sample_changes.csv',cs)
 oldcases=cs[(cs['split']=='internal')&(cs['original_CE_fix']|cs['old_CE_error'])];csv('old_six_fixes_and_six_errors.csv',oldcases)
 changed=cs[(cs['split']=='internal')&(cs['CE_prediction']!=cs['CE_RANK_prediction'])];csv('internal_changed_cases.csv',changed)
 csv('fit_changed_cases.csv',cs[(cs['split']=='fit')&(cs['CE_prediction']!=cs['CE_RANK_prediction'])])
 internal=rows[rows['split']=='internal'].set_index('arm');fit=rows[rows['split']=='fit'].set_index('arm');d={k:float(internal.loc['CE_RANK',k]-internal.loc['CE',k]) for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy','CE','ranking_loss']}
 elapsed=completed['elapsed_seconds'];finish=datetime.fromtimestamp(completed['completed_unix'],timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
 summary=dict(internal_delta_rank_vs_CE=d,internal_correct={a:int(internal.loc[a,'correct']) for a in internal.index},fit_correct={a:int(fit.loc[a,'correct']) for a in fit.index},ranking_objective_improved_on_full_fit=bool(fit.loc['CE_RANK','ranking_loss']<fit.loc['CE','ranking_loss']),ranking_objective_improved_on_internal=bool(internal.loc['CE_RANK','ranking_loss']<internal.loc['CE','ranking_loss']),internal_changed_records=len(changed),new_error_vs_CE=int(changed['rank_new_error_vs_CE'].sum()),only_changed_ids=changed['id'].tolist())
 js('independent_verification.json',dict(state='passed',download_files=len(manifest),all_download_hashes_match=True,CE_checkpoint_parameters_equal_historical=True,CE_logits_exactly_reproduce116=True,zero_update_failure_preserved=True,all6152_shapes_finite_state_hashes_verified=True,all_metrics_and_losses_recomputed=True,all_initial_logits_exact_baseline=True,original_inputs_unchanged=True,only_two_200update_arms=True,initials_same=True))
 js('review_1_sources.json',dict(state='passed',evidence='27 output SHA records checked; CE historical four tensors and122 logits exact; raw cache/source pins before-after unchanged; failure0updates verified; source training/loss unmodified across environment-only relaunch'))
 js('review_2_logic.json',dict(state='passed',evidence='Added rank objective is only factor; full-fit and internal rank loss both worse, so not a successful ranking repair; one extra correct internal case with no extra visual input supports that case being learnable under changed readout, not all-error optimization causality',warning='Batch ranking surrogate is not exact AP; first-batch positive cosine not proof all-step conflict absent; mini-batch logs cannot prove convergence'))
 js('review_3_unverified.json',dict(state='passed',evidence='No independent generalization or innovation claim; no79/Test;122 repeated; upstream trained610; dry15fit/4internal; lambda0.1 engineering fixed not optimal; no extension, alternate seeds, tuning or next module'))
 table='\n'.join(f"| {a} | {int(internal.loc[a,'correct'])}/122 | {internal.loc[a,'mAP']:.4f} | {internal.loc[a,'mAUC']:.4f} | {internal.loc[a,'mS2']:.4f} | {internal.loc[a,'F1']:.4f} |" for a in ['BASE','CE','CE_RANK'])
 fit_table='\n'.join(f"| {a} | {int(fit.loc[a,'correct'])}/488 | {fit.loc[a,'mAP']:.4f} | {fit.loc[a,'CE']:.6f} | {fit.loc[a,'ranking_loss']:.6f} |" for a in ['BASE','CE','CE_RANK'])
 class_table='\n'.join(f"| {r.arm} | {r.Class} | {int(r.correct)}/{int(r.N)} | {r.AP:.4f} | {r.Recall:.4f} |" for _,r in cr[(cr['split']=='internal')&(cr['arm']!='BASE')].iterrows())
 only=changed.iloc[0];assert len(changed)==1 and only['rank_fixed_CE'] and '5700-l' in only['id']
 text=f'''# 固定最大值Patch读出：交叉熵与排序监督受控验证

## 结论

只改变读出学习目标后，122例内部开发集正确数116→117，新增纠正1例wet、没有新增错误；但mAP96.8052%→96.3155%，mAUC及全局排序损失也变差。**本轮没有修复排序问题，不能因多对1例就把排序监督版本作为更优模型。**

这至少说明该新增纠错病例不必增加视觉特征也可以被改对；不能据此断言其余5例都有足够判别信息，或所有错误均是优化问题。反过来，本轮排序未改善也不能证明特征不存在判别信息。

## 1. 实验与唯一变化

原EI、INT、MSRA、第二模块、Patch缓存、原路由及z0均保持不变，原大模型未加载。每模态仅Linear768→4，再逐图按类取最大值，OCT对候选图像的输出求原算术平均；两模态仍按冻结原路由组合，最终z=z0+delta_max。可训练参数6,152，四个张量，无新增参数、模块或分类器。

两个组均从零读出初始化开始，seed0、原488/122划分、完全相同200个batch8、Adam lr0.001 wd0；不从历史best续训。CE=0.5×原类别平衡CE；CE_RANK=0.5×(原类别平衡CE+0.1×排序项)。训练样本权重为原拟合集计数[124,15,115,234]的倒数。

排序项在每个训练批次中，对四类分别取该类正例和其他类负例的logSoftmax分数，计算所有正负差的softplus，再对符合条件的类别等权平均。它不针对PCV/wet或已知6例制定规则，不用留出标签拟合阈值。0.1为正式运行前固定的工程值，未证明最优、未搜索温度/边界/权重。批次排序损失是可微代理，不是精确AP。

正式评价仅step0与step200，另在终点计算完整488条拟合记录结果，用于区分训练拟合与留出表现；不根据中间留出指标选点。

## 2. 启动错误与完整性

首次启动缺少CUBLAS_WORKSPACE_CONFIG，确定性CuBLAS在第1批梯度检查时停止，实际optimizer更新0次，4个参数张量仍全零，日志无训练更新行。失败日志、状态和0更新权重已保留原目录。新建env_fixed目录，只在启动器补入历史启动器原有的CUBLAS_WORKSPACE_CONFIG=:4096:8与PYTHONDONTWRITEBYTECODE=1；模型、训练源代码、损失、配置和预算均未改，未增加训练更新预算。

环境修正后先跑CE200步。其4个参数张量与历史UNIFORM200的最大值分支逐项完全一致，122例实际完整输出也逐值相同，最大差0，复现116/122；通过后才训练排序组。流水线exit0、实际训练PID1776已退出、无failed文件，两个组各恰好200次更新。所有来源输入SHA前后不变；CPU核验检查点6,152个值的形状、有限性与状态哈希通过。

正式完成时间：北京时间{finish}。总运行{elapsed:.3f}秒，峰值GPU reserved {completed['peak_reserved_bytes']/1024**2:.1f}MiB。服务器保持开启。

## 3. 内部122例：完整结果与取舍

| 条件 | 正确数 | mAP% | mAUC% | mS2% | MacroF1% |
|---|---:|---:|---:|---:|---:|
{table}

排序组相对CE：mAP{d['mAP']:+.6f}个百分点，mAUC{d['mAUC']:+.6f}个百分点，mS2{d['mS2']:+.6f}个百分点，MacroF1{d['F1']:+.6f}个百分点，Accuracy{d['accuracy']:+.6f}个百分点。总体及逐类Precision/Recall/F1、AP/AUC、混淆矩阵均完整保存在CSV，不以改善指标个数选择版本。

| 条件 | 类别 | 正确/支持数 | AP% | Recall% |
|---|---|---:|---:|---:|
{class_table}

唯一预测变化：{only['id']}，真实wet，CE预测PCV、排序组预测wet。真类相对竞争类的logit间隔{only['CE_true_vs_other_margin']:.6f}→{only['CE_RANK_true_vs_other_margin']:.6f}。原有6例纠错全部保留，新增错误0。剩余5例为4例PCV→wet、1例wet→PCV。

PCV召回仍为25/29、wet56/58→57/58；但PCV与wet的AP均下降。不能说排序目标达成，也不能仅因总正确数提高就把这个版本取代CE。

## 4. 完整训练拟合集：是否学得更好

| 条件 | 正确数 | mAP% | 未加权CE | 完整集合排序代理损失 |
|---|---:|---:|---:|---:|
{fit_table}

增加排序项后，拟合正确数474→469，拟合集全局排序损失{fit.loc['CE','ranking_loss']:.8f}→{fit.loc['CE_RANK','ranking_loss']:.8f}，留出全局排序损失{internal.loc['CE','ranking_loss']:.8f}→{internal.loc['CE_RANK','ranking_loss']:.8f}，二者均未改善。未加权CE也变差。因此不能声称新增排序监督已经有效修复训练排序，也不符合“只在训练改善、留出恶化”的简单解释；不能据此排除其他过拟合现象。

每步训练使用原固定批次，批间样本不同，首末批损失不能当作同一全局目标的收敛曲线。200步是预算，不证明已充分收敛。此结果也不能排除其他优化设置，但本轮不扫描或延长预算。

## 5. 梯度是否冲突

首个固定训练批次CE与未加权排序分量的梯度余弦为{float(grads.iloc[0]['cosine']):.6f}，加入0.1权重后排序梯度范数约为CE的{100*float(grads.iloc[0]['weighted_rank_vs_CE_norm_ratio']):.4f}%。因此该批初始梯度没有明显方向冲突；这只是一批的初始测量，不能宣称全程无冲突、排序权重过小或过大就是退化根因。

## 6. 回答信息不足还是优化问题

直接观察：相同冻结表征，仅修改监督目标，5700-l可由错变对，说明至少这例的正确决策可由已有特征与当前小读出获得。对其余5例，没有得到缺少信息或优化不足的可靠二选一结论。训练排序本身未改善，不能用此次失败证明其余病例特征没有判别信息。

合理解释：当前读出对训练目标和参数路径敏感；分类边界纠错与跨样本排序不等价。排序代理、短程预算、训练支持及原有表征都可能影响结果，但此次单组固定设置不能分别归因。

未证实：该单例收益能稳定复现；排序项可以稳定保护PCV；原损失是全部残留错误的根因；新视觉模块一定必要或一定无用；临床病灶机制及新颖性。

## 7. 决策与边界

结论：**本组排序修复目标未达成，不自动保留为更优候选；停止，不追加权重、步数、种子或新模块。** CE116与排序117均如实保留，后续不能只引用较高正确数而隐去mAP退化。

610记录的上游模型已见过全部训练记录，488/122只是读出阶段分离，不能称整链路OOF；122已反复开发，dry仅15条拟合、4条留出，患者身份未知。没有访问79例或Test，没有独立泛化、统计显著或临床有效结论。

当前最小可信结论是“已有特征可以支持至少一例额外纠错，但本次排序监督未解决排序退化”。不把无改善解释成特征信息必然缺失。
'''
 put('固定特征读出优化受控实验报告.md',text)
 js('outcome_status.json',dict(state='completed',decision='STOP_RANKING_REPAIR_NOT_ACHIEVED',summary=summary,completed_bjt=finish,training_updates_each=200,first_attempt_updates=0,server_kept_on=True,no_next_experiment=True))
 js('execution_log.json',dict(state='completed',local_verification_command='D:/python/python.exe verify_report.py',formal_server_command='/root/autodl-tmp/ei_reproduction_20261017/venv/bin/python run_once.py',formal_exit_code=0,process_exited=True,first_attempt='CUBLAS startup failure before optimizer updates, preserved',fixed_environment_only=True,run_seconds=elapsed,verification_seconds=time.monotonic()-T,files_verified=manifest,old_inputs_unchanged=True,no79=True,no_Test=True,no_extension=True,no_shutdown=True))
 put('RESULT_SHA256SUMS.txt','\n'.join(sha(p)+'  '+str(p.relative_to(H)) for p in sorted(H.rglob('*')) if p.is_file() and p.name!='RESULT_SHA256SUMS.txt' and '__pycache__' not in p.parts)+'\n')
 print(json.dumps(dict(state='verified',summary=summary,changed_record=only['id'],complete_bjt=finish),ensure_ascii=False))
if __name__=='__main__':main()
