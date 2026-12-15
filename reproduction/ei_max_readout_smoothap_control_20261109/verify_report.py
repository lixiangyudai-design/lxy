"""Independent CPU metric/loss verification and matched-protocol interpretation."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,hashlib,time,importlib.util
import numpy as np,pandas as pd,torch
H=Path(__file__).resolve().parent;V=H/'verified_download';R=H.parent;START=time.monotonic()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(n,s):
 with (H/n).open('x',encoding='utf-8') as f:f.write(s)
def js(n,x):write(n,json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
def csv(n,d):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:d.to_csv(f,index=False)
def state(sd):
 h=hashlib.sha256()
 for n,v in sorted(sd.items()):h.update(n.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def softmax(z):
 x=z.astype(float)-z.max(1,keepdims=True);p=np.exp(x);return p/p.sum(1,keepdims=True)
def numpy_losses(z,y,w):
 z=z.astype(float);lp=z-np.logaddexp.reduce(z,axis=1)[:,None];p=np.exp(lp);terms=[];pair=[];yy=-lp[np.arange(len(y)),y]
 for c in range(4):
  pos=np.where(y==c)[0]
  if not len(pos) or len(pos)==len(y):continue
  d=(p[:,c][None,:]-p[pos,c,None])/.01;g=np.exp(-np.logaddexp(0,-d));g[np.arange(len(pos)),pos]=0
  rp=1+g[:,y==c].sum(1);ra=1+g.sum(1);terms.append(float((rp/ra).mean()))
  pair.append(float(np.logaddexp(0,lp[y!=c,c][None,:]-lp[y==c,c][:,None]).mean()))
 return dict(CE=float(yy.mean()),classweighted_CE=float(np.sum(w[y]*yy)/w[y].sum()),pairwise_loss=float(np.mean(pair)),smooth_AP_loss=1-float(np.mean(terms)))
def main():
 manifest=read(V/'download_manifest.json')
 for n,v in manifest.items():assert (V/n).stat().st_size==v['bytes'] and sha(V/n)==v['sha256'],n
 c=read(V/'completed.json');pc=read(V/'post_run_process_check.json');assert c['state']=='completed' and c['updates']=={'CE32':50,'CE_SAP32':50} and c['presentations_each']==1600 and c['inputs_unchanged']
 assert c['parameters_each']==6152 and not c['original_EI_loaded'] and c['no79'] and c['no_Test'] and read(V/'pipeline_exit.json')['exit_code']==0 and pc['training_process_exited'] and pc['failed_absent']
 for n,v in read(H/'payload_SHA256.json').items():assert sha(H/n)==v,n
 assert sha(H/'max_readout.py')==sha(R/'ei_max_readout_ranking_control_20261109_env_fixed/max_readout.py')
 split=read(H/'split_locked.json');old=read(H/'fixed_batch_schedule.json')['batches'];merged=read(V/'merged_schedule.json')['batches'];assert len(merged)==50 and all(len(b)==32 for b in merged) and sum(merged,[])==sum(old,[]) and len(sum(merged,[]))==1600
 for arm in ['CE32','CE_SAP32']:
  rec=read(V/(arm+'_completed.json'));assert rec['updates']==50 and rec['presentations']==1600
  p=V/rec['checkpoint'];assert sha(p)==rec['sha256'];b=torch.load(p,map_location='cpu',weights_only=True);sd=b['state_dict'];assert len(sd)==4 and sum(v.numel() for v in sd.values())==6152
  assert all(tuple(sd[f'branches.{i}.weight'].shape)==(4,768) and tuple(sd[f'branches.{i}.bias'].shape)==(4,) for i in range(2)) and all(torch.isfinite(v).all() for v in sd.values())
  assert state(sd)==rec['final_sha256']==c['final_state_sha256'][arm] and b['initial_sha256']==c['initial_sha256']
 spec=importlib.util.spec_from_file_location('metric',H/'single_label_metrics.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 weights=(1/np.array(split['fit_class_counts'],dtype=np.float32)).astype(float);Z={};Y={};IDS={};rows=[];classes=[];cases=[];max_loss_error=0
 prior=R/'ei_max_readout_ranking_control_20261109_env_fixed/verified_download';prior_manifest=read(prior/'download_manifest.json')
 for part in ['internal','fit']:
  items=[('BASE',V/('BASE_'+part+'.npz')),('CE32',V/('CE32_step0050.npz' if part=='internal' else 'CE32_fit_step0050.npz')),('CE_SAP32',V/('CE_SAP32_step0050.npz' if part=='internal' else 'CE_SAP32_fit_step0050.npz')),('CE8_200',prior/('CE_step0200.npz' if part=='internal' else 'CE_fit_step0200.npz')),('CE_PAIR8_200',prior/('CE_RANK_step0200.npz' if part=='internal' else 'CE_RANK_fit_step0200.npz'))]
  for arm,p in items:
   if p.parent==prior:assert sha(p)==prior_manifest[p.name]['sha256']
   with np.load(p,allow_pickle=False) as z:ids=z['ids'];y=z['labels'];zz=z['logits']
   expected=split['holdout_ids'] if part=='internal' else split['fit_ids'];assert ids.tolist()==expected and len(set(ids))==len(ids)
   if part in IDS:assert np.array_equal(ids,IDS[part]) and np.array_equal(y,Y[part])
   IDS[part]=ids;Y[part]=y;Z[part,arm]=zz;metric=m.evaluate(zz,y)['metrics']['softmax'];ll=numpy_losses(zz,y,weights)
   if arm in ['CE32','CE_SAP32']:
    reported=read(V/(p.stem+'.json'))
    for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:assert abs(metric[k]-reported[k])<1e-12
    for k,v in ll.items():max_loss_error=max(max_loss_error,abs(v-reported[k]));assert abs(v-reported[k])<1e-10,(arm,part,k)
    assert metric['confusion_matrix']==reported['confusion_matrix']
   pred=zz.argmax(1);base=Z[part,'BASE'].argmax(1)
   rows.append(dict(split=part,arm=arm,matched_primary=arm in ['CE32','CE_SAP32'],updates=None if arm=='BASE' else 50 if arm in ['CE32','CE_SAP32'] else 200,batch_size=None if arm=='BASE' else 32 if arm in ['CE32','CE_SAP32'] else 8,presentations=None if arm=='BASE' else 1600,N=len(y),correct=int((pred==y).sum()),**{k:100*metric[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},**ll,fixed_vs_base=int(((base!=y)&(pred==y)).sum()),new_vs_base=int(((base==y)&(pred!=y)).sum())))
   for k,name in enumerate(m.CLASS_NAMES):classes.append(dict(split=part,arm=arm,Class=name,N=int((y==k).sum()),correct=int(((y==k)&(pred==y)).sum()),AP=100*metric['class_AP'][k],AUC=100*metric['class_AUC'][k],Precision=100*metric['class_precision'][k],Recall=100*metric['recall'][k],F1=100*metric['class_F1'][k],confusion_row=json.dumps(metric['confusion_matrix'][k])))
  for arm in ['CE32','CE_SAP32']:
   with np.load(V/(arm+'_step0000.npz'),allow_pickle=False) as z:assert np.array_equal(z['ids'],IDS['internal']) and np.array_equal(z['logits'],Z['internal','BASE'])
  y=Y[part];pred={a:Z[part,a].argmax(1) for a,_ in items};probs={a:softmax(Z[part,a]) for a,_ in items}
  for i,rid in enumerate(IDS[part]):
   row=dict(split=part,id=str(rid),label=int(y[i]),class_name=m.CLASS_NAMES[y[i]],AP_fixed_CE32=bool(pred['CE32'][i]!=y[i] and pred['CE_SAP32'][i]==y[i]),AP_new_error_vs_CE32=bool(pred['CE32'][i]==y[i] and pred['CE_SAP32'][i]!=y[i]),CE32_fixed_old_CE8=bool(pred['CE8_200'][i]!=y[i] and pred['CE32'][i]==y[i]),CE32_new_error_vs_old_CE8=bool(pred['CE8_200'][i]==y[i] and pred['CE32'][i]!=y[i]))
   for a in pred:
    row[a+'_prediction']=int(pred[a][i]);row[a+'_correct']=bool(pred[a][i]==y[i]);zz=Z[part,a];other=zz[i].copy();other[y[i]]=-np.inf;row[a+'_true_vs_other_margin']=float(zz[i,y[i]]-other.max())
    for k,cl in enumerate(m.CLASS_NAMES):row[a+'_probability_'+cl]=float(probs[a][i,k])
   cases.append(row)
 df=pd.DataFrame(rows);cc=pd.DataFrame(classes);samples=pd.DataFrame(cases);internal=df[df['split']=='internal'].set_index('arm');fit=df[df['split']=='fit'].set_index('arm')
 losslog=pd.read_csv(V/'training_loss.csv');assert losslog.groupby('arm').size().to_dict()=={'CE32':50,'CE_SAP32':50}
 for arm,g in losslog.groupby('arm'):
  assert g['step'].tolist()==list(range(1,51)) and np.isfinite(g[['loss','half_CE','half_SAP']]).all().all()
  assert np.allclose(g['loss'],g['half_CE']+(0 if arm=='CE32' else .1*g['half_SAP']),atol=1e-8,rtol=1e-6)
 cover=pd.read_csv(V/'training_coverage.csv');assert len(cover)==100
 for cl in range(4):assert np.array_equal(cover[cover['arm']=='CE32'][f'class{cl}_n'],cover[cover['arm']=='CE_SAP32'][f'class{cl}_n'])
 g=pd.read_csv(V/'first_step_gradients.csv');assert np.isfinite(g[['CE_grad_norm','SAP_grad_norm','cosine','weighted_SAP_vs_CE_norm_ratio']]).all().all()
 csv('comparison_metrics.csv',df);csv('per_class_metrics.csv',cc);csv('per_sample_changes.csv',samples)
 changed=samples[(samples['split']=='internal')&(samples['CE32_prediction']!=samples['CE_SAP32_prediction'])];csv('AP_vs_CE32_changed_cases.csv',changed)
 oldchange=samples[(samples['split']=='internal')&(samples['CE8_200_prediction']!=samples['CE32_prediction'])];csv('CE32_vs_oldCE8_changed_cases.csv',oldchange)
 delta={k:float(internal.loc['CE_SAP32',k]-internal.loc['CE32',k]) for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy','CE','smooth_AP_loss']}
 fit_delta={k:float(fit.loc['CE_SAP32',k]-fit.loc['CE32',k]) for k in ['correct','mAP','CE','smooth_AP_loss']}
 success=bool(fit_delta['smooth_AP_loss']<0 and fit_delta['mAP']>0)
 js('independent_verification.json',dict(state='passed',downloaded_files=len(manifest),all_output_SHA_match=True,inputs_pinned=True,checkpoints_6152_shapes_finite_hash_verified=True,initial_predictions_exact_baseline=True,all_true_metrics_recomputed=True,independent_numpy_SmoothAP_and_loss_max_error=max_loss_error,exact1600_presentations_preserved=True,updates_50_each=True,unmatched_historical_controls_clearly_labeled=True))
 js('review_1_sources.json',dict(state='passed',source='Pinned author paper/code commit and license; independent OVR implementation tested; old MaxReadout unchanged; output SHA and data IDs verified',training='No original EI loading, no79/Test; original checkpoints/caches/source hashes unchanged'))
 js('review_2_logic.json',dict(state='passed',source='Within CE32/SAP32 only loss differs; historicalCE8 has different batching/update count, not AP causal contrast; preserve exact presentation budget',outcome='TrueAP and SmoothAP proxy both fail to improve on full-fit and internal; CE32 benefit cannot be attributed to AP or batch size alone',limits='Not complete pipeline OOF; no proof all remaining errors are optimization failures or information absent'))
 js('review_3_unverified.json',dict(state='passed',source='No statistical significance, independent generalization or novelty claim; tau/weight single fixed choice, no search; dry4internal, dry absent18mergedbatches; ties and duplicate presentation limitations disclosed',decision='Do not extend SmoothAP config or automatically promote CE32; stop after report'))
 finish=datetime.fromtimestamp(c['completed_unix'],timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
 table='\n'.join(f"| {a} | {int(internal.loc[a,'correct'])}/122 | {internal.loc[a,'mAP']:.4f} | {internal.loc[a,'mAUC']:.4f} | {internal.loc[a,'mS2']:.4f} | {internal.loc[a,'F1']:.4f} |" for a in ['BASE','CE8_200','CE_PAIR8_200','CE32','CE_SAP32'])
 fit_table='\n'.join(f"| {a} | {int(fit.loc[a,'correct'])}/488 | {fit.loc[a,'mAP']:.4f} | {fit.loc[a,'smooth_AP_loss']:.8f} | {fit.loc[a,'CE']:.6f} |" for a in ['CE32','CE_SAP32'])
 cltable='\n'.join(f"| {r.arm} | {r.Class} | {int(r.correct)}/{int(r.N)} | {r.AP:.4f} | {r.Recall:.4f} |" for _,r in cc[(cc['split']=='internal')&(cc['arm'].isin(['CE32','CE_SAP32']))].iterrows())
 case_table='\n'.join(f"| {r['id']} | {r['class_name']} | {int(r['CE32_prediction'])} | {int(r['CE_SAP32_prediction'])} |" for _,r in changed.iterrows())
 report=f'''# AP导向最大值读出受控实验报告

## Material Passport

模式：固定缓存读出受控实验。来源：原EI/MSRA/第二模块缓存与最大值读出，Brown等ECCV2020 Smooth-AP原文和作者公开代码。状态：执行完成、独立复核完成；不是独立泛化验证或原检索任务复现。

## 结论

**本组Smooth-AP适配未改善AP：匹配CE32为117/122、mAP97.6576%，加AP项后114/122、96.7219%。收益出现在不加AP项的CE32组，不能归功于Smooth-AP。** 训练拟合全集的真mAP和Smooth-AP代理同样未改善。本轮停止，不扫描温度或损失权重，不追加训练。

## 1. 方法来源及接口

[Smooth-AP作者项目](https://www.robots.ox.ac.uk/~vgg/research/smooth-ap/)、[原文](https://arxiv.org/abs/2007.12163)、[作者实现](https://github.com/Andrew-Brown1/Smooth_AP)，commit59927ec4c59565bff209301d2c2b449ed1937806。作者实现输入embedding相似度与类均衡连续标签，不能直接当四分类损失调用。本次按论文排名比和sigmoid平滑公式独立改成四个OVR概率列表：正例的平滑正例排名/全部排名，再按类平均。未引入作者骨干、embedding、查询网络或新依赖。原文方法与本适配差异见《方法来源与适配核查》。作者代码仅作为REFERENCE_ONLY保存，未导入执行。

tau=0.01、AP权重0.1为预先固定工程选择，概率与作者余弦分数单位不同，未证明最优。使用Softmax概率而非raw-logit排序。Sigmoid代理在并列分数上不保证等于sklearn阈值分组AP；实际评价一直用真实AP，代理另列。

CPU合成预检通过：形状与6,152参数、有限非零梯度、有限差分gradcheck、输入排列和logit逐行平移不变性、无并列时小tau趋近真AP、并列分数有限有界。预检无优化器更新。

## 2. 公平对照与预算

固定原EI/INT/MSRA/第二模块、原路由、z0、完整Patch缓存和MaxReadout。只训练原最大值读出的6,152个参数，零初始化、seed0、Adam lr0.001 wd0、原类别平衡CE（拟合集[124,15,115,234]倒数权重）。原视觉模型不加载，不做新特征提取。

每4个原8例批次连续合并为32例，共50次更新，两组各保留原1,600次样本呈现和顺序。CE32=0.5CE；CE_SAP32=0.5(CE+0.1×AP代理损失)，其余完全相同。只评价第0与50步，不用内部集挑中间点；终点另评完整488条拟合记录。

历史CE8/200与新CE32/50同时改变批量、更新次数、每步加权归约及优化路径，因此不是单独批量因素的因果验证，不能把CE32改善简单归因于更大批量。两组内CE32与SAP32才是AP目标的单因素对照。原200批有158批缺dry正例，合并50批仍有18批缺dry；保留的重复呈现不增加独立病例。

## 3. 内部122例结果

| 条件 | 正确数 | mAP% | mAUC% | mS2% | MacroF1% |
|---|---:|---:|---:|---:|---:|
{table}

SAP32相对匹配CE32：mAP{delta['mAP']:+.6f}个百分点、mAUC{delta['mAUC']:+.6f}个百分点、mS2{delta['mS2']:+.6f}个百分点、MacroF1{delta['F1']:+.6f}个百分点、Accuracy{delta['accuracy']:+.6f}个百分点。

| 条件 | 类别 | 正确/支持数 | AP% | Recall% |
|---|---|---:|---:|---:|
{cltable}

AP项相对CE32纠错{int(changed['AP_fixed_CE32'].sum())}例，新增错误{int(changed['AP_new_error_vs_CE32'].sum())}例。下表标签编号0=noAMD、1=dry、2=PCV、3=wet；不省略不利病例：

| 完整记录 | 真实类别 | CE32预测 | SAP32预测 |
|---|---|---:|---:|
{case_table}

CE32相对历史CE8则仅将5700-l由PCV改为正确wet，其余预测不变；但两者全体概率排序不同，故真mAP不同。这一收益来自CE训练协议组合变化，不是新增AP损失带来的收益。

## 4. 训练全集是否实现AP目标

| 条件 | 正确数 | 真mAP% | 全488条Smooth-AP代理损失 | 未加权CE |
|---|---:|---:|---:|---:|
{fit_table}

SAP32拟合集正确数多1例，但真mAP下降{fit_delta['mAP']:+.6f}个百分点，代理损失变化{fit_delta['smooth_AP_loss']:+.8f}（上升为差）。内部代理损失同样上升。不能仅因加了AP损失就声称已经优化好AP，也不能把问题仅解释成训练改善而泛化变差。

首个32条训练批次CE和AP梯度余弦{float(g.iloc[0]['cosine']):.6f}，加0.1权重后的AP梯度范数约为CE的{100*float(g.iloc[0]['weighted_SAP_vs_CE_norm_ratio']):.4f}%。初始批未出现相反方向，但这不是全程无冲突证明。不同批次损失不能直接当作同一全局目标的收敛曲线。

## 5. 当前能说明什么

事实：AP项在本组固定配置下损害了匹配对照的排序与3例wet决策；CE32在不增加视觉信息或参数的情况下，比历史CE8改善了内部排序并多对1例。现有表示并非完全没有可利用判别信息，优化方案确实能改变可利用程度。

尚不能确定：改善由批量、更新次数、梯度归约、随机优化稳定性中的哪个因素单独带来；AP失败由温度、权重、样本支持或短程优化中的哪个因素单独导致；残留错误是否缺少判别信息。单组试验不支持排除全部AP方法，也不支持宣称已发现病理机制或形成独立创新。

本轮不再添加损失或结构来解释未证实根因。保留CE32为有价值的训练对照记录，未自动替换正式模型。122例已反复参与开发，上游使用过全部610记录，患者映射未知，dry仅15拟合/4内部；不是完整链路OOF、独立泛化或显著性证据。

## 6. 运行完整性与停止

两组各50次更新、1,600次呈现；流水线exit0、无failed、实际训练PID3381已退出。原输入SHA前后不变，两组初始输出逐值等于冻结基线，检查点4张量/6,152参数的形状、有限性、SHA和初始状态一致性通过；全部概率指标由统一函数复算，全局AP代理另以NumPy独立复算。

完成时间北京时间{finish}，耗时{c['elapsed_seconds']:.3f}秒，GPU峰值reserved {c['peak_reserved_bytes']/1024**2:.1f}MiB。服务器保持开启；未访问79例/Test，未安装依赖、下载模型、搜索参数、增加种子或延长训练。本轮结束，等待下一步指令。
'''
 write('AP导向读出受控实验报告.md',report)
 js('outcome_status.json',dict(state='completed',decision='STOP_SMOOTH_AP_CONFIG_NOT_IMPROVED',matched_delta=delta,fit_delta=fit_delta,fit_AP_target_achieved=success,AP_fixes=int(changed['AP_fixed_CE32'].sum()),AP_new_errors=int(changed['AP_new_error_vs_CE32'].sum()),CE32_benefit_not_AP_attributed=True,no_automatic_promotion=True,no_next_experiment=True,completed_bjt=finish,server_kept_on=True))
 js('execution_log.json',dict(state='completed',server_command='/root/autodl-tmp/ei_reproduction_20261017/venv/bin/python run_once.py',server_exit_code=0,actual_training_pid=3381,process_exited=True,local_command='D:/python/python.exe verify_report.py',run_seconds=c['elapsed_seconds'],verification_seconds=time.monotonic()-START,verified_downloads=manifest,payload_inputs=read(H/'payload_SHA256.json'),all_historical_inputs_unchanged=True,no79=True,no_Test=True,no_search=True,no_shutdown=True,stop='Report completed; no further training'))
 write('RESULT_SHA256SUMS.txt','\n'.join(sha(p)+'  '+str(p.relative_to(H)) for p in sorted(H.rglob('*')) if p.is_file() and p.name!='RESULT_SHA256SUMS.txt' and '__pycache__' not in p.parts)+'\n')
 print(json.dumps(dict(state='verified',matched_delta=delta,fit_delta=fit_delta,AP_fixes=int(changed['AP_fixed_CE32'].sum()),AP_new_errors=int(changed['AP_new_error_vs_CE32'].sum()),complete_bjt=finish),ensure_ascii=False))
if __name__=='__main__':main()
