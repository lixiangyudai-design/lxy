"""Independent saved-head verification, metrics and final report. No fitting."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,csv,hashlib,importlib.util,numpy as np,torch
from torch.nn import functional as F
H=Path(__file__).resolve().parent;S=H.parent/'ei_patch_channel_relation_control_20261110'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def arr(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def readcsv(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def table(n,x):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
torch.set_num_threads(4);done=load(H/'completed.json');p=load(H/'protocol.json');gate=load(H/'gate.json');frozenreceipt=load(H/'frozen_global_verification.json')
assert done['state']=='completed' and done['total_updates']==100 and not (H/'failed.json').exists()
for n,w in done['inputs'].items():assert sha(Path(n))==w,n
assert frozenreceipt['before']==frozenreceipt['after'] and frozenreceipt['fixed_logits_before']==frozenreceipt['fixed_logits_after']
source=torch.load(S/'heads_step0050.pt',map_location='cpu',weights_only=True)
cp=H/'local_heads_step0050.pt';assert sha(cp)==done['checkpoint_SHA256'];new=torch.load(cp,map_location='cpu',weights_only=True)
assert new['frozen_global_source_SHA256']==sha(S/'heads_step0050.pt') and new['parameters_each']==116
data=arr(S/'verified_download/train_relation_descriptors.npz');out=arr(H/'outputs_step0050.npz');previous=arr(S/'outputs_step0050.npz')
assert np.array_equal(out['fixed_global'],previous['GLOBAL']) and np.array_equal(out['original_baseline'],data['baseline_logits'])
assert np.array_equal(out['ids'],data['ids']) and np.array_equal(out['labels'],data['labels'])
fit=out['fit_indices'];hold=out['holdout_indices'];assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold)
split=load(S/'split_locked.json');assert out['ids'][fit].tolist()==split['fit_ids'] and out['ids'][hold].tolist()==split['holdout_ids']
for arm in p['arms']:
 raw=data[arm].astype(np.float64);mu=raw[fit].mean(0);sd=raw[fit].std(0);sd=np.where(sd>=1e-8,sd,1.)
 assert np.array_equal(mu,new['normalization'][arm]['mean'].numpy()) and np.array_equal(sd,new['normalization'][arm]['std'].numpy())
 assert np.array_equal(mu,source['normalization'][arm]['mean'][1536:].numpy()) and np.array_equal(sd,source['normalization'][arm]['std'][1536:].numpy())
 st=new['states'][arm];assert st['weight'].shape==(4,28) and st['bias'].shape==(4,) and sum(v.numel() for v in st.values())==116
 assert all(torch.isfinite(v).all() for v in st.values()) and st['weight'].count_nonzero()>0
 with torch.inference_mode():
  x=torch.from_numpy(((raw-mu)/sd).astype(np.float32));z=(torch.from_numpy(out['fixed_global'])+F.linear(x,st['weight'],st['bias'])).numpy()
 assert np.array_equal(z,out[arm]),arm
loss=readcsv(H/'training_loss.csv');assert len(loss)==100
for arm in p['arms']:
 rows=[r for r in loss if r['arm']==arm];assert [int(r['step']) for r in rows]==list(range(1,51));assert all(np.isfinite(float(r['loss'])) and float(r['gradient_norm'])>0 for r in rows)
grad=readcsv(H/'initial_gradients.csv');assert grad[0]['first_loss']==grad[1]['first_loss'] and all(float(r['weight_gradient'])>0 for r in grad)
spec=importlib.util.spec_from_file_location('metrics',S/'single_label_metrics.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
oldmetrics=load(H/'full_metrics.json');csvmetrics=readcsv(H/'metrics.csv');full={};rows=[];cases=[]
mapping={'TWO_MODULE_BASELINE':'original_baseline','FIXED_GLOBAL':'fixed_global','CROSS':'CROSS','SHUFFLED_CROSS':'SHUFFLED_CROSS'}
for tag,ix in [('fit488',fit),('internal122',hold)]:
 full[tag]={};truth=out['labels'][ix]
 for name,key in mapping.items():
  z=out[key][ix];met=m.evaluate(z,truth)['metrics']['softmax'];full[tag][name]=met
  for k,v in met.items():assert np.allclose(np.asarray(v),np.asarray(oldmetrics[tag][name][k]),atol=1e-14,rtol=0),(tag,name,k)
  r=next(v for v in csvmetrics if v['split']==tag and v['arm']==name)
  assert int(r['correct'])==int((z.argmax(1)==truth).sum())
  for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:assert abs(float(r[k])-100*met[k])<1e-12
  rows.append(r)
truth=out['labels'][hold];gp=out['fixed_global'][hold].argmax(1);sp=out['CROSS'][hold].argmax(1);sh=out['SHUFFLED_CROSS'][hold].argmax(1);orig=out['original_baseline'][hold].argmax(1)
for j,pos in enumerate(hold):
 if sp[j]!=gp[j] or sh[j]!=gp[j]:
  wrong=out['CROSS'][pos].copy();wrong[truth[j]]=-np.inf;competitor=int(wrong.argmax())
  row=dict(record_id=str(out['ids'][pos]),true_class=m.CLASS_NAMES[truth[j]],original=m.CLASS_NAMES[orig[j]],fixed_global=m.CLASS_NAMES[gp[j]],CROSS=m.CLASS_NAMES[sp[j]],SHUFFLED=m.CLASS_NAMES[sh[j]],cross_fixed=bool(gp[j]!=truth[j] and sp[j]==truth[j]),cross_new_error=bool(gp[j]==truth[j] and sp[j]!=truth[j]),competitor=m.CLASS_NAMES[competitor])
  for name,key in mapping.items():
   z=out[key][pos];row[name+'_true_minus_competitor']=float(z[truth[j]]-z[competitor])
   for c,cn in enumerate(m.CLASS_NAMES):row[name+'_'+cn]=float(z[c])
  cases.append(row)
assert np.array_equal(sp,sh)
assert (sp==truth).sum()==110 and (gp==truth).sum()==111
assert ((gp!=truth)&(sp==truth)).sum()==0 and ((gp==truth)&(sp!=truth)).sum()==1
refs=['TWO_MODULE_BASELINE','FIXED_GLOBAL'];im=full['internal122'];checks=dict(correct_strictly_above_fixed_global_and_shuffle=int((sp==truth).sum())>max(int((gp==truth).sum()),int((sh==truth).sum())),F1_strictly_above_fixed_global_and_shuffle=im['CROSS']['F1']>max(im['FIXED_GLOBAL']['F1'],im['SHUFFLED_CROSS']['F1']),mAP_protected=all(im['CROSS']['mAP']>=im[a]['mAP']-1e-12 for a in refs),mS2_protected=all(im['CROSS']['mS2']>=im[a]['mS2']-1e-12 for a in refs),recalls_protected=all(all(v>=b-1e-12 for v,b in zip(im['CROSS']['recall'],im[a]['recall'])) for a in refs))
assert checks==gate['checks'] and not gate['passed']
verification=dict(state='PASS',all610saved_local_heads_exact=True,fit_only_normalization_and_previous_stats_exact=True,all_metrics_match=True,same_initial_loss=True,local_gradients_nonzero=True,all100updates_verified=True,frozen_global_unchanged=True,cross_shuffle_predictions_differences122=0,fixes_vs_global=0,new_errors_vs_global=1,gate=checks,verification_updates=0,original_model_forward=0,GPU_used=False,Test=False,new79evaluation=False)
save('independent_verification.json',verification);table('metrics_independent.csv',rows);table('internal_changed_cases.csv',cases)
save('review_final_1_sources.json',dict(state='PASS',source_checkpoint=sha(S/'heads_step0050.pt'),new_checkpoint=sha(cp),inputs_unchanged=True,global_reference='same priorGLOBAL savedhead;487fit/111internal'))
save('review_final_2_logic.json',dict(state='PASS',decision='NO_GO',gate=checks,no_global_updates=True,negative_control='same116params/zeroinit/normalizationrule/loss/schedule;only descriptor differs',classification_and_ranking_separate=True))
save('review_final_3_unverified.json',dict(state='PASS',not_claimed=['allchannelrelationsuseless','alllocalinformationabsent','uniqueoptimizationcauseproved','fullRiemGCPineffective','independentgeneralization','clinicalfeaturesemantics'],limits=p['limits']))
names={'TWO_MODULE_BASELINE':'原两模块基线','FIXED_GLOBAL':'固定全局读出','CROSS':'固定全局＋真实关系局部适配','SHUFFLED_CROSS':'固定全局＋打乱关系局部适配'}
md='''# 固定全局读出、仅训练局部116参数的受控验证

## Material Passport

本轮是用户在上轮抵消条件未满足后，另行明确授权的一次局部独立优化假设验证，不把旧条件改写为通过。只使用已有610条正式训练记录的描述符和输出；未运行原EI、未提取Patch、未使用GPU、未访问Test或79例新候选输出。全部新增文件独立保存。

## 结论

**NO-GO。本次隔离优化没有带来真实通道关系特有的纠错，结束这套描述＋线性读出方案，不延长训练、不换维度、不叠加结构。** 这不是对所有局部信息或完整RiemGCP的普遍否定。

## 固定配置与参照

两个实验组：CROSS真实通道交叉关系、SHUFFLED_CROSS逐通道独立打乱的对应关系。维持原7维固定投影、14维交叉项压缩，两模态合计28维；不重算或搜索特征。

共同冻结参照为之前全局CLS读出头第50步的GLOBAL输出，内部122条为111正确；它已经在488条上拟合，不是原两模块110正确的基线。两个参照均完整报告和保护。没有使用CROSS头的全局子块充当固定参照。

仅训练新的Linear28→4（每组116参数），权重和bias全零。第0步610条输出逐值等于固定GLOBAL，两组初始化和首步损失一致。沿用488拟合、122内部留出，seed0、相同50×32批次、Adam0.001、无权重衰减、0.5倍逆拟合类别数加权CE；每组50次、共100次更新。标准化只用488条，并与旧描述符标准化逐值一致。仅比较第0和50步，不挑选中间检查点。

## 内部122条完整结果（百分数）

|条件|正确数|mAP|mAUC|mS2|Macro Precision|Macro Recall|Macro F1|Accuracy|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
'''
for r in rows:
 if r['split']=='internal122':md+='|'+names[r['arm']]+f"|{r['correct']}/122|"+'|'.join(f'{float(r[k]):.4f}' for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'])+'|\n'
md+='''
两组相对固定全局参照均纠错0例、新增1例错误；真实关系与打乱关系的122条预测逐样本完全相同。相对原两模块基线均纠错3例、新增3例，净增0。拟合488条均保持487正确，没有新增分类纠错；不能用拟合性能当作泛化证据。

真实关系组mAP比固定全局略升，但正确数和Macro-F1下降，只能称小幅排序变化，不能称分类改善；与打乱关系相比mAP亦未获优势。全部预定保护条件未通过。

## 逐类取舍

|条件|no_amd召回|dry召回|PCV召回|wet召回|
|---|---:|---:|---:|---:|
'''
for a in mapping:md+='|'+names[a]+'|'+'|'.join(f'{100*v:.4f}' for v in im[a]['recall'])+'|\n'
case=cases[0];assert len(cases)==1 and case['true_class']=='pcv' and case['competitor']=='wet_amd'
md+=f'''
唯一相对固定全局新增错误的正式记录为：`{case['record_id']}`。真实PCV，固定全局判PCV，两种局部适配均推向wet。

PCV−wet分差：固定全局{case['FIXED_GLOBAL_true_minus_competitor']:+.8f}，真实关系适配后{case['CROSS_true_minus_competitor']:+.8f}，打乱关系适配后{case['SHUFFLED_CROSS_true_minus_competitor']:+.8f}。这不是只看平均指标：PCV从26/29降至25/29；其他三类正确数不变。

## 是否真正优化了局部项

两组首步权重梯度非零且有限，116参数由零更新为有限非零状态，优化器参数集合只含对应新局部头。冻结GLOBAL的权重、bias与610条固定输出前后哈希一致，梯度全为None。检查点重建全部610条输出逐值一致，独立复算8组划分/条件指标及100条更新日志通过。不存在把旧全局参数继续训练后混作局部效果的问题。

因此，现有结果不支持“只要冻结全局、重新优化局部就能得到独有分类收益”的补救假设。仍不能区分压缩限制、现有特征增量不足、线性读出和小样本等竞争性解释；不能据此断言唯一根因或所有通道关系都无用。

## 证据边界与停止

122条仅对新增读出留出，上游表征见过610条；dry内部只有4条、整体19条唯一训练记录，患者级独立性UNKNOWN。本轮没有在79例开发集挑选模型、没有Test、没有推理速度或临床效用结论，也没有创新有效性主张。

停止：保留原两模块基线；本轮全部50步预算已用完，不继续调整投影维数、学习率、损失、种子或预算。固定GLOBAL也不是推荐替换原基线的最终模型，只是隔离优化的统一参照。

交付：metrics.csv、per_class_metrics.csv、per_sample_changes.csv、internal_changed_cases.csv、outputs_step0050.npz、训练日志、局部检查点、冻结哈希回执、独立复算与三级自审。原实验文件未覆盖。
'''
now=datetime.now(timezone(timedelta(hours=8))).isoformat();md+=f'\n完成时间：{now}。本组CPU运行与核验耗时{done["elapsed_seconds"]:.4f}秒，GPU使用0；未进行服务器开关机操作。\n'
with (H/'局部116参数独立适配审计报告.md').open('x',encoding='utf-8') as f:f.write(md)
save('final_status.json',dict(state='COMPLETED_NO_GO',completed=now,original_updates=0,local_updates=100,local_parameters_each=116,independent_verification='PASS',gate_passed=False,new79evaluation=False,Test=False,next='STOP_NO_EXTENSION_WAIT_USER'))
for n,w in done['inputs'].items():assert sha(Path(n))==w,n
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:f.write('\n'.join(f'{sha(v)}  {v.name}' for v in sorted(H.iterdir()) if v.is_file() and v.name!='SHA256SUMS.txt')+'\n'+'\n'.join(f'{w}  INPUT:{n}' for n,w in done['inputs'].items())+'\n')
print(json.dumps(verification,ensure_ascii=False))
