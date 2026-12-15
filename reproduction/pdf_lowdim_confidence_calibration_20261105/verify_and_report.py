"""Independent saved-output audit. No refit or trained DEV79 inference."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv,hashlib,json,time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
H=Path(__file__).resolve().parent;START=time.monotonic();READS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def ar(p):
 READS[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def probability(scores):
 z=scores.astype(float);ex=np.exp(z-z.max(2,keepdims=True));return ex/ex.sum(2,keepdims=True)
def branch(z):
 med=[]
 for i in range(len(z['ids'])):
  b=z['native_per_view_OCT_logits'][z['offsets'][i]:z['offsets'][i+1]].astype(float);e=b-b.mean(1,keepdims=True);adj=np.median(e,axis=0)-e.mean(0);med.append(z['OCT_mean_logits'][i]+adj.astype(np.float32))
 return np.stack([z['CFP_logits'],np.stack(med)],1)
def main():
 p=js(H/'protocol.json');split=js(H/'split_locked.json');done=js(H/'completed.json');identity=js(H/'initialization_equivalence.json');pre=js(H/'precheck_passed_before_fit.json');manifest=js(H/'input_manifest.json');payload=js(H/'payload_SHA256.json');failure=js(H/'preparation_attempt1_failure.json')
 assert all(sha(x)==s for x,s in manifest.items()) and all(sha(H/x)==s for x,s in payload.items())
 assert not (H/'failed.json').exists() and failure['training_started'] is False and pre['unix']<done['completed_unix']
 assert done['fit_runs']==1 and done['updates']==200 and done['trained_head_DEV79_evaluations']==0
 ckpath=H/'calibration_endpoint0200.pt';assert sha(ckpath)==done['checkpoint_sha256'];READS[str(ckpath)]=sha(ckpath);ck=torch.load(ckpath,map_location='cpu',weights_only=True)
 assert ck['protocol_sha256']==sha(H/'protocol.json') and ck['split_sha256']==sha(H/'split_locked.json')
 sd=ck['state_dict'];assert sum(v.numel() for v in sd.values())==8 and all(torch.isfinite(v).all() for v in sd.values())
 tr=ar(p['paths']['train_baseline']);va=ar(p['paths']['val_baseline']);a=ar(H/'predictions_TRAIN_source_only.npz');old=ar(p['paths']['previous_predictions'])
 assert all(np.array_equal(a[k],tr[k]) for k in ['ids','labels']) and not set(tr['ids'])&set(va['ids'])
 fit=a['fit_indices'];hold=a['holdout_indices'];assert fit.tolist()==split['fit_indices'] and hold.tolist()==split['holdout_indices'] and not set(fit)&set(hold) and set(fit)|set(hold)==set(range(610))
 scores=branch(tr);assert np.array_equal(scores,a['branch_scores']) and np.array_equal(old['branch_scores'],scores)
 prob=probability(scores);top=np.sort(prob,axis=2)[:,:,::-1];features=np.stack([top[:,:,0],top[:,:,0]-top[:,:,1],-(prob*np.log(prob)).sum(2)/np.log(4)],2).astype(np.float32);maximum=top[:,:,0].astype(np.float32)
 feature_diff=float(np.abs(features-a['features']).max());assert feature_diff<1e-6 and np.array_equal(maximum,a['maximum_Softmax'])
 y=tr['labels'];target=prob[np.arange(610)[:,None],np.arange(2)[None,:],y[:,None]].astype(np.float32);assert np.array_equal(target,a['target_TCP']) and np.array_equal(target,old['target_TCP'])
 predicted=[]
 for j,name in enumerate(['cfp','oct']):
  w=sd[name+'.weight'].numpy().astype(float);b=sd[name+'.bias'].numpy().astype(float);delta=(features[:,j].astype(float)@w.T+b).ravel();base=maximum[:,j].astype(float)
  predicted.append(1/(1+np.exp(-(np.log(base/(1-base))+delta))))
 prediction=np.stack(predicted,1);prediction_diff=float(np.abs(prediction-a['calibrated_TCP']).max());assert prediction_diff<1e-6
 # Independent zero-correction interface reconstruction for both source splits.
 for name,z in [('train610',tr),('dev79',va)]:
  s=branch(z);g=z['route'];p0=probability(s).max(2).astype(np.float32);e=np.expm1(np.zeros_like(p0));corrected=p0+p0*(1-p0)*e/(1+p0*e);factor=corrected/p0;den=(g*factor).sum(1);shift=g[:,0]*g[:,1]*(factor[:,0]-factor[:,1])/den;newg=np.stack([g[:,0]+shift,g[:,1]-shift],1);out=(s*newg[:,:,None]).sum(1)
  assert np.array_equal(p0,corrected) and np.array_equal(g,newg) and np.array_equal(out,z['baseline_logits']) and identity[name]['max_logits_difference']==0
 correct=scores.argmax(2)==y[:,None];pred=a['calibrated_TCP'];constant=target[fit].mean(0);records=[];select={};classrows=[]
 for splitname,ix in [('fit488',fit),('internal_development122',hold)]:
  for j,name in enumerate(['CFP','OCT_ROBUST']):
   rec=dict(split=splitname,branch=name,N=len(ix),calibrated_MSE=float(np.mean((pred[ix,j]-target[ix,j])**2)),maximum_Softmax_MSE=float(np.mean((maximum[ix,j]-target[ix,j])**2)),constant_MSE=float(np.mean((constant[j]-target[ix,j])**2)),previous_CLS_estimator_MSE=float(np.mean((old['predicted_TCP'][ix,j]-target[ix,j])**2)),correctness_AUROC=float(roc_auc_score(correct[ix,j],pred[ix,j])))
   original=next(m for m in done['metrics'] if m['split']==splitname and m['branch']==name)
   assert all(abs(rec[k]-original[k])<1e-12 for k in ['calibrated_MSE','maximum_Softmax_MSE','constant_MSE','previous_CLS_estimator_MSE','correctness_AUROC']);records.append(rec)
  idx=ix[correct[ix,0]!=correct[ix,1]];pp=(pred[idx,0]<=pred[idx,1]).astype(int);nn=(maximum[idx,0]<=maximum[idx,1]).astype(int);oo=(old['predicted_TCP'][idx,0]<=old['predicted_TCP'][idx,1]).astype(int)
  sel=dict(N=len(idx),calibrated_correct=int(correct[idx,pp].sum()),maximum_Softmax_correct=int(correct[idx,nn].sum()),previous_CLS_estimator_correct=int(correct[idx,oo].sum()),always_OCT_correct=int(correct[idx,1].sum()),improves_over_maximum=int((correct[idx,pp]&~correct[idx,nn]).sum()),harms_vs_maximum=int((~correct[idx,pp]&correct[idx,nn]).sum()))
  assert sel==done['selection'][splitname];select[splitname]=sel
  for c,cls in enumerate(p['class_order']):
   ids=ix[y[ix]==c]
   for j,name in enumerate(['CFP','OCT_ROBUST']):classrows.append(dict(split=splitname,class_name=cls,branch=name,N=len(ids),wrong_count=int((~correct[ids,j]).sum()),calibrated_MSE=float(np.mean((pred[ids,j]-target[ids,j])**2)),maximum_Softmax_MSE=float(np.mean((maximum[ids,j]-target[ids,j])**2)),correctness_AUROC=None if len(set(correct[ids,j]))<2 else float(roc_auc_score(correct[ids,j],pred[ids,j]))))
 table('逐类监督覆盖与误差.csv',classrows)
 held=[r for r in records if r['split']=='internal_development122'];ss=select['internal_development122'];targetpass=all(r['calibrated_MSE']<r['maximum_Softmax_MSE'] for r in held);relative=ss['calibrated_correct']>max(ss['maximum_Softmax_correct'],ss['previous_CLS_estimator_correct'],ss['always_OCT_correct'])
 assert targetpass==done['target_increment_pass'] and relative==done['relative_increment_pass'] and (targetpass and relative)==done['qualification_pass']
 history=list(csv.DictReader((H/'训练损失.csv').open(encoding='utf-8-sig')));READS[str(H/'训练损失.csv')]=sha(H/'训练损失.csv');assert [int(r['step']) for r in history]==list(range(1,201))
 gradients=list(csv.DictReader((H/'零更新梯度检查.csv').open(encoding='utf-8-sig')));READS[str(H/'零更新梯度检查.csv')]=sha(H/'零更新梯度检查.csv');assert len(gradients)==8 and all(float(r['gradient_norm'])>0 and r['finite']=='True' for r in gradients)
 assert all(sha(x)==h for x,h in READS.items()) and not torch.cuda.is_initialized()
 save('independent_verification.json',dict(status='PASS',checkpoint_sha256=sha(ckpath),parameters=8,source_hashes_unchanged=True,initial610_and79_logits_bitwise_equal=True,target_TCP_bitwise_equal=True,features_numpy_max_difference=feature_diff,endpoint_TCP_numpy_max_difference=prediction_diff,metrics_recomputed_difference=0.,target_increment_pass=targetpass,relative_increment_pass=relative,one_CPU_fit200_updates_only=True,trained_DEV79_calls=0,refits=0,model_forward=0,GPU=False,Test=False,inputs=READS))
 completed=datetime.fromtimestamp(done['completed_unix'],timezone(timedelta(hours=8))).isoformat()
 report=['# 低参数置信度校准单组预检报告','',f'完成时间：{completed}。决策：**概率估计增量通过，分支决策增量未通过，停止正式融合训练。**','',
 '## 范围和方法','',
 '这是PDF真实类别概率监督思想的独立简化适配，不是原论文完整复现。只读既有冻结CFP与第二模块稳健OCT分数；每路输入最大Softmax概率、第一与第二概率差、归一化熵，共3维。两路各Linear(3,1)产生校准量δ，合计8参数；估计值为sigmoid(logit(pmax)+δ)。差分计算保证δ=0时逐值等于pmax；原路由按校准前后概率比调制，初始比值恰为1。没有改分类头、骨干、MSRA或第二模块。','',
 '沿用上一组的488拟合与122内部留出记录、MSE真类概率目标、Adam学习率0.001、权重衰减0、200次全批更新，只保留终点。没有试多个配置或额外训练。相较上一版同时改变了输入、容量、预测先验和初始中性映射，因此结果不能单因素证明CLS高维就是失败原因。','',
 '内部122条已被此前检查并影响本轮设计，现为明确的内部开发对照；上游模型训练过全部610源记录，非完整链路OOF，更非独立患者评价。训练源dry只有19例且两路均正确，无dry分支错误负例。','',
 '## 初始化与梯度','',
 '610条训练源与79例开发记录的原始路由、最终四类logits及Softmax概率逐值一致，最大差0，单OCT与多OCT均包含在内。该结论来自已核验缓存接口重构；本轮没有原网络端到端新前向。可靠性MSE与缓存融合CE均能给两路参数有限非零梯度；CE只作零更新路径诊断，正式200次更新仅用MSE。','',
 '初始化保留不等于训练后保护正确预测。原网络未加载，原参数与BN没有更新；历史缓存和源码SHA未改变。','',
 '## 内部开发122条的概率估计','',
 'MSE越低越好，表中“概率”是分支对真实类别的概率估计。它不是最终四分类概率校准ECE的结果。','',
 '| 分支 | 旧CLS估计器MSE | 最大Softmax MSE | 新8参数MSE | 相对最大概率误差下降 |','|---|---:|---:|---:|---:|']
 for r in held:report.append(f'| {r["branch"]} | {r["previous_CLS_estimator_MSE"]:.6f} | {r["maximum_Softmax_MSE"]:.6f} | {r["calibrated_MSE"]:.6f} | {100*(1-r["calibrated_MSE"]/r["maximum_Softmax_MSE"]):.2f}% |')
 report+=['','## 相对分支决策','',f'内部开发122条中，只有一路正确的记录为{ss["N"]}条：始终OCT选对{ss["always_OCT_correct"]}条，旧CLS估计器{ss["previous_CLS_estimator_correct"]}条，最大Softmax{ss["maximum_Softmax_correct"]}条，新校准器{ss["calibrated_correct"]}条。相对最大Softmax新增选对{ss["improves_over_maximum"]}条、新增选错{ss["harms_vs_maximum"]}条。这24条上的分支选择没有变化，不只是净数量相同。','',
 '这里的18/24不是79例融合准确率，也不是新模型的正确数。79例只做零初始化核验；训练后的校准器没有作用于其特征或分数，没有生成新的79例分类指标。原70/79基线继续保留，不能说新方法也获得70/79。','',
 '## 解释与停止依据','',
 '直接事实：简化校准在此开发划分上估计TCP更准，但没有额外识别哪一路正确。当前改善属于估计误差降低，不能写成分类纠错、独立泛化或第三创新点已经成立。','',
 '合理解释：较低维输入和最大概率先验降低了重新拟合可靠性的负担；但本组多处适配同时变化，尚不能确认是哪一项产生收益。对概率数值的改进未必改变两路相对次序，而分支次序不变也不能严格证明任意连续融合方式都不会改变最终类别；后者本轮NOT_RUN，不得偷换成已测结论。','',
 '该预检仍缺干性错误负例与可信独立评价。不能因结果接近而追加更新、换损失、扫描门控比例或把已用122条当作新的独立留出。严格按预定“估计误差和相对决策都改善”门槛，本轮未通过。','',
 '## 执行与审计记录','',
 '准备脚本v1因旧总清单未单列feature_provenance.json而发生KeyError，未开始拟合或参数更新。原prepare.py与preparation_attempt1_failure.json保留；prepare_v2.py仅通过已核验的旧input_manifest补足来源查找，模型、损失、划分与预算均未改变。正式拟合只有一次，exit0。','',
 f'本机CPU实际运行脚本耗时{done["elapsed_seconds"]:.3f}秒，不含解释器启动、准备与本报告审计。检查点SHA256：`{sha(ckpath)}`。它只是预检校准器，不是最终分类模型。','',
 f'独立NumPy复核目标、特征与端点参数，预测最大差{prediction_diff:.3e}；保存数组独立指标差0，初始化logits严格相同。无GPU、无Test、无原网络前向或更新。','',
 '**停止：不自动启动正式融合、延长训练或尝试其他方案，等待用户审阅。**']
 with (H/'低参数置信度校准预检报告.md').open('x',encoding='utf-8') as f:f.write('\n'.join(report)+'\n')
 save('completion_and_serial_review.json',dict(source='PASS pinned source arrays, split, prior receipts and endpoint SHA checked',logic='PASS TCP error improvement separated from unchanged18/24 choice; no79 endpoint claim',unsupported_claims='PASS multiple design changes, reused internal development split, no OOF, no ECE or innovation claim explicit',preparation_failure_preserved=True,decision='STOP_NO_FORMAL_FUSION_TRAINING'))
 save('execution_log.json',dict(preparation_attempt1='prepare.py exit1 metadata lookup; zero updates; preserved',preparation_repair='prepare_v2.py verified old input-manifest lookup only',run_command='D:/python/python.exe '+str(H/'run.py'),run_exit_code=0,run_seconds=done['elapsed_seconds'],audit_seconds=time.monotonic()-START,actual_fits=1,updates=200,new_parameters=8,old_network_updates=0,original_model_forward=0,trained_head_dev79_calls=0,GPU=False,Test=False,read_files=READS,next='STOP'))
 with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for x in sorted(H.iterdir()):
   if x.is_file() and x.name!='SHA256SUMS.txt':f.write(sha(x)+'  '+str(x)+'\n')
  for x,s in READS.items():
   if Path(x).parent!=H:f.write(s+'  '+x+'\n')
 print(json.dumps(dict(verification='PASS',target_increment=targetpass,relative_increment=relative,selection=ss,report=str(H/'低参数置信度校准预检报告.md')),ensure_ascii=True))
if __name__=='__main__':main()
