"""Independent endpoint/target/identity audit; no fit or DEV endpoint readout."""
from pathlib import Path
import csv,hashlib,json,time
from datetime import datetime,timezone,timedelta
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
 z=scores.astype(np.float64);v=np.exp(z-z.max(-1,keepdims=True));return v/v.sum(-1,keepdims=True)
def branches(z):
 med=[]
 for i in range(len(z['ids'])):
  b=z['native_per_view_OCT_logits'][z['offsets'][i]:z['offsets'][i+1]].astype(np.float64);e=b-b.mean(1,keepdims=True);adj=np.median(e,axis=0)-e.mean(0);med.append(z['OCT_mean_logits'][i]+adj.astype(np.float32))
 return np.stack([z['CFP_logits'],np.stack(med)],1)
def main():
 p=js(H/'protocol.json');split=js(H/'split_locked.json');done=js(H/'completed.json');init=js(H/'initialization_equivalence.json');manifest=js(H/'input_manifest.json');payload=js(H/'payload_SHA256.json');pre=js(H/'precheck_passed_before_fit.json')
 assert not (H/'failed.json').exists() and all(sha(x)==v for x,v in manifest.items()) and all(sha(H/x)==v for x,v in payload.items())
 assert pre['unix']<done['completed_unix'] and done['updates']==p['updates']==200 and done['real_fit_runs']==1
 ckpath=H/'reliability_endpoint0200.pt';assert sha(ckpath)==done['checkpoint_sha256'];READS[str(ckpath)]=sha(ckpath);ck=torch.load(ckpath,map_location='cpu',weights_only=True)
 assert ck['protocol_sha256']==sha(H/'protocol.json') and ck['split_sha256']==sha(H/'split_locked.json')
 sd=ck['state_dict'];assert sum(t.numel() for t in sd.values())==1538 and all(torch.isfinite(t).all() for t in sd.values())
 tr=ar(p['paths']['train_features']);tb=ar(p['paths']['train_baseline']);va=ar(p['paths']['val_features']);vb=ar(p['paths']['val_baseline']);pred=ar(H/'reliability_predictions.npz')
 fit=np.asarray(split['fit_indices']);hold=np.asarray(split['holdout_indices']);assert set(fit)|set(hold)==set(range(610)) and not set(fit)&set(hold)
 assert np.array_equal(pred['fit_indices'],fit) and np.array_equal(pred['holdout_indices'],hold)
 assert len(set(tr['ids']))==610 and not set(tr['ids'])&set(va['ids']) and np.array_equal(pred['ids'],tr['ids']) and np.array_equal(pred['labels'],tb['labels'])
 identity=[]
 for name,feature,z in [('train610',tr,tb),('dev79',va,vb)]:
  assert all(np.array_equal(feature[k],z[k]) for k in ['ids','labels']) and np.array_equal(feature['candidate_counts'],z['counts'])
  ss=branches(z);route=z['route'];a=np.ones_like(route);shift=route[:,0]*route[:,1]*(a[:,0]-a[:,1])/(route*a).sum(1);weights=np.stack([route[:,0]+shift,route[:,1]-shift],1);f=(ss*weights[:,:,None]).sum(1)
  assert np.array_equal(weights,route) and np.array_equal(f,z['baseline_logits']) and init[name]['max_logits_difference']==0 and init[name]['max_probability_difference']==0
  identity.append(dict(split=name,bitwise_equal=True,N=len(z['ids'])))
  if name=='train610':scores=ss
 assert np.array_equal(scores,pred['branch_scores'])
 target=probability(scores)[np.arange(610)[:,None],np.arange(2)[None,:],tb['labels'][:,None]].astype(np.float32);assert np.array_equal(target,pred['target_TCP'])
 # Independently evaluate only TRAIN-source records using saved endpoint weights.
 raw=[]
 for prefix,x in [('cfp',tr['cfp']),('oct',tr['oct_mean'])]:
  w=sd[prefix+'.weight'].numpy().astype(np.float64);b=sd[prefix+'.bias'].numpy().astype(np.float64);z=x.astype(np.float64)@w.T+b;raw.append(1/(1+np.exp(-z)))
 numpy_pred=np.concatenate(raw,1);maxdiff=float(np.abs(numpy_pred-pred['predicted_TCP']).max());assert maxdiff<1e-6
 pp=pred['predicted_TCP'];correct=scores.argmax(2)==tb['labels'][:,None];maxprob=probability(scores).max(2);const=target[fit].mean(0);allrows=[];rows=[];selectors={}
 for splitname,idx in [('fit488',fit),('internal_holdout122',hold)]:
  for j,name in enumerate(['CFP','OCT_ROBUST']):
   rec=dict(split=splitname,branch=name,N=len(idx),TCP_MSE=float(np.mean((pp[idx,j]-target[idx,j])**2)),constant_MSE=float(np.mean((const[j]-target[idx,j])**2)),max_softmax_MSE=float(np.mean((maxprob[idx,j]-target[idx,j])**2)),correctness_AUROC=float(roc_auc_score(correct[idx,j],pp[idx,j])))
   match=next(r for r in (done['train_summary'] if splitname=='fit488' else done['holdout_summary']) if r['branch']==name)
   assert all(abs(rec[k]-match[k])<1e-12 for k in ['TCP_MSE','constant_MSE','max_softmax_MSE','correctness_AUROC']);allrows.append(rec)
   if splitname=='internal_holdout122':rows.append(rec)
  mask=correct[idx,0]!=correct[idx,1];selected=idx[mask];choice=(pp[selected,0]<=pp[selected,1]).astype(int);naive=(maxprob[selected,0]<=maxprob[selected,1]).astype(int)
  s=dict(N_exactly_one_correct=len(selected),TCP_selection_correct=int(correct[selected,choice].sum()),always_OCT_correct=int(correct[selected,1].sum()),max_softmax_selection_correct=int(correct[selected,naive].sum()))
  for k,v in s.items():assert v==done['train_selection' if splitname=='fit488' else 'holdout_selection'][k]
  selectors[splitname]=s
  for i in selected:pass
 selection_rows=[]
 holdone=hold[correct[hold,0]!=correct[hold,1]]
 for i in holdone:
  choose=0 if pp[i,0]>pp[i,1] else 1;naive=0 if maxprob[i,0]>maxprob[i,1] else 1
  selection_rows.append(dict(id=str(tr['ids'][i]),true_class=p['class_order'][tb['labels'][i]],CFP_correct=bool(correct[i,0]),OCT_robust_correct=bool(correct[i,1]),predicted_CFP_TCP=float(pp[i,0]),predicted_OCT_TCP=float(pp[i,1]),true_CFP_TCP=float(target[i,0]),true_OCT_TCP=float(target[i,1]),TCP_selected_branch=['CFP','OCT'][choose],TCP_selection_correct=bool(correct[i,choose]),max_softmax_selected_branch=['CFP','OCT'][naive],max_softmax_selection_correct=bool(correct[i,naive])))
 table('内部留出分支选择逐记录.csv',selection_rows)
 targetpass=all(r['TCP_MSE']<r['constant_MSE'] for r in rows);s=selectors['internal_holdout122'];relative=s['TCP_selection_correct']>max(s['always_OCT_correct'],s['max_softmax_selection_correct'])
 assert targetpass==done['target_learnability_pass'] and relative==done['relative_usefulness_pass']
 history=list(csv.DictReader((H/'训练损失.csv').open(encoding='utf-8-sig')));READS[str(H/'训练损失.csv')]=sha(H/'训练损失.csv');assert len(history)==200 and [int(r['step']) for r in history]==list(range(1,201))
 grad=list(csv.DictReader((H/'零更新梯度核验.csv').open(encoding='utf-8-sig')));READS[str(H/'零更新梯度核验.csv')]=sha(H/'零更新梯度核验.csv');assert len(grad)==8 and all(float(r['norm'])>0 and r['finite']=='True' for r in grad)
 assert all(sha(x)==h for x,h in READS.items()) and not torch.cuda.is_initialized()
 save('independent_verification.json',dict(status='PASS',identity=identity,checkpoint_sha256=sha(ckpath),parameter_count=1538,target_TCP_recomputed_bitwise_equal=True,independent_numpy_endpoint_prediction_max_difference=maxdiff,metric_recomputation_difference=0,internal_split_sizes=[488,122],no_record_overlap=True,upstream_holdout_independent=False,target_learnability_pass=targetpass,relative_usefulness_pass=relative,trained_head_DEV79_forward=0,original_model_forward=0,refits=0,GPU=False,Test=False,source_hashes_unchanged=True,read_files=READS))
 completed=datetime.fromtimestamp(done['completed_unix'],timezone(timedelta(hours=8))).isoformat()
 report=['# PDF思想可靠性可学习性与初始化预检报告','',f'完成时间：{completed}。本轮为单组CPU可靠性读出预检；不是正式分类融合训练，也不是PDF原版完整复现。','',
 '## 两个问题的明确回答','',
 '**初始化能否逐值保留基线：PASS。** 两个估计器零初始化输出均为0.5，以相对可靠性调制原两路权重，采用差分计算避免重新归一化带来舍入差异。610训练、79开发记录的原路由、四类logits、Softmax概率和预测类别逐值一致，最大差0；包含354/42条单OCT和256/37条多OCT。原模型未加载、未运行，没有改参数和BN。此结论是已核验缓存接口的逐值等价，不能冒称完成了服务器原模型端到端新前向。','',
 '**可靠性是否学得出来：只能确认部分信号，尚未证明有额外决策价值。** 两路真实类别概率（TCP）预测在内部留出上优于训练均值常数，但均差于直接使用最大Softmax概率；相对分支选择也未超过该简单参照。因此不满足进入正式融合训练的依据。','',
 '## 固定设置与实际学习内容','',
 '只使用610唯一训练记录，按类别分层固定seed0划为488拟合、122内部留出；类数量分别124/15/115/234与31/4/29/58。仅两个Linear(768,1)+Sigmoid，共1538参数，全部零初始化；原始CLS不额外归一化。目标为冻结分支Softmax在真实类上的概率，OCT目标来自第二模块的稳健分数，输入仍为OCT均值CLS；表征与目标的这一差别未被隐藏。','',
 '固定Adam，学习率0.001，权重衰减0，全批次200次更新，以两路MSE均值优化；仅保留终点，不选最佳时点、不搜索配置。MSE遵循PDF论文公式30；固定作者代码采用L1，二者有差别。作者多层仿射之间无激活，此处单层保持同一函数族，但训练动态不同。','',
 '本次初始融合接口是对原权重的相对TCP调制，不是原PDF的完整Co-Belief与相对校准公式。原分类头与第二模块未更改。零初始化恒等并不保证训练后恒等，也不保证保护原正确预测。','',
 '## 零更新梯度与冻结边界','',
 '两路估计器的权重、偏置均收到有限非零MSE梯度；缓存融合CE也能传入两路估计器。梯度预检未执行更新且预检前后新头状态哈希不变；正式200次更新仅使用TCP MSE，未用融合CE训练。预检autograd.grad后未累积参数梯度，训练结束梯度已清空。原网络没有实例化，原特征、分支分数与原路由缓存不要求梯度。','',
 '## 内部留出可靠性结果','',
 '误差越低越好。常数参照为488拟合记录的各分支TCP均值；最大Softmax参照不使用真实标签作为输入。','',
 '| 分支 | TCP预测MSE | 常数MSE | 最大Softmax MSE | 正确性AUROC |','|---|---:|---:|---:|---:|']
 for r in rows:report.append(f'| {r["branch"]} | {r["TCP_MSE"]:.6f} | {r["constant_MSE"]:.6f} | {r["max_softmax_MSE"]:.6f} | {r["correctness_AUROC"]:.4f} |')
 report+=['',f'122条内部留出中，只有一路正确的记录为{s["N_exactly_one_correct"]}条。预测TCP选择正确分支{s["TCP_selection_correct"]}条，始终选OCT为{s["always_OCT_correct"]}条，按最大Softmax选择为{s["max_softmax_selection_correct"]}条。这是分支可靠性选择描述，**不是完整融合模型的正确数，更不是79例结果**。逐条结果另附CSV。','',
 '## 为什么目前不能进入正式训练','',
 '1. 初始化和梯度通过只说明接口可用、目标可优化，不说明学到了比现成分支分数更有用的可靠性。当前估计器虽优于常数，仍未达到更简单参照。','2. dry共19条训练源记录，两路均正确。488拟合中的15条dry、122内部留出的4条dry均没有分支错误负例，不能检验识别dry错误的能力；no_amd同样缺负例，相关AUROC按不可定义留空。PCV留出的CFP只有1条错误，逐类AUROC很不稳定，不能当成可靠类别规律。','3. 这些特征由看过全部610训练记录的上游模型产生，划分只排除了新可靠性头的122条拟合，不是完整链路OOF；患者独立性仍UNKNOWN。即使本次通过，也只会支持探索性继续，不能声称独立泛化。','4. 原基线9例余错中3例只有CFP正确、6例两路都错；该方向并不自动具备修正全部错误的能力。','',
 '## 决策、资源与停止','',
 f'本轮脚本实际耗时{done["elapsed_seconds"]:.3f}秒，本机CPU；神经更新仅可靠性头200次。没有GPU任务、原模型前向、骨干更新、Test访问、验证参数搜索，也没有将训练后的头应用到79例开发特征。','',
 '独立NumPy核验目标概率、保存的头参数、内部留出指标与选择数量，原始初始化融合逐值复现；来源、脚本载荷和历史输入哈希未变化。','',
 f'检查点SHA256：`{sha(ckpath)}`。它只是预检读出，不是合格第三模块检查点。','',
 '**最终：INITIALIZATION_PASS；PARTIAL_INTERNAL_TARGET_LEARNABILITY；RELATIVE_USEFULNESS_NOT_PASSED。停止，不自动开展正式融合训练、修改预测器、增加迭代或搜索其他配置。不能据本次极简估计器失败判定整篇PDF无效，也不能凭初始化通过认定第三创新成立。']
 with (H/'可靠性可学习性与初始化核验报告.md').open('x',encoding='utf-8') as f:f.write('\n'.join(report)+'\n')
 save('completion_and_serial_review.json',dict(source_review='PASS hashes, IDs, split and endpoint weights independently verified',logic_review='PASS initial equality is separated from learned utility;15/24 not79 accuracy; no upstream OOF inference',unsupported_claim_review='PASS partial learnability, paper/code/adaptation distinction, sparse class negatives and no independent generalization explicit',decision='STOP_NO_FORMAL_FUSION_TRAINING',input_hashes_unchanged=True,no_extra_fit=True))
 save('execution_log.json',dict(run_command='D:/python/python.exe '+str(H/'run.py'),run_exit_code=0,run_seconds=done['elapsed_seconds'],audit_command='D:/python/python.exe '+str(Path(__file__).resolve()),audit_seconds=time.monotonic()-START,read_files=READS,fit_runs=1,updates=200,only_reliability_parameters=1538,original_model_updates=0,original_model_forward=0,trained_head_dev79_evaluations=0,Test=False,GPU=False,next='STOP'))
 with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for x in sorted(H.iterdir()):
   if x.is_file() and x.name!='SHA256SUMS.txt':f.write(sha(x)+'  '+str(x)+'\n')
  for name,hh in READS.items():
   if Path(name).parent!=H:f.write(hh+'  '+name+'\n')
 print(json.dumps(dict(verification='PASS',initialization='PASS',target_learnability=targetpass,relative_usefulness=relative,stop=True,independent_prediction_max_difference=maxdiff,report=str(H/'可靠性可学习性与初始化核验报告.md')),ensure_ascii=True))
if __name__=='__main__':main()
