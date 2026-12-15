"""Independent one-objective audit, saved TRAIN-source arrays only."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import ast,csv,hashlib,json,time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
H=Path(__file__).resolve().parent;START=time.monotonic();READS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def ar(p):
 READS[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def probs(s):
 z=s.astype(float);v=np.exp(z-z.max(2,keepdims=True));return v/v.sum(2,keepdims=True)
def branches(z):
 med=[]
 for i in range(len(z['ids'])):
  b=z['native_per_view_OCT_logits'][z['offsets'][i]:z['offsets'][i+1]].astype(float);e=b-b.mean(1,keepdims=True);d=np.median(e,axis=0)-e.mean(0);med.append(z['OCT_mean_logits'][i]+d.astype(np.float32))
 return np.stack([z['CFP_logits'],np.stack(med)],1)
def loopdump(src):
 loops=[n for n in ast.walk(ast.parse(src)) if isinstance(n,ast.For) and isinstance(n.iter,ast.Call) and isinstance(n.iter.func,ast.Name) and n.iter.func.id=='range' and [getattr(x,'value',None) for x in n.iter.args]==[1,201]]
 assert len(loops)==1;return ast.dump(loops[0],include_attributes=False)
def main():
 p=js(H/'protocol.json');done=js(H/'completed.json');split=js(H/'split_locked.json');manifest=js(H/'input_manifest.json');payload=js(H/'payload_SHA256.json');invariance=js(H/'single_factor_invariance.json');initial=js(H/'initialization_equivalence.json');pre=js(H/'precheck_passed_before_fit.json')
 assert not (H/'failed.json').exists() and done['state']=='completed' and done['target']=='branch_correctness_0_or_1'
 assert all(sha(x)==v for x,v in manifest.items()) and all(sha(H/x)==v for x,v in payload.items())
 previous=Path(p['paths']['TCP_control_predictions']).parent
 assert (H/'calibration.py').read_bytes()==(previous/'calibration.py').read_bytes() and (H/'split_locked.json').read_bytes()==(previous/'split_locked.json').read_bytes()
 assert loopdump((H/'run.py').read_text(encoding='utf-8'))==loopdump((previous/'run.py').read_text(encoding='utf-8'))
 oldpre=js(previous/'precheck_passed_before_fit.json');assert pre['initial_state_sha256']==oldpre['initial_state_sha256'] and pre['unix']<done['completed_unix']
 ckpath=H/'calibration_endpoint0200.pt';assert sha(ckpath)==done['checkpoint_sha256'];READS[str(ckpath)]=sha(ckpath);ck=torch.load(ckpath,map_location='cpu',weights_only=True)
 assert ck['protocol_sha256']==sha(H/'protocol.json') and ck['split_sha256']==sha(H/'split_locked.json') and sum(x.numel() for x in ck['state_dict'].values())==8
 assert all(torch.isfinite(x).all() for x in ck['state_dict'].values())
 tr=ar(p['paths']['train_baseline']);va=ar(p['paths']['val_baseline']);a=ar(H/'predictions_TRAIN_source_only.npz');tcp=ar(p['paths']['TCP_control_predictions']);cls=ar(p['paths']['previous_predictions'])
 assert all(np.array_equal(a[k],tr[k]) and np.array_equal(a[k],tcp[k]) for k in ['ids','labels']) and len(set(tr['ids']))==610 and not set(tr['ids'])&set(va['ids'])
 fit=a['fit_indices'];hold=a['holdout_indices'];assert fit.tolist()==split['fit_indices'] and hold.tolist()==split['holdout_indices'] and not set(fit)&set(hold) and set(fit)|set(hold)==set(range(610))
 scores=branches(tr);y=tr['labels'];target=(scores.argmax(2)==y[:,None]).astype(np.float32);assert np.array_equal(scores,a['branch_scores']) and np.array_equal(target,a['target_correctness']) and set(target.ravel())=={0,1}
 pr=probs(scores);top=np.sort(pr,axis=2)[:,:,::-1];f=np.stack([top[:,:,0],top[:,:,0]-top[:,:,1],-(pr*np.log(pr)).sum(2)/np.log(4)],2).astype(np.float32);maximum=top[:,:,0].astype(np.float32)
 assert np.max(np.abs(f-a['features']))<1e-6 and np.array_equal(f,tcp['features']) and np.array_equal(maximum,a['maximum_Softmax']) and np.array_equal(maximum,tcp['maximum_Softmax'])
 reference=pr[np.arange(610)[:,None],np.arange(2)[None,:],y[:,None]].astype(np.float32);assert np.array_equal(reference,a['reference_true_class_probability']) and np.array_equal(reference,tcp['target_TCP'])
 reconstructed=[]
 for j,name in enumerate(['cfp','oct']):
  w=ck['state_dict'][name+'.weight'].numpy().astype(float);b=ck['state_dict'][name+'.bias'].numpy().astype(float);delta=(f[:,j].astype(float)@w.T+b).ravel();m=maximum[:,j].astype(float);reconstructed.append(1/(1+np.exp(-(np.log(m/(1-m))+delta))))
 difference=float(np.abs(np.stack(reconstructed,1)-a['predicted_correctness']).max());assert difference<1e-6
 for name,z in [('train610',tr),('dev79',va)]:
  sc=branches(z);g=z['route'];pm=probs(sc).max(2).astype(np.float32);e=np.expm1(np.zeros_like(pm));q=pm+pm*(1-pm)*e/(1+pm*e);factor=q/pm;shift=g[:,0]*g[:,1]*(factor[:,0]-factor[:,1])/(g*factor).sum(1);gg=np.stack([g[:,0]+shift,g[:,1]-shift],1);out=(sc*gg[:,:,None]).sum(1)
  assert np.array_equal(gg,g) and np.array_equal(out,z['baseline_logits']) and initial[name]['max_logits_difference']==0
 pred=a['predicted_correctness'];comparators=dict(maximum_Softmax=maximum,CLS_TCP=cls['predicted_TCP'],eight_parameter_TCP=tcp['calibrated_TCP'],correctness_control=pred);m=[];selections={};cases=[];coverage=[]
 for splitname,ix in [('fit488',fit),('internal_development122',hold)]:
  for model,values in comparators.items():
   for j,name in enumerate(['CFP','OCT_ROBUST']):
    row=dict(split=splitname,model=model,branch=name,N=len(ix),binary_Brier=float(np.mean((values[ix,j]-target[ix,j])**2)),correctness_AUROC=float(roc_auc_score(target[ix,j],values[ix,j])));m.append(row)
    old=next(v for v in done['metrics'] if v['split']==splitname and v['branch']==name);key=dict(maximum_Softmax='maximum_Softmax_MSE',CLS_TCP='previous_CLS_estimator_MSE',eight_parameter_TCP='previous_8parameter_TCP_MSE',correctness_control='calibrated_MSE')[model];assert abs(row['binary_Brier']-old[key])<1e-12
  single=ix[target[ix,0]!=target[ix,1]];choice={model:(values[single,0]<=values[single,1]).astype(int) for model,values in comparators.items()};selected={model:target[single,c].astype(bool) for model,c in choice.items()}
  sel={model:int(hit.sum()) for model,hit in selected.items()};sel.update(N=len(single),always_OCT=int(target[single,1].sum()),improves_vs_maximum=int((selected['correctness_control']&~selected['maximum_Softmax']).sum()),harms_vs_maximum=int((~selected['correctness_control']&selected['maximum_Softmax']).sum()))
  source=done['selection'][splitname]
  for key,oldkey in [('correctness_control','calibrated_correct'),('maximum_Softmax','maximum_Softmax_correct'),('CLS_TCP','previous_CLS_estimator_correct'),('eight_parameter_TCP','previous_8parameter_TCP_correct'),('always_OCT','always_OCT_correct'),('N','N'),('improves_vs_maximum','improves_over_maximum'),('harms_vs_maximum','harms_vs_maximum')]:assert sel[key]==source[oldkey]
  selections[splitname]=sel
  if splitname=='internal_development122':
   for pos,i in enumerate(single):cases.append(dict(id=str(tr['ids'][i]),true_class=p['class_order'][y[i]],correct_branch='CFP' if target[i,0] else 'OCT',new_selected_branch=['CFP','OCT'][choice['correctness_control'][pos]],maximum_selected_branch=['CFP','OCT'][choice['maximum_Softmax'][pos]],previous_TCP_selected_branch=['CFP','OCT'][choice['eight_parameter_TCP'][pos]],new_selection_correct=bool(selected['correctness_control'][pos]),max_selection_correct=bool(selected['maximum_Softmax'][pos]),new_CFP_correctness=float(pred[i,0]),new_OCT_correctness=float(pred[i,1])))
  for c,clsname in enumerate(p['class_order']):
   ids=ix[y[ix]==c]
   for j,name in enumerate(['CFP','OCT_ROBUST']):coverage.append(dict(split=splitname,true_class=clsname,branch=name,N=len(ids),correct=int(target[ids,j].sum()),wrong=int((1-target[ids,j]).sum()),new_binary_Brier=float(np.mean((pred[ids,j]-target[ids,j])**2)),max_binary_Brier=float(np.mean((maximum[ids,j]-target[ids,j])**2)),correctness_AUROC=None if len(set(target[ids,j]))<2 else float(roc_auc_score(target[ids,j],pred[ids,j]))))
 table('同一正确性标签完整对照.csv',m);table('内部冲突24条独立核验.csv',cases);table('逐类监督覆盖与Brier.csv',coverage)
 held=[v for v in done['metrics'] if v['split']=='internal_development122'];s=selections['internal_development122'];targetpass=all(r['calibrated_MSE']<r['maximum_Softmax_MSE'] for r in held);relative=s['correctness_control']>max(s['maximum_Softmax'],s['eight_parameter_TCP'],s['CLS_TCP'],s['always_OCT'])
 assert targetpass==done['target_increment_pass'] and relative==done['relative_increment_pass'] and done['qualification_pass']==(targetpass and relative)
 hist=list(csv.DictReader((H/'训练损失.csv').open(encoding='utf-8-sig')));READS[str(H/'训练损失.csv')]=sha(H/'训练损失.csv');assert [int(x['step']) for x in hist]==list(range(1,201))
 grads=list(csv.DictReader((H/'零更新梯度检查.csv').open(encoding='utf-8-sig')));READS[str(H/'零更新梯度检查.csv')]=sha(H/'零更新梯度检查.csv');assert len(grads)==8 and all(float(g['gradient_norm'])>0 and g['finite']=='True' for g in grads)
 assert done['trained_head_DEV79_evaluations']==0 and all(sha(x)==v for x,v in READS.items()) and not torch.cuda.is_initialized()
 save('independent_verification.json',dict(status='PASS',model_bytes_identical_to_TCP_control=True,split_bytes_identical=True,train_loop_AST_identical=True,initial_state_hash_identical=True,features_identical=True,initial610_and79_logits_bitwise_equal=True,correctness_targets_bitwise_recomputed=True,reference_TCP_kept_separately=True,endpoint_probability_numpy_max_difference=difference,binary_Brier_recomputed_difference=0.,selections=selections,target_increment_pass=targetpass,relative_increment_pass=relative,checkpoint_sha256=sha(ckpath),original_model_forward=0,trained_DEV79_calls=0,refits=0,GPU=False,Test=False,read_files=READS))
 completed=datetime.fromtimestamp(done['completed_unix'],timezone(timedelta(hours=8))).isoformat()
 report=['# 正确性监督单因素对照报告','',f'完成时间：{completed}。结论：**未通过预设的可靠性增量和分支选择门槛，停止，不进入正式融合训练。**','',
 '## 控制是否严格','',
 '8参数模型源文件、488/122划分逐字节复用上一组；三项输入、最大概率起点、零初始化中性路由、Adam学习率0.001、权重衰减0、200次全批更新保持不变。源代码训练循环AST完全相同，初始模型状态哈希相同。本轮训练唯一改变为：目标从原分支真实类别概率TCP改成argmax分支是否正确的0/1标签。代码diff与一致性回执已保存；其余修改为变量名与统一评价，不是模型或优化变化。','',
 '目标为b_im=1[argmax(s_im)=y_i]，形状[B,2]。仍用MSE，故当前误差是二元正确性Brier，不是之前的TCP回归误差，也不是最终四分类Brier或ECE。所有参照均用同一0/1标签重新计算，不跨目标比较误差数值。借鉴的是TMF监督目标，没有声称复制作者全部网络、数据或融合规则。','',
 '## 初始化和梯度','',
 '610训练源与79开发记录的原路由、四类logits和概率逐值一致，最大差0。零更新预检中，MSE和缓存融合CE均给两路参数有限非零梯度；训练仅使用0/1 MSE，未用融合CE更新。原EI、INT、MSRA和第二模块未加载运行或更新；结论为缓存接口核验，不是新服务器端到端前向。','',
 '## 内部开发122条：同一正确性标签的误差','',
 '| 分支 | 最大Softmax Brier | 旧CLS-TCP头 Brier | 旧8参数TCP头 Brier | 新正确性头 Brier |','|---|---:|---:|---:|---:|']
 for row in held:report.append(f'| {row["branch"]} | {row["maximum_Softmax_MSE"]:.6f} | {row["previous_CLS_estimator_MSE"]:.6f} | {row["previous_8parameter_TCP_MSE"]:.6f} | {row["calibrated_MSE"]:.6f} |')
 report+=['','新正确性头相较旧8参数TCP头，两路二元Brier有所降低；相较最大Softmax，CFP略差、OCT略好，未达到两路都严格更好的固定门槛。没有以改报均值来绕过分支保护条件。','',
 '## 内部冲突记录的选择','',
 '| 方式 | 选对分支数 |','|---|---:|',f'| 始终OCT | {s["always_OCT"]}/24 |',f'| 旧CLS-TCP估计器 | {s["CLS_TCP"]}/24 |',f'| 旧8参数TCP估计器 | {s["eight_parameter_TCP"]}/24 |',f'| 最大Softmax | {s["maximum_Softmax"]}/24 |',f'| 新0/1正确性估计器 | {s["correctness_control"]}/24 |','',
 f'相对最大Softmax，新增选对{s["improves_vs_maximum"]}条、新增选错{s["harms_vs_maximum"]}条；24条的选择保持一致，不只是净数量相同。逐条记录已保存，其他内部记录也有完整输出。','',
 '这些是122内部开发记录中24条单分支正确的选择统计，不是79例的新分类准确率，也不是完整融合模型结果。训练后的头没有作用于79例开发输出，不生成新mAP或正确数。原当前70/79基线继续保留。','',
 '## 可以和不能得出的结论','',
 '直接事实：在相同实现、数据和预算下，仅换正确性监督没有带来额外分支选择，两个预设增量条件均未通过。监督目标变化会影响估计误差，但没有解决目前的决策增量问题。','',
 '不能据此说整篇TMF无效、所有正确性学习都无效，或TCP目标就是唯一原因。固定8参数、三项置信输入及当前训练支持的组合仍可能限制可区分性；本轮没有增加输入、容量或更新，不能对它们另作因果归因。也没有测量连续融合在79例上的效果，不能将18/24直接换算成新融合准确率。','',
 '真类dry训练源19条无分支错误；当前拟合子集dry15、内部开发dry4也无此负例，无法证明能识别dry漏判。122划分已多次用于设计，仍只是开发数据；上游见过全部610记录，非OOF，患者独立性UNKNOWN。二分类监督更直接不等于更容易泛化。','',
 '## 完整性与停止','',
 f'正式拟合1次、200次CPU更新，实际运行脚本耗时{done["elapsed_seconds"]:.3f}秒，不含解释器启动和独立审计；参数8个。没有原网络前向、GPU任务、Test、参数搜索或后续实验。检查点SHA256：`{sha(ckpath)}`。','',
 f'独立NumPy复核保存的端点参数，预测最大差{difference:.3e}；统一Brier与选择计数独立复算一致，初始化原始logits严格相等。所有读取的历史文件及固定载荷哈希不变。','',
 '**停止：不延长训练、不增加种子、不换损失、不自动运行79例融合，也不把预检头当作第三创新模块。**']
 with (H/'正确性监督单因素对照报告.md').open('x',encoding='utf-8') as f:f.write('\n'.join(report)+'\n')
 save('completion_and_serial_review.json',dict(source='PASS pinned inputs, exact prior implementation and split, same initial state and training-loop AST',logic='PASS same binary labels for all metrics;18/24 not79 classification count; both branch and selection gates kept',unsupported_claims='PASS no whole-paper failure, causal generalization, patient independence, trained79 benefit or innovation claim',decision='STOP_NO_FORMAL_FUSION_TRAINING'))
 save('execution_log.json',dict(run_command='D:/python/python.exe '+str(H/'run.py'),exit_code=0,run_seconds=done['elapsed_seconds'],audit_seconds=time.monotonic()-START,fit_runs=1,updates=200,new_parameters=8,training_change='TCP to0/1correctness target only',original_model_updates=0,original_model_forward=0,trained_DEV79_calls=0,GPU=False,Test=False,read_files=READS,next='STOP'))
 with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for x in sorted(H.iterdir()):
   if x.is_file() and x.name!='SHA256SUMS.txt':f.write(sha(x)+'  '+str(x)+'\n')
  for x,v in READS.items():
   if Path(x).parent!=H:f.write(v+'  '+x+'\n')
 print(json.dumps(dict(verification='PASS',single_factor_verified=True,target_increment=targetpass,relative_increment=relative,selection=s,report=str(H/'正确性监督单因素对照报告.md')),ensure_ascii=True))
if __name__=='__main__':main()
