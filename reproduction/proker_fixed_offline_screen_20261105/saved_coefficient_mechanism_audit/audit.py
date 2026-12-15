"""Decompose the one saved solution. No solve, refit, counterfactual or model."""
from pathlib import Path
import csv,hashlib,json,time
import numpy as np
import torch

H=Path(__file__).resolve().parent;P=H.parent;START=time.monotonic();READS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):
 READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def arr(p):
 READS[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def dump(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
 protocol=js(P/'protocol.json');source=js(P/'input_manifest.json');done=js(P/'completed.json');verified=js(P/'independent_verification.json')
 assert all(sha(k)==v for k,v in source.items()) and verified['status']=='PASS'
 assert sha(P/'kernel_solution.pt')==done['checkpoint_sha256'];READS[str(P/'kernel_solution.pt')]=sha(P/'kernel_solution.pt')
 ck=torch.load(P/'kernel_solution.pt',map_location='cpu',weights_only=True);g=ck['coefficients'].numpy();t=ck['scale'];beta=ck['beta']
 tr=arr(protocol['paths']['train_features']);va=arr(protocol['paths']['val_features']);tb=arr(protocol['paths']['train_baseline']);vb=arr(protocol['paths']['val_baseline']);out=arr(P/'candidate_predictions.npz')
 assert ck['support_ids']==tr['ids'].tolist() and np.array_equal(tr['ids'],tb['ids']) and np.array_equal(tr['labels'],tb['labels'])
 assert all(np.array_equal(out[k],va[k]) for k in ['ids','labels']) and np.array_equal(vb['baseline_logits'],out['baseline_logits'])
 x=np.concatenate([tr['cfp'],tr['oct_mean']],1).astype(np.float64);x/=np.linalg.norm(x,axis=1,keepdims=True)
 q=np.concatenate([va['cfp'],va['oct_mean']],1).astype(np.float64);q/=np.linalg.norm(q,axis=1,keepdims=True)
 cos=q@x.T;k=np.exp(-beta*(1-cos));correction=t*k@g
 original=out['baseline_logits'];candidate=out['candidate_logits'];assert np.array_equal((original.astype(np.float64)+correction).astype(np.float32),candidate)
 y=va['labels'];ty=tr['labels'];b=original.argmax(1);c=candidate.argmax(1);names=protocol['class_order'];fixed=(b!=y)&(c==y);new=(b==y)&(c!=y);unchanged_correct=(b==y)&(c==y);still_wrong=(b!=y)&(c!=y)
 # NN and kernel mass are descriptive geometry only, not new classifiers.
 nearest=cos.argmax(1);nearest_label=ty[nearest];nearest_same=nearest_label==y
 ess=k.sum(1)**2/(k*k).sum(1);rows=[];contributions=[];mass=[]
 for i in range(79):
  true=int(y[i]);wrong=int(np.argmax(np.where(np.arange(4)==true,-np.inf,candidate[i])));margin0=float(original[i,true]-original[i,wrong]);delta=float(correction[i,true]-correction[i,wrong]);margin1=float(candidate[i,true]-candidate[i,wrong])
  state='new_error' if new[i] else 'corrected' if fixed[i] else 'unchanged_correct' if unchanged_correct[i] else 'still_wrong'
  r=dict(id=str(va['ids'][i]),true_class=names[true],baseline_pred=names[b[i]],candidate_pred=names[c[i]],status=state,K=int(va['candidate_counts'][i]),nearest_support_id=str(tr['ids'][nearest[i]]),nearest_support_class=names[nearest_label[i]],nearest_support_same_class=bool(nearest_same[i]),nearest_cosine=float(cos[i,nearest[i]]),max_same_class_cosine=float(cos[i,ty==true].max()),max_other_class_cosine=float(cos[i,ty!=true].max()),raw_positive_kernel_ESS=float(ess[i]),strongest_candidate_wrong_class=names[wrong],baseline_true_minus_competitor=margin0,correction_true_minus_competitor=delta,candidate_true_minus_competitor=margin1,correction_norm=float(np.linalg.norm(correction[i])))
  group_total=np.zeros(4)
  for j,name in enumerate(names):
   part=t*k[i,ty==j]@g[ty==j];group_total+=part
   contrib=dict(id=str(va['ids'][i]),true_class=names[true],status=state,source_support_class=name,support_count=int((ty==j).sum()),competitor=names[wrong],true_minus_competitor_contribution=float(part[true]-part[wrong]))
   for z,zname in enumerate(names):contrib[zname+'_logit_contribution']=float(part[z])
   contributions.append(contrib);r['margin_contribution_from_'+name]=contrib['true_minus_competitor_contribution']
   mass.append(dict(id=str(va['ids'][i]),true_class=names[true],status=state,source_support_class=name,support_count=int((ty==j).sum()),mean_cosine=float(cos[i,ty==j].mean()),mean_kernel_similarity=float(k[i,ty==j].mean()),raw_kernel_mass_share=float(k[i,ty==j].sum()/k[i].sum())))
  assert np.allclose(group_total,correction[i],atol=1e-12,rtol=0)
  assert abs((margin0+delta)-margin1)<2e-6
  rows.append(r)
 table('79例相似度与分数边界.csv',rows);table('固定核修正按支持类别分解.csv',contributions);table('原始核相似度与类别数量.csv',mass)
 groups={}
 for label,mask in [('all',np.ones(79,dtype=bool)),('new_errors',new),('corrected',fixed),('unchanged_correct',unchanged_correct),('still_wrong',still_wrong)]:
  groups[label]=dict(N=int(mask.sum()),nearest_training_class_matches_truth=int((nearest_same&mask).sum()),nearest_training_class_differs_truth=int((~nearest_same&mask).sum()),median_kernel_ESS=float(np.median(ess[mask])),median_correction_norm=float(np.median(np.linalg.norm(correction[mask],axis=1))))
 byclass=[]
 for j,name in enumerate(names):
  ix=y==j;selected=[r for r in rows if r['true_class']==name and r['status']=='new_error']
  byclass.append(dict(class_name=name,train_support=int((ty==j).sum()),N=int(ix.sum()),new_errors=int((ix&new).sum()),corrected=int((ix&fixed).sum()),new_error_nearest_same=sum(r['nearest_support_same_class'] for r in selected),mean_actual_correction_margin_from_wet_support=None if not selected else float(np.mean([r['margin_contribution_from_wet_amd'] for r in selected]))))
 # Existing mean vs median paths only; no alternative kernel or predictions.
 mismatch=[]
 for split,z in [('train',tb),('val',vb)]:
  a=z['native_mean_logits'];bb=z['baseline_logits'];yy=z['labels'];counts=z['counts'];mask=counts==1
  assert np.array_equal(a[mask],bb[mask])
  mismatch.append(dict(split=split,N=len(yy),multi_OCT=int((~mask).sum()),K1_mean_median_logits_exact=True,records_with_any_score_difference=int(np.any(a!=bb,axis=1).sum()),prediction_disagreements=int((a.argmax(1)!=bb.argmax(1)).sum()),max_abs_logit_difference=float(np.abs(a-bb).max()),median_record_difference_norm=float(np.median(np.linalg.norm(a-bb,axis=1)))))
 table('既有均值与稳健读出差异.csv',mismatch)
 one_new=int((new&(va['candidate_counts']==1)).sum());multi_new=int((new&(va['candidate_counts']>1)).sum())
 numeric=dict(groups=groups,classes=byclass,existing_readout_differences=mismatch,new_errors_single_OCT=one_new,new_errors_multi_OCT=multi_new,actual_correction_reproduced_bitwise=True,fit_count=0,optimizer=0,backward=0,model_forward=0,alternative_configs=0,Test=False,GPU=False,all_input_hashes_unchanged=all(sha(f)==h for f,h in READS.items()))
 assert numeric['all_input_hashes_unchanged'] and not torch.cuda.is_initialized();dump('results.json',numeric)
 out_lines=['# 三项退化假设的现有系数只读核查','',
 '**范围**：只分析已保存的唯一核解和610训练、79开发记录。没有重新求解、拟合、平衡、缩放、改特征或生成其他配置。真实标签仅用于事后分组；近邻类别、原始核权重和实际带符号贡献分开统计。','',
 '## 1. 相似不等于类别可靠性','',
 f'新增9例错误中，最近训练特征与真类一致的有{groups["new_errors"]["nearest_training_class_matches_truth"]}例，不一致的有{groups["new_errors"]["nearest_training_class_differs_truth"]}例。因此不能把全部新错解释为“最近邻就是错类”。余弦相似度仅描述已有CLS的几何关系，不能证明病灶对应或可靠性。','',
 f'原始正核相似度的有效支持数定义为(Σk)²/Σk²，79例中位数为{groups["all"]["median_kernel_ESS"]:.2f}/610。它是核分布的描述性浓度，**不是注意力权重、独立患者数或实际有符号影响力**。实际输出使用全部支持的带符号系数，并非简单的最近邻投票。','',
 '## 2. 类别数量与实际贡献必须分开','',
 '训练记录数155/19/144/292不均衡是事实。原始核质量较大不等于实际将预测推向该类，因为Γ可正可负、还拟合了原基准的残差。对每条记录固定当前最终最强错误类r，分解δ_true−δ_r=Σ_supportclass tΣ_j k_ij(Γ_j,true−Γ_j,r)，四组相加严格等于原修正。逐样本分解见CSV。负值表示在当前系数下压低真类对该竞争类的边界；不等于删除该类支持后重新拟合也会有同样影响。','',
 '| 新增错误ID | 真类 | 竞争类 | 原边界 | 修正边界 | no支持 | dry支持 | PCV支持 | wet支持 |','|---|---|---|---:|---:|---:|---:|---:|---:|']
 for r in rows:
  if r['status']=='new_error':out_lines.append('| '+r['id']+' | '+r['true_class']+' | '+r['strongest_candidate_wrong_class']+' | '+' | '.join(f'{r[key]:+.4f}' for key in ['baseline_true_minus_competitor','correction_true_minus_competitor','margin_contribution_from_no_amd','margin_contribution_from_dry_amd','margin_contribution_from_pcv','margin_contribution_from_wet_amd'])+' |')
 out_lines+=['','这些是固定解的算术来源，不是类别数量的因果实验。未做均衡支持或独立留出对照，不能确认不均衡是唯一或主因；尤其不能用dry只有19例解释全部PCV退化。','',
 '## 3. 表示差异与尺度差异','',
 f'核特征为CFP CLS＋OCT均值CLS，而残差基准分数为稳健读出。已有VAL均值与稳健分数在{mismatch[1]["records_with_any_score_difference"]}条记录不同，预测不同{mismatch[1]["prediction_disagreements"]}条；单OCT记录两者逐值相等。新增9例错误中{one_new}例单OCT、{multi_new}例多OCT。故多OCT的均值/稳健表示差异不能单独解释全部新错；CLS几何与最终读出不等价的问题仍存在。','',
 f'训练尺度t={t:.12f}为启动前固定规则得到，没有根据VAL调节。按原系数重算修正逐值复现保存输出，说明不存在忘记还原或重复乘尺度的实现错误。但是一次全局尺度匹配并不保证每条记录的修正幅度适合；它也不保证原本正确的类别边界受到保护。全部新增错误均可从上表的原正边界加负修正后变负直接复算。','',
 '没有更换t、核宽度、支持数量或表示；因此只能确认该固定适配下的越界过程，不能证明换尺度一定能补救。','',
 '## 结论与停止','',
 '最明确的事实是：当前核残差对原决策边界进行了不受保护的有符号修正，2次纠错不足以抵消9次破坏。相似性、类别数量和表示/尺度分别是需要检验的竞争性解释；不能凭一次结果给三者排出因果主次。新增近邻统计和按支持类贡献可排除部分过度简化解释，但不构成新规则、修复或独立验证。','',
 '79例是反复使用的开发集，训练支持非OOF，患者独立性UNKNOWN。到此停止，不训练、不调参、不访问Test。']
 with (H/'三项假设只读核查报告.md').open('x',encoding='utf-8') as f:f.write('\n'.join(out_lines)+'\n')
 dump('execution_log.json',dict(command='D:/python/python.exe '+str(Path(__file__).resolve()),seconds=time.monotonic()-START,input_files=READS,new_fits=0,new_candidate_evaluations=0,model_forward=0,Test=False,status='COMPLETE_STOP',source_review='PASS: pinned hashes/IDs and saved coefficient source checked',logic_review='PASS: group sums equal saved correction; positive similarity mass separated from signed coefficients; K1 counterexamples checked',unsupported_claim_review='PASS: no causal ranking, patient-independence, correction-rule or efficacy claim'))
 with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for x in sorted(H.iterdir()):
   if x.is_file() and x.name!='SHA256SUMS.txt':f.write(sha(x)+'  '+str(x)+'\n')
  for path,h in sorted(READS.items()):f.write(h+'  '+path+'\n')
 print(json.dumps(numeric,ensure_ascii=True))

if __name__=='__main__':main()
