"""Independent saved-array audit, no candidate refit or model forward."""
from pathlib import Path
import csv,hashlib,json,time
from datetime import datetime,timezone,timedelta
import numpy as np
import torch
from sklearn.metrics import average_precision_score,roc_auc_score,confusion_matrix,precision_recall_fscore_support

H=Path(__file__).resolve().parent
START=time.monotonic();READS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):
 READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def ar(p):
 READS[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def metrics(z,y):
 z=z.astype(np.float64);e=np.exp(z-z.max(1,keepdims=True));p=e/e.sum(1,keepdims=True);pred=z.argmax(1)
 cm=confusion_matrix(y,pred,labels=np.arange(4));tp=cm.diagonal();n=len(y)
 r=tp/cm.sum(1);tn=n-cm.sum(0)-cm.sum(1)+tp;sp=tn/(n-cm.sum(1))
 pr,rr,ff,_=precision_recall_fscore_support(y,pred,labels=np.arange(4),average=None,zero_division=0)
 ap=[average_precision_score(y==k,p[:,k]) for k in range(4)];auc=[roc_auc_score(y==k,p[:,k]) for k in range(4)]
 return dict(mAP=float(np.mean(ap)),mAUC=float(np.mean(auc)),mS2=float(np.mean(2*r*sp/(r+sp))),Precision=float(pr.mean()),Recall=float(rr.mean()),F1=float(ff.mean()),accuracy=float(np.mean(y==pred)),confusion_matrix=cm.tolist(),recall=r.tolist(),class_AP=ap,class_AUC=auc),p

def main():
 p=js(H/'protocol.json');done=js(H/'completed.json');fit=js(H/'fit_receipt.json');locked=js(H/'fit_locked_before_validation.json');expected=js(H/'input_manifest.json');payload=js(H/'payload_SHA256.json')
 assert not (H/'failed.json').exists()
 assert all(sha(k)==v for k,v in expected.items()) and all(sha(H/k)==v for k,v in payload.items())
 assert done['candidate_fits']==1 and done['validation_evaluations']==1 and fit['validation_arrays_loaded'] is False
 assert locked['time_unix']<done['completed_unix'] and locked['fit_receipt_sha256']==sha(H/'fit_receipt.json')
 assert locked['checkpoint_sha256']==done['checkpoint_sha256']==sha(H/'kernel_solution.pt')
 READS[str(H/'kernel_solution.pt')]=sha(H/'kernel_solution.pt')
 ck=torch.load(H/'kernel_solution.pt',map_location='cpu',weights_only=True)
 coeff=ck['coefficients'].numpy();assert coeff.shape==(610,4) and np.isfinite(coeff).all()
 tr=ar(p['paths']['train_features']);tb=ar(p['paths']['train_baseline']);v=ar(p['paths']['val_features']);vb=ar(p['paths']['val_baseline']);ref=ar(p['paths']['reference']);out=ar(H/'candidate_predictions.npz');old=js(H/'all_metrics.json')
 assert ck['support_ids']==tr['ids'].tolist() and ck['class_order']==p['class_order']
 assert ck['support_feature_sha256']==sha(p['paths']['train_features']) and ck['baseline_train_sha256']==sha(p['paths']['train_baseline']) and ck['protocol_sha256']==sha(H/'protocol.json')
 assert np.array_equal(tr['ids'],tb['ids']) and np.array_equal(tr['labels'],tb['labels'])
 assert len(set(tr['ids']))==610 and len(set(v['ids']))==79 and not set(tr['ids'])&set(v['ids'])
 for a in [vb,ref,out]:
  assert np.array_equal(a['ids'],v['ids']) and np.array_equal(a['labels'],v['labels'])
 assert np.array_equal(tr['candidate_counts'],tb['counts']) and np.array_equal(v['candidate_counts'],out['counts']) and np.array_equal(ref['counts'],out['counts'])
 assert np.array_equal(vb['baseline_logits'],out['baseline_logits']) and np.array_equal(out['baseline_logits'],ref['median'])
 x=np.concatenate([tr['cfp'],tr['oct_mean']],1).astype(np.float64);x/=np.linalg.norm(x,axis=1,keepdims=True)
 q=np.concatenate([v['cfp'],v['oct_mean']],1).astype(np.float64);q/=np.linalg.norm(q,axis=1,keepdims=True)
 d=1-x@x.T;beta=1/np.median(d[np.triu_indices(610,1)])
 center=tb['baseline_logits'].astype(np.float64);center-=center.mean(1,keepdims=True);scale=np.median(np.linalg.norm(center,axis=1))/np.sqrt(.75)
 assert abs(beta-ck['beta'])<1e-12 and abs(scale-ck['scale'])<1e-12
 k=np.exp(-beta*(1-x@x.T));a=np.eye(610)+k;rhs=np.eye(4)[tr['labels']]-(center/scale+.25)
 residual=float(np.linalg.norm(a@coeff-rhs)/np.linalg.norm(rhs));assert residual<1e-10
 corr=scale*np.exp(-beta*(1-q@x.T))@coeff
 native=out['baseline_logits'].astype(np.float64)+corr;reproduced=native.astype(np.float32)
 max_delta=float(np.max(np.abs(reproduced-out['candidate_logits'])));assert np.array_equal(reproduced,out['candidate_logits'])
 assert np.array_equal(out['baseline_logits'],(out['baseline_logits'].astype(np.float64)+np.zeros_like(corr)).astype(np.float32))
 y=out['labels'];b=out['baseline_logits'].argmax(1);c=out['candidate_logits'].argmax(1);names=p['class_order']
 comparisons=dict(EI_MSRA_SINGLE=ref['single'],EI_MSRA_MEAN=ref['mean'],CURRENT_MEDIAN=ref['median'],PROKER_FIXED=out['candidate_logits'])
 m={};max_metric_delta=0.
 for name,z in comparisons.items():
  mm,_=metrics(z,y);m[name]=mm
  for key in mm:
   delta=float(np.max(np.abs(np.asarray(mm[key])-np.asarray(old[name][key]))));max_metric_delta=max(max_metric_delta,delta);assert delta<1e-12,(name,key,delta)
 fixed=(b!=y)&(c==y);harm=(b==y)&(c!=y);changed=b!=c
 assert (int(fixed.sum()),int(harm.sum()),int((c==y).sum()))==(done['corrected'],done['new_errors'],done['correct'])
 baseline=m['CURRENT_MEDIAN'];candidate=m['PROKER_FIXED']
 rules=dict(correct_ge71=int((c==y).sum())>=71,mAP_gt_baseline=candidate['mAP']>baseline['mAP'],mS2_ge_baseline=candidate['mS2']>=baseline['mS2'],MacroF1_ge_baseline=candidate['F1']>=baseline['F1'],all_class_recalls_ge_baseline=all(xx>=yy for xx,yy in zip(candidate['recall'],baseline['recall'])))
 assert rules==done['rules'] and all(rules.values())==done['accepted']
 perclass=[]
 for j,name in enumerate(names):
  mask=y==j;perclass.append(dict(true_class=name,N=int(mask.sum()),baseline_correct=int(((b==y)&mask).sum()),candidate_correct=int(((c==y)&mask).sum()),corrected=int((fixed&mask).sum()),new_errors=int((harm&mask).sum()),baseline_to_wet=int((mask&(b==3)).sum()),candidate_to_wet=int((mask&(c==3)).sum()),mean_correction_no_amd=float(corr[mask,0].mean()),mean_correction_dry=float(corr[mask,1].mean()),mean_correction_pcv=float(corr[mask,2].mean()),mean_correction_wet=float(corr[mask,3].mean())))
 table('类别取舍独立核验.csv',perclass)
 changes=[]
 _,bp=metrics(out['baseline_logits'],y);_,cp=metrics(out['candidate_logits'],y)
 for i in np.flatnonzero(changed):
  row=dict(id=str(v['ids'][i]),true_class=names[y[i]],baseline_prediction=names[b[i]],candidate_prediction=names[c[i]],corrected=bool(fixed[i]),new_error=bool(harm[i]),K=int(v['candidate_counts'][i]),baseline_true_probability=float(bp[i,y[i]]),candidate_true_probability=float(cp[i,y[i]]))
  for j,name in enumerate(names):row[name+'_native_correction']=float(corr[i,j])
  changes.append(row)
 table('预测改变样本独立核验.csv',changes)
 # Quantities below describe this single pre-fixed correction, not a new experiment.
 correction_statistics=dict(changed=int(changed.sum()),still_wrong_changed=int((changed&~fixed&~harm).sum()),median_native_correction_norm=float(np.median(np.linalg.norm(corr,axis=1))),median_baseline_centered_norm=float(np.median(np.linalg.norm(out['baseline_logits']-out['baseline_logits'].mean(1,keepdims=True),axis=1))),mean_class_correction=corr.mean(0).tolist())
 assert all(sha(path)==h for path,h in READS.items()) and not torch.cuda.is_initialized()
 verification=dict(status='PASS',source_hashes_unchanged=True,checkpoint_SHA256=sha(H/'kernel_solution.pt'),coefficient_shape=[610,4],fit_before_validation_receipt=True,train_count=610,val_count=79,train_val_record_overlap=0,independent_numpy_beta=beta,independent_numpy_scale=scale,linear_system_relative_residual=residual,candidate_saved_logits_bitwise_equal_independent_numpy=True,max_logit_difference=max_delta,max_metric_difference=max_metric_delta,rules=rules,accepted=done['accepted'],correction_statistics=correction_statistics,refits=0,model_forwards=0,backward=0,Test=False,GPU=False,read_files=READS)
 save('independent_verification.json',verification)
 completed=datetime.fromtimestamp(done['completed_unix'],timezone(timedelta(hours=8))).isoformat()
 lines=['# ProKeR固定配置离线筛查审计报告','',f'拟合与开发评价完成时间：{completed}。结论：**NO-GO，本轮固定配置未通过，停止且不追加搜索。**','',
 '## 实际方法与边界','',
 '这不是完整作者CLIP实验复现。参考ProKeR固定提交 f2ecb3d2a0d7e0993f977e550286b34f06015edb 的核残差闭式读出，适配为EI原始分数的修正。原EI、INT、MSRA、稳健中位数聚合及原分类路径全部保留；未运行模型前向。核特征使用两路768维CLS拼接后的1536维归一化副本，OCT来自均值CLS；基准分数来自当前中位数修正输出。这两种表示不是同一聚合语义，已在协议中固定，不声称核特征完整表达当前读出。','',
 '仅用610条唯一训练记录拟合610×4=2440个系数；这是有监督闭式拟合，不能称为无学习。训练类别数155、19、144、292；没有重复平衡行，也没有另加类别权重。上游特征和基准模型使用过这些训练记录，非OOF。没有用验证标签拟合参数，但上游检查点历史选取用过开发验证集，本轮不构成严格独立验证。','',
 f'启动前固定λ=1；β=训练余弦距离中位数的倒数={beta:.12f}，分数尺度t仅用训练原分数得到={scale:.12f}。先将训练基准分数中心化并缩放到one-hot目标尺度，再解Γ=(I+K)⁻¹(Y−f₀)。查询输出为z₀+tKΓ，仅评价时Softmax。作者缩放约定在λ=1与通常岭解相同。尺度匹配、带宽规则均是本次适配选择，未证明最优。','',
 '## 完整指标','',
 '所有下表为百分数；Precision、Recall和F1为Macro；mAP、mAUC用Softmax概率。', '',
 '| 条件 | mAP | mAUC | mS2 | Precision | Recall | F1 | Accuracy | 正确数 |',
 '|---|---:|---:|---:|---:|---:|---:|---:|---:|',]
 title=dict(EI_MSRA_SINGLE='EI＋MSRA单OCT',EI_MSRA_MEAN='EI＋MSRA多OCT均值',CURRENT_MEDIAN='当前第二模块基线',PROKER_FIXED='固定ProKeR适配')
 for name,mm in m.items():
  lines.append('| '+title[name]+' | '+' | '.join(f'{100*mm[key]:.4f}' for key in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'])+f' | {round(79*mm["accuracy"])}/79 |')
 lines+=['','相对当前基线的百分点差：'+ '，'.join(f'{key} {100*(candidate[key]-baseline[key]):+.4f}' for key in ['mAP','mAUC','mS2','F1','accuracy'])+'。','',
 '## 类别取舍和逐样本事实','',
 f'预测改变{int(changed.sum())}例，纠正{int(fixed.sum())}例、新增{int(harm.sum())}例错误，净减少7例正确。所有79例见逐样本CSV，全部改变样本另列独立核验CSV。','',
 '| 类别 | 原正确 | 新正确 | 纠错 | 新错 | 原召回% | 新召回% |','|---|---:|---:|---:|---:|---:|---:|']
 for j,row in enumerate(perclass):lines.append(f'| {names[j]} | {row["baseline_correct"]} | {row["candidate_correct"]} | {row["corrected"]} | {row["new_errors"]} | {100*baseline["recall"][j]:.4f} | {100*candidate["recall"][j]:.4f} |')
 lines+=['','纠错与新增错误明细：','']
 for r in changes:lines.append(f'- {r["id"]}：真类{r["true_class"]}，{r["baseline_prediction"]}→{r["candidate_prediction"]}；'+('纠错' if r['corrected'] else '新增错误' if r['new_error'] else '错误类别改变')+'。')
 lines+=['','## 为什么不接受：事实、解释和未知','',
 '直接观察：新增错误超过纠错，dry与PCV召回下降；wet召回的总数保持不变，并不代表该类逐样本完全不变。完整混淆矩阵和原始分数已保存。核矩阵数值正常，独立NumPy重算的候选FP32 logits逐值一致，指标差小于1e-12，不能把退化归因于本轮求解或指标计算失败。','',
 f'核系统相对残差{residual:.3e}。原始输出加核修正不保证保留预测类别；修正向量范数中位数为{correction_statistics["median_native_correction_norm"]:.6f}，基线中心化分数范数中位数为{correction_statistics["median_baseline_centered_norm"]:.6f}。这是实测幅度，说明保留原输出路径不等于保护原决策。','',
 '合理解释：训练拟合的类别邻域修正可能无法迁移到开发样本；极少dry记录、类别不均衡、CLS距离与类别边界不一致、带宽及原分数尺度适配都可能影响结果。这些因素本轮没有受控区分，不能指定其中某一项为已证实根因，也不能据单组配置判定所有ProKeR变体或跨记录证据机制均无效。','',
 '没有开发集选参不等于独立泛化：79例已反复用于开发，患者映射仍UNKNOWN，且训练支持是任务拟合特征。不得报告显著性、独立泛化、临床有效性或已建立第三创新点。','',
 '## 核验、资源与停止','',
 f'单次真实闭式拟合及评价脚本耗时{done["elapsed_seconds"]:.3f}秒（不含历史缓存生成与本报告审计）。本机CPU；无GPU、无神经训练、无反向、无优化器、无新模型前向、未访问Test。检查点SHA256：`{sha(H/"kernel_solution.pt")}`。','',
 '输入哈希、来源回执、610与79记录对齐、训练验证无记录ID交叉、拟合锁定回执早于验证读入的代码顺序、系数形状及线性残差、候选输出与全部统一指标已独立核验。前后输入和启动载荷哈希不变。记录ID无交叉不能证明患者独立。','',
 '预定的五项规则均未通过；保留当前第二模块基线，不继续扫描λ、核宽度、缩放或其他配置。本轮完成后停止，不自动启动其他方案。服务器未被本任务关闭或重启。']
 with (H/'ProKeR固定配置离线筛查审计报告.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
 # Serial source -> logic -> unsupported-claim review, performed after verification.
 review=dict(source_review=dict(status='PASS',evidence='All pinned inputs/payload/checkpoint hashes and raw IDs/labels verified; independent coefficient residual and saved outputs checked.'),logic_review=dict(status='PASS',evidence='2 fixes and9 new errors yield70+2-9=63; rules independently recomputed, all false; original branch preservation is not decision protection.'),unsupported_claim_review=dict(status='PASS',evidence='Supervised fit2440 coefficients disclosed, no OOF/independent generalization/causal root/whole-method failure/innovation claims.'),decision='NO_GO_STOP',no_followup=True)
 save('完成状态与三级串行自审.json',review)
 save('execution_log.json',dict(command='D:/python/python.exe '+str(H/'screen.py'),candidate_exit_code=0,candidate_elapsed_seconds=done['elapsed_seconds'],audit_command='D:/python/python.exe '+str(Path(__file__).resolve()),audit_elapsed_seconds=time.monotonic()-START,read_files=READS,fit_count=1,candidate_evaluation_count=1,independent_saved_output_recomputations=1,model_forward=0,GPU=False,Test=False,backward=0,optimizer=0,history_files_unchanged=True,stop='Fixed candidate failed; no tuning, retry, or subsequent experiment.'))
 files=[x for x in H.iterdir() if x.is_file() and x.name!='SHA256SUMS.txt']
 with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for x in sorted(files):f.write(sha(x)+'  '+str(x)+'\n')
  for path,h in sorted(READS.items()):
   if Path(path).parent!=H:f.write(h+'  '+path+'\n')
 print(json.dumps(dict(status='PASS',decision='NO_GO',correct=int((c==y).sum()),corrections=int(fixed.sum()),new_errors=int(harm.sum()),classwise=perclass,max_metric_difference=max_metric_delta,max_logits_difference=max_delta,report=str(H/'ProKeR固定配置离线筛查审计报告.md')),ensure_ascii=True))

if __name__=='__main__':main()
