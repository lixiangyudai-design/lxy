"""Saved-output target/estimation diagnosis, no fit or new fusion evaluation."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
H=Path(__file__).resolve().parent;P=H.parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
def main():
 inputs=[P/'completed.json',P/'reliability_predictions.npz'];hashes={str(p):sha(p) for p in inputs};done=json.loads(inputs[0].read_text(encoding='utf-8'))
 with np.load(inputs[1],allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
 y=arrays['labels'];scores=arrays['branch_scores'];true=arrays['target_TCP'];pred=arrays['predicted_TCP'];correct=scores.argmax(2)==y[:,None]
 z=scores.astype(float);z-=z.max(2,keepdims=True);prob=np.exp(z);prob/=prob.sum(2,keepdims=True);maxp=prob.max(2)
 summaries={};details=[]
 for name,idx in [('fit488',arrays['fit_indices']),('internal_holdout122',arrays['holdout_indices'])]:
  idx=idx[correct[idx,0]!=correct[idx,1]];pc=(pred[idx,0]<=pred[idx,1]).astype(int);tc=(true[idx,0]<=true[idx,1]).astype(int);mc=(maxp[idx,0]<=maxp[idx,1]).astype(int)
  good=correct[idx,pc];oracle=correct[idx,tc];simple=correct[idx,mc]
  summaries[name]=dict(N=len(idx),estimated_TCP_selects_correct=int(good.sum()),true_TCP_selects_correct=int(oracle.sum()),max_softmax_selects_correct=int(simple.sum()),improves_over_maxsoftmax=int((good&~simple).sum()),harms_vs_maxsoftmax=int((~good&simple).sum()),both_selection_wrong=int((~good&~simple).sum()),estimated_misses_correct_CFP=int((~good&correct[idx,0]).sum()),estimated_misses_correct_OCT=int((~good&correct[idx,1]).sum()))
  for i,pp,tt,mm,gg,oo,ss in zip(idx,pc,tc,mc,good,oracle,simple):
   details.append(dict(split=name,id=str(arrays['ids'][i]),true_label=int(y[i]),correct_branch='CFP' if correct[i,0] else 'OCT',estimated_choice=['CFP','OCT'][pp],estimated_correct=bool(gg),true_TCP_choice=['CFP','OCT'][tt],true_TCP_choice_correct=bool(oo),max_softmax_choice=['CFP','OCT'][mm],max_softmax_choice_correct=bool(ss),true_TCP_CFP_minus_OCT=float(true[i,0]-true[i,1]),estimated_TCP_CFP_minus_OCT=float(pred[i,0]-pred[i,1])))
 assert summaries['internal_holdout122']['estimated_TCP_selects_correct']==done['holdout_selection']['TCP_selection_correct']
 with (H/'目标排序与估计误差逐记录.csv').open('x',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(details[0]));w.writeheader();w.writerows(details)
 gaps=[]
 for tr,va in zip(done['train_summary'],done['holdout_summary']):gaps.append(dict(branch=tr['branch'],fit_MSE=tr['TCP_MSE'],holdout_MSE=va['TCP_MSE'],holdout_to_fit_MSE_ratio=va['TCP_MSE']/tr['TCP_MSE']))
 save('results.json',dict(selection=summaries,generalization_gaps=gaps,no_parameter_updates=True,no_new_candidate=True,no_DEV79_endpoint=True,Test=False,input_hashes_unchanged=all(sha(p)==h for p,h in hashes.items())))
 v=summaries['internal_holdout122'];train=summaries['fit488']
 report=f'''# 可靠性回归目标与估计误差诊断

仅对已保存预测作事后算术核查，没有训练、替换目标、选择新阈值或评价79例训练后融合。

固定内部留出的24条单分支正确记录：若使用真实TCP进行标签知情的诊断排序，选对{v['true_TCP_selects_correct']}/24；估计TCP选对{v['estimated_TCP_selects_correct']}/24，最大Softmax参照选对{v['max_softmax_selects_correct']}/24。真实TCP需要标签，不能作推理输入，也不是一个可部署方法或保证全数据最优的上界。该结果说明这24条记录中的目标排序可用，估计误差足以解释估计器的错选；不支持直接宣称应废弃TCP目标。

估计器相对最大Softmax改对{v['improves_over_maxsoftmax']}条、改错{v['harms_vs_maxsoftmax']}条、二者均错{v['both_selection_wrong']}条。错选中遗漏正确CFP为{v['estimated_misses_correct_CFP']}条，遗漏正确OCT为{v['estimated_misses_correct_OCT']}条。

拟合子集的分支选择为{train['estimated_TCP_selects_correct']}/{train['N']}，内部留出为15/24；CFP和OCT的MSE从约0.019分别升至约0.050和0.041。该差距与读出过拟合或特征关系迁移不足相容，不能据此唯一归因为参数量、训练步数或某一种损失。当前没有受控容量或输入对照，不声称原因已唯一确定。

可提出的最小补救假设：保持TCP监督，先检查是否应利用现有分类分数中的直接置信信息，而非依赖768维CLS重新回归可靠性；仅考虑低参数校准读出，比较同一简单概率参照。它是新研究假设，不是已实测补救结果。若同时改变输入、容量或基线保持方式，必须披露为多因素适配，不能声称单因素证明过拟合。新训练仍需另行固定方案，本轮不执行。

不能直接把最大Softmax分支选择投入当前模型：18/24来自上游见过这些训练记录的内部留出，不是79例纠错数或独立泛化保证。dry在训练源中没有错误负例、患者映射未知、79例反复开发等问题没有被解决。继续保留70/79当前基线，不追加本次估计器训练。
'''
 with (H/'目标与估计误差诊断.md').open('x',encoding='utf-8') as f:f.write(report)
 assert all(sha(p)==h for p,h in hashes.items())
 with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for p in sorted(H.iterdir()):
   if p.is_file() and p.name!='SHA256SUMS.txt':f.write(sha(p)+'  '+str(p)+'\n')
  for p,h in hashes.items():f.write(h+'  '+p+'\n')
 print(json.dumps(dict(selection=summaries,gaps=gaps),ensure_ascii=True))
if __name__=='__main__':main()
