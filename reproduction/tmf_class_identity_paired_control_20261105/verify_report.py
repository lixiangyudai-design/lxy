"""Compact independent saved-array verification and report; no further fit."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv,hashlib,json
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
H=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def main():
 done=js(H/'completed.json');protocol=js(H/'protocol.json');manifest=js(H/'input_manifest.json');payload=js(H/'payload_SHA256.json')
 assert not (H/'failed.json').exists() and done['fit_runs']==2 and done['total_updates']==400 and done['trained_DEV79_calls']==0
 assert all(sha(p)==h for p,h in manifest.items()) and all(sha(H/p)==h for p,h in payload.items())
 assert sha(H/'paired_endpoint0200.pt')==done['checkpoint_sha256'];ck=torch.load(H/'paired_endpoint0200.pt',map_location='cpu',weights_only=True)
 assert ck['protocol_sha256']==sha(H/'protocol.json') and ck['input_sha256']==sha(H/'input_manifest.json')
 with np.load(H/'predictions_TRAIN_source_only.npz',allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
 scores=a['branch_scores'].astype(float);p=np.exp(scores-scores.max(2,keepdims=True));p/=p.sum(2,keepdims=True);sp=np.sort(p,axis=2)[:,:,::-1];base=np.stack([sp[:,:,0],sp[:,:,0]-sp[:,:,1],-(p*np.log(p)).sum(2)/np.log(4)],2).astype(np.float32)
 target=(scores.argmax(2)==a['labels'][:,None]).astype(np.float32);assert np.array_equal(target,a['target_correctness'])
 for arm,extra in [('ORDERED_CLASS',p.astype(np.float32)),('SORTED_CONTROL',sp.astype(np.float32))]:
  assert np.allclose(np.concatenate([base,extra],2),a['features_'+arm],atol=1e-7,rtol=0)
 refs={'MAX_SOFTMAX':a['maximum_Softmax'],'PREVIOUS_8_CORRECTNESS':a['previous_8_correctness']};deltas={}
 for arm in protocol['arms']:
  state=ck['states'][arm];assert sum(t.numel() for t in state.values())==16 and all(torch.isfinite(v).all() for v in state.values());ff=a['features_'+arm].astype(float);pp=a['maximum_Softmax'].astype(float);ind=[]
  for j,prefix in enumerate(['cfp','oct']):
   z=(ff[:,j]@state[prefix+'.weight'].numpy().astype(float).T+state[prefix+'.bias'].numpy().astype(float)).ravel();ind.append(1/(1+np.exp(-(np.log(pp[:,j]/(1-pp[:,j]))+z))))
  refs[arm]=a['pred_'+arm];deltas[arm]=float(np.abs(np.stack(ind,1)-refs[arm]).max());assert deltas[arm]<1e-6
 fit=a['fit_indices'];hold=a['holdout_indices'];assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold) and set(fit)|set(hold)==set(range(610))
 for split,ids in [('fit488',fit),('internal_development122',hold)]:
  for name,q in refs.items():
   for j,branch in enumerate(['CFP','OCT_ROBUST']):
    row=next(r for r in done['metrics'] if r['split']==split and r['model']==name and r['branch']==branch);assert abs(float(np.mean((q[ids,j]-target[ids,j])**2))-row['binary_Brier'])<1e-12 and abs(roc_auc_score(target[ids,j],q[ids,j])-row['correctness_AUROC'])<1e-12
   ids1=ids[target[ids,0]!=target[ids,1]];choice=(q[ids1,0]<=q[ids1,1]).astype(int);assert int(target[ids1,choice].sum())==done['selection'][split][name]['correct']
 records=list(csv.DictReader((H/'internal122_predictions.csv').open(encoding='utf-8-sig')));changed=[r for r in records if r['exactly_one_correct']=='True' and r['ORDERED_CLASS_selection_correct']!=r['MAX_SOFTMAX_selection_correct']]
 assert len(changed)==2 and sum(r['ORDERED_CLASS_selection_correct']=='True' for r in changed)==1
 with (H/'selection_tradeoffs.csv').open('x',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(changed[0]));w.writeheader();w.writerows(changed)
 history=list(csv.DictReader((H/'paired_training_loss.csv').open(encoding='utf-8-sig')))
 for arm in protocol['arms']:assert [int(r['step']) for r in history if r['arm']==arm]==list(range(1,201))
 assert all(v['train610_bitwise_equal'] and v['dev79_bitwise_equal'] and v['max_logits_difference']==0 for v in done['identity'].values()) and not torch.cuda.is_initialized()
 selection=done['selection']['internal_development122'];brierpass=all(next(r['binary_Brier'] for r in done['metrics'] if r['split']=='internal_development122' and r['model']=='ORDERED_CLASS' and r['branch']==b)<next(r['binary_Brier'] for r in done['metrics'] if r['split']=='internal_development122' and r['model']=='MAX_SOFTMAX' and r['branch']==b) for b in ['CFP','OCT_ROBUST']);choicepass=selection['ORDERED_CLASS']['correct']>max(selection['SORTED_CONTROL']['correct'],selection['MAX_SOFTMAX']['correct'],selection['PREVIOUS_8_CORRECTNESS']['correct'])
 assert brierpass==done['ORDERED_brier_pass'] and choicepass==done['ORDERED_selection_pass'] and (brierpass and choicepass)==done['qualified']
 review=dict(status='VERIFIED',source_review='PASS prior arrays and source hashes pinned; endpoints finite16params each',logic_review='PASS equal parameter/budget pair; ordered changes1correct1wrong, not zero changes;18/24 is not79 accuracy',unsupported_claim_review='PASS reused internal development split, no causal claim all class information useless, no independent generalization or trained79 result',endpoint_numpy_max_difference=deltas,metrics_difference=0.,trained_DEV79_calls=0,additional_fits=0,decision='STOP_NO_FORMAL_FUSION',Test=False,GPU=False)
 with (H/'verification_and_review.json').open('x',encoding='utf-8') as f:json.dump(review,f,ensure_ascii=False,indent=2)
 dt=datetime.fromtimestamp(done['completed_unix'],timezone(timedelta(hours=8))).isoformat();report=['# 类别身份信息等参数对照结果','',f'完成：{dt}。**未通过预设分类选择增量门槛，停止，不追加训练。**','',
 '两组各16参数，每路输入原3项置信统计量加4个概率；ORDERED保留固定疾病顺序，SORTED仅保留大小顺序。模型结构、全零校准初始化、原路由中性接入、488/122划分、0/1正确性MSE、Adam0.001、权重衰减0和200更新相同。配对共400次CPU小头更新，无额外种子或配置。此处检验类别身份，不把增加参数当成身份收益。','',
 '## 结果','',
 '| 方式 | 内部冲突24条选对 | 相对最大概率改对 | 相对最大概率改错 |','|---|---:|---:|---:|']
 for name in ['MAX_SOFTMAX','PREVIOUS_8_CORRECTNESS','SORTED_CONTROL','ORDERED_CLASS']:
  s=selection[name];report.append(f'| {name} | {s["correct"]}/24 | {s["improves_vs_maximum"]} | {s["harms_vs_maximum"]} |')
 report+=['','| 方式 | CFP二元Brier↓ | OCT二元Brier↓ |','|---|---:|---:|']
 for name in ['MAX_SOFTMAX','PREVIOUS_8_CORRECTNESS','SORTED_CONTROL','ORDERED_CLASS']:
  rr=[next(r for r in done['metrics'] if r['split']=='internal_development122' and r['model']==name and r['branch']==b) for b in ['CFP','OCT_ROBUST']];report.append(f'| {name} | {rr[0]["binary_Brier"]:.6f} | {rr[1]["binary_Brier"]:.6f} |')
 report+=['','## 完整取舍','']
 for r in changed:report.append(f'- {r["id"]}，真类{r["true_class"]}：'+('新增选对正确分支。' if r['ORDERED_CLASS_selection_correct']=='True' else '原本选对，新增选错。'))
 report+=['','有类别身份组确实改变了选择，且Brier更好；但一换一，没有比等参数排序对照或最大Softmax多选对。不能说类别信息完全没用，也不能把估计误差下降写成净分类收益。在当前模型、输入和预算下，它未解决稳定识别有用分支的问题。没有重新设阈值、增加网络或延长训练。','',
 '两组在610训练源和79开发记录的初始化logits均逐值一致，最大差0。原网络未加载运行、未更新参数或BN；79例只用于零初始化检查，训练后不评价其融合或分类。18/24只是122内部开发中24条单分支正确记录的选择统计。当前70/79基线继续保留，不是新方法也测得70/79。','',
 '122条已反复参与开发，上游看过全部610，非OOF，患者级独立性UNKNOWN，dry19缺真类分支错误样本。结果仅用于本轮开发否决，不构成独立泛化、显著性或创新成立。排序对照与有序组等参数，不等于能由本次结果证明所有类别相关模型都无效。','',
 f'配对运行脚本实测{done["elapsed_seconds"]:.3f}秒（不含解释器启动/报告），两组拟合分别{done["fit_seconds"]["ORDERED_CLASS"]:.3f}与{done["fit_seconds"]["SORTED_CONTROL"]:.3f}秒；CPU，无GPU/Test/原模型前向。保存的端点参数和全部指标已独立复算。检查点SHA256：{done["checkpoint_sha256"]}。','',
 '停止：不自动运行79例端点融合，不搜索超参数，不追加其他模块。']
 with (H/'类别身份等参数对照报告.md').open('x',encoding='utf-8') as f:f.write('\n'.join(report)+'\n')
 with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for x in sorted(H.iterdir()):
   if x.is_file() and x.name!='SHA256SUMS.txt':f.write(sha(x)+'  '+str(x)+'\n')
  for x,s in manifest.items():f.write(s+'  '+x+'\n')
 print(json.dumps(dict(verification='PASS',brier_pass=brierpass,selection_pass=choicepass,tradeoffs=[dict(id=r['id'],true_class=r['true_class'],improved=r['ORDERED_CLASS_selection_correct']=='True') for r in changed],report=str(H/'类别身份等参数对照报告.md')),ensure_ascii=True))
if __name__=='__main__':main()
