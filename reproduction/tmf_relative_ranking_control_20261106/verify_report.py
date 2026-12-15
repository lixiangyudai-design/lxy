"""Independent saved-parameter/array audit, no additional optimization."""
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
 p=js(H/'protocol.json');done=js(H/'completed.json');manifest=js(H/'input_manifest.json');payload=js(H/'payload_SHA256.json');split=js(H/'split_locked.json')
 assert not (H/'failed.json').exists() and done['fit_runs']==1 and done['updates']==200 and done['trained_DEV79_calls']==0
 assert all(sha(x)==h for x,h in manifest.items()) and all(sha(H/x)==h for x,h in payload.items()) and sha(H/'model.py')==sha(p['paths']['previous_model'])
 ckpath=H/'ranking_endpoint0200.pt';assert sha(ckpath)==done['checkpoint_sha256'];ck=torch.load(ckpath,map_location='cpu',weights_only=True);assert ck['protocol_sha256']==sha(H/'protocol.json')
 state=ck['state_dict'];assert sum(t.numel() for t in state.values())==16 and all(torch.isfinite(t).all() for t in state.values())
 with np.load(H/'predictions_TRAIN_source_only.npz',allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
 with np.load(p['paths']['previous_predictions'],allow_pickle=False) as z:old={k:z[k].copy() for k in z.files}
 fit=a['fit_indices'];hold=a['holdout_indices'];target=a['target_correctness'];features=a['features'].astype(float);maximum=a['maximum_Softmax'].astype(float)
 assert fit.tolist()==split['fit_indices'] and hold.tolist()==split['holdout_indices'] and not set(fit)&set(hold)
 assert np.array_equal(a['features'],old['features_ORDERED_CLASS']) and np.array_equal(a['maximum_Softmax'],old['maximum_Softmax']) and np.array_equal(target,old['target_correctness'])
 assert np.array_equal(target,(a['branch_scores'].argmax(2)==a['labels'][:,None]).astype(np.float32))
 reconstructed=[]
 for j,prefix in enumerate(['cfp','oct']):
  delta=(features[:,j]@state[prefix+'.weight'].numpy().astype(float).T+state[prefix+'.bias'].numpy().astype(float)).ravel();base=maximum[:,j];reconstructed.append(1/(1+np.exp(-(np.log(base/(1-base))+delta))))
 difference=float(np.abs(np.stack(reconstructed,1)-a['ranking_q']).max());assert difference<1e-6
 refs=dict(MAX_SOFTMAX=a['maximum_Softmax'],PREVIOUS_16_MSE=a['previous_16_MSE'],SORTED_16_MSE=a['sorted_16_MSE'],RELATIVE_RANK=a['ranking_q']);losses={};selection={}
 for splitname,ix in [('fit488',fit),('internal_development122',hold)]:
  pairs=ix[target[ix,0]!=target[ix,1]];selection[splitname]={};losses[splitname]={}
  for name,q in refs.items():
   for j,branch in enumerate(['CFP','OCT_ROBUST']):
    row=next(x for x in done['metrics'] if x['split']==splitname and x['model']==name and x['branch']==branch);assert abs(np.mean((q[ix,j]-target[ix,j])**2)-row['binary_Brier'])<1e-12 and abs(roc_auc_score(target[ix,j],q[ix,j])-row['correctness_AUROC'])<1e-12
   choice=(q[pairs,0]<=q[pairs,1]).astype(int);basechoice=(refs['MAX_SOFTMAX'][pairs,0]<=refs['MAX_SOFTMAX'][pairs,1]).astype(int);correct=target[pairs,choice].astype(bool);basegood=target[pairs,basechoice].astype(bool)
   result=dict(N=len(pairs),correct=int(correct.sum()),improves_vs_maximum=int((correct&~basegood).sum()),harms_vs_maximum=int((~correct&basegood).sum()));assert result==done['selection'][splitname][name];selection[splitname][name]=result
   qq=q[pairs].astype(float);score=np.log(qq)-np.log1p(-qq);sign=target[pairs,0]-target[pairs,1];losses[splitname][name]=float(np.logaddexp(0,-sign*(score[:,0]-score[:,1])).mean())
 assert selection['fit488']['RELATIVE_RANK']['N']==81 and selection['internal_development122']['RELATIVE_RANK']['N']==24
 rows=list(csv.DictReader((H/'internal122_predictions.csv').open(encoding='utf-8-sig')));changed=[r for r in rows if r['exactly_one_correct']=='True' and r['RELATIVE_RANK_selection_correct']!=r['MAX_SOFTMAX_selection_correct']];vsold=[r for r in rows if r['exactly_one_correct']=='True' and r['RELATIVE_RANK_selected_branch']!=r['PREVIOUS_16_MSE_selected_branch']]
 with (H/'selection_tradeoffs.csv').open('x',encoding='utf-8-sig',newline='') as f:
  if changed:w=csv.DictWriter(f,fieldnames=list(changed[0]));w.writeheader();w.writerows(changed)
  else:f.write('No changed conflict selections relative to maximumSoftmax.\n')
 hist=list(csv.DictReader((H/'training_loss.csv').open(encoding='utf-8-sig')));assert [int(r['step']) for r in hist]==list(range(1,201))
 initial=js(H/'initialization.json');assert all(x['logits_bitwise_equal'] and x['max_logits_difference']==0 for x in initial.values())
 decision=selection['internal_development122'];pass_selection=decision['RELATIVE_RANK']['correct']>max(decision[n]['correct'] for n in ['MAX_SOFTMAX','PREVIOUS_16_MSE','SORTED_16_MSE']);bpass=all(next(r['binary_Brier'] for r in done['metrics'] if r['split']=='internal_development122' and r['model']=='RELATIVE_RANK' and r['branch']==b)<next(r['binary_Brier'] for r in done['metrics'] if r['split']=='internal_development122' and r['model']=='MAX_SOFTMAX' and r['branch']==b) for b in ['CFP','OCT_ROBUST'])
 assert pass_selection==done['selection_pass'] and bpass==done['Brier_protection_pass'] and (pass_selection and bpass)==done['qualified'] and not torch.cuda.is_initialized()
 review=dict(status='VERIFIED',source_review='PASS model bytes, exact features/labels/split and endpoint SHA checked',logic_review='PASS pairwise loss81 preferences only; equal-correctness excluded; ranking scores not promised calibrated probabilities',unsupported_claims='PASS no independent evaluation, no new79 result or whole-method invalidity claim',endpoint_numpy_max_difference=difference,metrics_difference=0,conflict_choices_different_from_previous16_MSE=len(vsold),ranking_loss_recomputed=losses,selection=selection,selection_pass=pass_selection,Brier_protection_pass=bpass,refits=0,Test=False,GPU=False,decision='STOP_NO_FORMAL_FUSION')
 with (H/'verification_and_review.json').open('x',encoding='utf-8') as f:json.dump(review,f,ensure_ascii=False,indent=2)
 dt=datetime.fromtimestamp(done['completed_unix'],timezone(timedelta(hours=8))).isoformat();ss=decision['RELATIVE_RANK'];train=selection['fit488'];report=['# 相对可靠性排序监督单组对照','',f'完成：{dt}。**分支选择未通过，停止；Brier保护条件通过，不等于净纠错通过。**','',
 '## 实际改动','',
 '上一组ORDERED_CLASS16参数模型文件逐字节复用；输入仍为每路3项置信统计加固定顺序四类概率，零校准初始化、原路由中性接入、seed0、488/122记录划分、Adam0.001、权重衰减0和200更新不变。仅把全记录独立正确性MSE替换为相对排序目标。','',
 '在488拟合记录中，仅81条一路正确一路错误的记录定义方向，CFP正确为t=+1，OCT正确为t=-1；另407条共对/共错不强指定赢家。每步仍对488条计算读出，损失仅在81条偏好配对取均值：softplus(-t×(logit(q_F)-logit(q_O)))。没有额外MSE/BCE项、温度、间隔、权重扫描或续训。屏蔽样本属于新损失定义，不能声称有效监督数量未改变。标签只用于训练损失，推理特征不含标签。','',
 '排序监督不标定两个绝对正确性概率，q在本轮首先是排序分数；其Brier作为预先固定的保护指标保留，不能因目标改变而事后取消。借鉴相对可靠性思想，不是完整TMF作者框架复现。','',
 '## 结果','',
 '| 方式 | 拟合冲突81条选对 | 内部开发冲突24条选对 |','|---|---:|---:|']
 for name in refs:report.append(f'| {name} | {train[name]["correct"]}/81 | {decision[name]["correct"]}/24 |')
 report+=['',f'相对最大Softmax，新排序头改对{ss["improves_vs_maximum"]}条、改错{ss["harms_vs_maximum"]}条；净增0。相对上一组16参数MSE头，这24条分支选择差异为{len(vsold)}条。','',
 '| 内部开发指标 | CFP二元Brier↓ | OCT二元Brier↓ |','|---|---:|---:|']
 for name in ['MAX_SOFTMAX','PREVIOUS_16_MSE','RELATIVE_RANK']:
  v=[next(r['binary_Brier'] for r in done['metrics'] if r['split']=='internal_development122' and r['model']==name and r['branch']==b) for b in ['CFP','OCT_ROBUST']];report.append(f'| {name} | {v[0]:.6f} | {v[1]:.6f} |')
 report+=['','逐记录取舍：','']
 for r in changed:report.append('- '+r['id']+'，真类'+r['true_class']+'：'+('新增选对。' if r['RELATIVE_RANK_selection_correct']=='True' else '原参照选对，新选择器选错。'))
 report+=['','## 结论和边界','',
 '在固定的分数输入、16参数结构和预算下，把训练目标直接改为相对排序，仍未优于18/24参照，故不进入正式融合。不能将此解释为全部排序方法无效，或证明不存在其他可识别信息；它否决的是本组具体实现的开发增量。没有通过延长训练、改变接受条件、增加输入或混合其他损失挽救结果。','',
 '同一122记录已反复用于开发，上游看过全部610训练源，非完整链路OOF；患者独立性UNKNOWN；dry真类错误监督缺失仍存在。81条训练偏好和24条开发偏好均不提供dry错误识别证据。','',
 '初始化610训练源和79开发记录的logits逐值相等，最大差0。原EI、MSRA、第二模块与分类头未加载训练或更新；79例只做零初始化缓存接口核验，训练后没有应用本头，因而没有新的79例准确率/mAP。继续保留当前70/79基线，不把18/24转换为新模型结果。','',
 f'运行CPU小头脚本实测{done["elapsed_seconds"]:.3f}秒，不含解释器启动和审计；正式拟合1次200更新。无GPU、Test、原模型前向或新数据。检查点SHA256：{done["checkpoint_sha256"]}。独立NumPy预测最大差{difference:.3e}，Brier与选择计数复算一致。','',
 '**停止，不自动评价79例融合、不增加更新或尝试下一方案。**']
 with (H/'相对可靠性排序对照报告.md').open('x',encoding='utf-8') as f:f.write('\n'.join(report)+'\n')
 with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for x in sorted(H.iterdir()):
   if x.is_file() and x.name!='SHA256SUMS.txt':f.write(sha(x)+'  '+str(x)+'\n')
  for x,h in manifest.items():f.write(h+'  '+x+'\n')
 print(json.dumps(dict(verification='PASS',selection=decision,choices_changed_vs_previous16=len(vsold),selection_pass=pass_selection,Brier_protection_pass=bpass,report=str(H/'相对可靠性排序对照报告.md')),ensure_ascii=True))
if __name__=='__main__':main()
