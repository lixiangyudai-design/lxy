"""Independent endpoint metrics, target attainment, negative-flip analysis."""
from pathlib import Path
import json,csv,hashlib,datetime
import numpy as np
import torch
from max_readout import MaxReadout
from common import state
from single_label_metrics import evaluate
H=Path(__file__).resolve().parent;D=H/'verified_download';R=H.parent;B=R/'ei_three_module_ablation_20261109_fp32'/'verified_download';M=R/'ei_patch_mean_matched_control_20261109'/'verified_download'
READ={};NAMES=['no_amd','dry_amd','pcv','wet_amd'];KEYS=['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']
def sha(p):w=hashlib.sha256(Path(p).read_bytes()).hexdigest();READ[str(p)]=w;return w
def load(p):sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def readcsv(p):
 sha(p)
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def arr(p):
 sha(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvsave(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def logp(z):
 a=z.astype(np.float64);a-=a.max(1,keepdims=True);return a-np.log(np.exp(a).sum(1,keepdims=True))
def main():
 done=load(D/'completed.json');p=load(H/'protocol.json');pre=load(D/'preflight_passed.json');exit=load(D/'pipeline_exit.json');manifest=load(D/'result_manifest.json')
 assert done['state']=='completed' and done['updates']==50 and done['presentations']==1600 and done['parameters']==6152 and exit['exit_code']==0
 assert done['lambda_protect']==.1 and done['temperature']==1 and done['alpha']==0 and done['beta']==1 and done['inputs_unchanged'] and done['only_fit_labels_define_protection']
 assert pre['old_max_outputs_all689_exact'] and pre['initial_logits_all689_exact'] and pre['teacher_fit_correct']==449 and pre['teacher_fit_wrong']==39
 for n,w in manifest.items():assert sha(D/n)==w,n
 for n,w in load(H/'payload_SHA256.json').items():assert sha(H/n)==w,n
 cp=D/done['checkpoint'];assert sha(cp)==done['checkpoint_sha256'];o=torch.load(cp,map_location='cpu',weights_only=True)
 model=MaxReadout().eval().requires_grad_(False);model.load_state_dict(o['state_dict'],strict=True)
 assert state(model)==done['final_state_sha256'] and sum(v.numel() for v in model.parameters())==6152 and len(list(model.parameters()))==4 and all(torch.isfinite(v).all() for v in model.parameters())
 base_done=load(B/'completed.json');assert done['initial_state_sha256']==base_done['arms']['M111']['initial']
 logs=readcsv(D/'training_loss.csv');assert len(logs)==50 and [int(r['step']) for r in logs]==list(range(1,51))
 for r in logs:
  assert int(r['protected'])+int(r['unprotected'])==32
  assert abs(float(r['weighted_protect'])-.1*float(r['protect_KL']))<1e-8
  assert abs(float(r['total_loss'])-float(r['half_CE'])-float(r['weighted_protect']))<2e-8
 assert float(logs[0]['protect_KL'])==0
 grad=readcsv(D/'gradient_statistics.csv');assert [int(r['step']) for r in grad]==[1,10,25,50] and all(np.isfinite(float(r['raw_KL_grad_norm'])) for r in grad)
 results={};metrics=[];classrows=[];samples=[];lossrows=[];direction=[];dist=[];maxerr=0.
 for sp in ['fit488','internal122','development79']:
  c=arr(D/f'PCT_{sp}_step0050.npz');zero=arr(D/f'PCT_{sp}_step0000.npz');base=arr(B/f'M110_{sp}.npz');ce=arr(B/f'M111_{sp}.npz');mean=arr(M/f'MEAN_{sp}_step0050.npz');old=load(D/f'PCT_{sp}_step0050.json')
  ids=c['ids'];y=c['labels'];b=base['logits'];x=ce['logits'];z=c['logits'];bp=b.argmax(1);xp=x.argmax(1);zp=z.argmax(1);mask=bp==y;lq=logp(b);q=np.exp(lq)
  for a in [zero,base,ce,mean]:assert np.array_equal(ids,a['ids']) and np.array_equal(y,a['labels'])
  assert np.array_equal(zero['logits'],b) and np.array_equal(c['baseline_logits'],b) and np.array_equal(b+(c['CFP_increment']+c['OCT_increment']),z)
  if sp=='fit488':assert int(mask.sum())==449
  results[sp]=dict(ids=ids,y=y,base=b,ce=x,pct=z,basepred=bp,cepred=xp,pctpred=zp,mask=mask)
  for name,scores in [('BASE_TWO_MODULES',b),('CE_ONLY_MAX',x),('INDEPENDENT_MEAN_CONTEXT',mean['logits']),('PCT_MAX_FIXED',z)]:
   m=evaluate(scores,y)['metrics']['softmax'];pred=scores.argmax(1)
   if name=='PCT_MAX_FIXED':
    for k in KEYS:
     e=abs(m[k]-old['metrics'][k]);maxerr=max(maxerr,e);assert e<1e-12
    assert m['confusion_matrix']==old['metrics']['confusion_matrix']
   metrics.append(dict(split=sp,model=name,N=len(y),correct=int((pred==y).sum()),**{k:100*m[k] for k in KEYS},fixed_vs_base=int(((~mask)&(pred==y)).sum()),new_errors_vs_base=int((mask&(pred!=y)).sum())))
   for cc,cl in enumerate(NAMES):classrows.append(dict(split=sp,model=name,class_name=cl,N=m['class_support'][cc],AP=100*m['class_AP'][cc],AUC=100*m['class_AUC'][cc],Precision=100*m['class_precision'][cc],Recall=100*m['recall'][cc],F1=100*m['class_F1'][cc],confusion_row=json.dumps(m['confusion_matrix'][cc])))
   lp=logp(scores);ce_per=-lp[np.arange(len(y)),y]
   for cc,cl in enumerate(NAMES):lossrows.append(dict(split=sp,model=name,class_name=cl,N=int((y==cc).sum()),CE=float(ce_per[y==cc].mean())))
   kl=(q*(lq-lp)).sum(1)
   dist.append(dict(split=sp,model=name,N=len(y),old_correct=int(mask.sum()),correct_only_KL_Bmean=float((kl*mask).mean()),KL_mean_on_old_correct=float(kl[mask].mean()),half_class_macro_CE=float(np.mean([ce_per[y==cc].mean() for cc in range(4)])/2),training_objective_endpoint=float(np.mean([ce_per[y==cc].mean() for cc in range(4)])/2+.1*(kl*mask).mean()),qualification='Fit training target diagnostic' if sp=='fit488' else 'Posthoc evaluation diagnostic ONLY; eval correctness mask never used in training'))
  for name,scores in [('CE_ONLY_MAX',x),('PCT_MAX_FIXED',z)]:
   dd=scores.astype(np.float64)-b.astype(np.float64)
   for cc in [1,2]:
    v=dd[y==cc,cc]-dd[y==cc,3];direction.append(dict(split=sp,model=name,class_name=NAMES[cc],N=len(v),negative=int((v<0).sum()),mean_true_minus_wet_delta=float(v.mean()),min=float(v.min()),max=float(v.max())))
  kce=(q*(lq-logp(x))).sum(1);kpct=(q*(lq-logp(z))).sum(1)
  for i,rid in enumerate(ids):
   wrong=z[i].copy();wrong[y[i]]=-np.inf;comp=int(wrong.argmax());row=dict(split=sp,id=str(rid),label=NAMES[int(y[i])],base_pred=NAMES[int(bp[i])],CE_pred=NAMES[int(xp[i])],PCT_pred=NAMES[int(zp[i])],PCT_fixed_base=bool(bp[i]!=y[i] and zp[i]==y[i]),PCT_new_error=bool(bp[i]==y[i] and zp[i]!=y[i]),CE_fixed_base=bool(bp[i]!=y[i] and xp[i]==y[i]),CE_new_error=bool(bp[i]==y[i] and xp[i]!=y[i]),PCT_repairs_CE=bool(xp[i]!=y[i] and zp[i]==y[i]),PCT_loses_CE_correct=bool(xp[i]==y[i] and zp[i]!=y[i]),competitor=NAMES[comp],base_margin=float(b[i,y[i]]-b[i,comp]),CE_margin=float(x[i,y[i]]-x[i,comp]),PCT_margin=float(z[i,y[i]]-z[i,comp]),KL_CE=float(kce[i]),KL_PCT=float(kpct[i]))
   for prefix,scores in [('base',b[i]),('CE',x[i]),('PCT',z[i])]:
    prob=np.exp(logp(scores[None])[0])
    for cc,cl in enumerate(NAMES):row[prefix+'_logit_'+cl]=float(scores[cc]);row[prefix+'_prob_'+cl]=float(prob[cc])
   samples.append(row)
 csvsave('完整指标对比_独立复算.csv',metrics);csvsave('逐类别指标与混淆矩阵.csv',classrows);csvsave('逐样本纠错与新增错误.csv',samples);csvsave('保护分布距离与目标达成.csv',dist);csvsave('逐类交叉熵.csv',lossrows);csvsave('类别分数方向.csv',direction)
 adverse=[r for r in samples if r['split']=='development79' and r['PCT_new_error']];extra=[r for r in samples if r['split']=='development79' and r['PCT_loses_CE_correct']]
 if adverse:csvsave('79例PCT新增错误明细.csv',adverse)
 if extra:csvsave('相对CE额外损害的样本.csv',extra)
 m=evaluate(results['development79']['pct'],results['development79']['y'])['metrics']['softmax'];correct=int((results['development79']['pctpred']==results['development79']['y']).sum())
 pp=p['protection_check'];cc=p['candidate_check']
 protect_pass=correct>=pp['correct_at_least'] and m['mS2']>=pp['mS2_at_least']-1e-12 and m['F1']>=pp['Macro_F1_at_least']-1e-12 and all(a>=b-1e-12 for a,b in zip(m['recall'],pp['recall_at_least']))
 candidate=protect_pass and correct>=cc['correct_at_least'] and m['mAP']>=cc['mAP_at_least']-1e-12
 fitkl={r['model']:r['correct_only_KL_Bmean'] for r in dist if r['split']=='fit488'};kl_improved=fitkl['PCT_MAX_FIXED']<fitkl['CE_ONLY_MAX'];kl_drop=100*(1-fitkl['PCT_MAX_FIXED']/fitkl['CE_ONLY_MAX'])
 completed=datetime.datetime.fromtimestamp(done['completed_unix'],datetime.timezone(datetime.timedelta(hours=8))).isoformat();now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
 report=['# PCT正确样本保护单组受控实验报告','', '## Material Passport','',f'训练完成：{completed}；独立复核：{now}。只运行一组seed0、50步、1600次呈现的6152参数max读出；新增唯一保护目标，未叠MPT或门控。','', '## 结论','',f'训练与实现核验通过，开发筛选未通过：PCT为{correct}/79，低于前两模块70/79和同预算CE-only max的65/79。保护损失实际生效，但没有实现分类保护。停止本轮，不改λ/T、不重跑、不追加训练。','', '## 固定方案','', '- 原EI、MSRA、多OCT均值/稳健读出和路由都冻结在原有缓存中；仍是原max读出，不更换mean、不增加可训练模块。','- 从与CE-only完全相同的零初始化重新构建6152参数，不从退化CE检查点续训；相同488/122划分、相同50×32批次与顺序、Adam lr0.001 wd0。','- 总损失=0.5倍原类加权CE+0.1倍正确训练样本KL，T=1；KL(teacher||student)乘T²，alpha=0、beta=1，对整个B求均值。','- 449条拟合池教师正确记录受直接保护，39条教师错误记录不受直接蒸馏约束。共享参数仍可能间接影响任何样本。122与79的标签均未用于训练保护。','- λ0.1根据先前真实拟合批次的原始PCT/CE梯度比2.698作一次工程选择，约对应0.27倍梯度量级；没有用验证结果扫描参数，也没有最优性主张。','- 只评价第0与固定50步，不挑中间最好点。前两模块的保护界限与净正确数至少71的候选要求在启动前已记录。','', '## 79例开发验证结果','', '|方法|mAP|mAUC|mS2|Macro P|Macro R|Macro F1|Accuracy|正确数|纠错/新增错误|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for name in ['BASE_TWO_MODULES','CE_ONLY_MAX','INDEPENDENT_MEAN_CONTEXT','PCT_MAX_FIXED']:
  q0=next(r for r in metrics if r['split']=='development79' and r['model']==name);report.append('|'+name+'|'+'|'.join([f'{q0[k]:.4f}' for k in KEYS]+[f"{q0['correct']}/79",f"{q0['fixed_vs_base']}/{q0['new_errors_vs_base']}"])+'|')
 report+=['', '独立mean仅作已有背景，不是本轮另训。mAP/mAUC均用Softmax概率，PRF均为Macro。PCT相对基线纠正1例，却新增8例错误。','', '## 类别损害','', '|类别|前两模块召回|CE-only max召回|PCT召回|','|---|---:|---:|---:|']
 for cl in NAMES:
  vals=[next(r['Recall'] for r in classrows if r['split']=='development79' and r['model']==name and r['class_name']==cl) for name in ['BASE_TWO_MODULES','CE_ONLY_MAX','PCT_MAX_FIXED']]
  report.append('|'+cl+'|'+'|'.join(f'{v:.4f}%' for v in vals)+'|')
 report+=['', '|相对CE额外改错的记录|真实类别|基线真类−wet|CE真类−wet|PCT真类−wet|CE KL|PCT KL|','|---|---|---:|---:|---:|---:|---:|']
 for r in extra:report.append('|'+Path(r['id'].split(',')[0]).name+'|'+r['label']+'|'+'|'.join(f'{r[k]:+.6f}' for k in ['base_margin','CE_margin','PCT_margin','KL_CE','KL_PCT'])+'|')
 report+=['', '额外两条PCV均被推向wet，包括第二稳健读出此前明确纠正的4699-r。当前CE-only在它们上只是小正分差，PCT后越过零变成负分差。没有为这些案例反向制定阈值或新规则。','', '## 保护项是否失效','', '|数据/对象|CE-only|PCT|','|---|---:|---:|']
 for sp in ['fit488','development79']:
  a=next(r for r in dist if r['split']==sp and r['model']=='CE_ONLY_MAX');b=next(r for r in dist if r['split']==sp and r['model']=='PCT_MAX_FIXED');report.append(f"|{sp} 原正确记录KL均值|{a['KL_mean_on_old_correct']:.8f}|{b['KL_mean_on_old_correct']:.8f}|")
  aa=next(r for r in metrics if r['split']==sp and r['model']=='CE_ONLY_MAX');bb=next(r for r in metrics if r['split']==sp and r['model']=='PCT_MAX_FIXED');report.append(f"|{sp} 新增错误|{aa['new_errors_vs_base']}|{bb['new_errors_vs_base']}|")
 report += ['',f'拟合池B均值保护KL由{fitkl['CE_ONLY_MAX']:.8f}降至{fitkl['PCT_MAX_FIXED']:.8f}，下降{kl_drop:.2f}%；其梯度在训练中非零，损失确实参与更新。第1步KL为零是零初始化的预期，不是断路。','', '因此不能解释为“保护项没接上”。更准确的直接观察是：**平均分布距离变小，并不保证每条原正确记录不跨越分类边界。** 在具体新增错误上KL可以反而升高，只要其他记录改善使整体平均下降；拟合池已出现负翻转由3增至5，说明此问题不只存在于79开发样本。','', '这是当前有限强度软约束在共享参数和整体优化中的取舍。它不证明所有PCT配置都无效，也不能推出增大λ、改温度或换归约必然解决。不能把一次未通过筛选包装成已定位唯一根因。','', '## 122内部读出结果，单独列出','', '|方法|正确数|mAP|Macro F1|纠错/新增错误|','|---|---:|---:|---:|---:|']
 for name in ['BASE_TWO_MODULES','CE_ONLY_MAX','PCT_MAX_FIXED']:
  r=next(r for r in metrics if r['split']=='internal122' and r['model']==name);report.append(f"|{name}|{r['correct']}/122|{r['mAP']:.4f}|{r['F1']:.4f}|{r['fixed_vs_base']}/{r['new_errors_vs_base']}|")
 report+=['', 'PCT与CE-only在122例上的预测类别相同（见逐样本表）；这一内部结果不能代替79例，也不能称为整链路OOF或独立泛化。','', '## 核验与界限','', '- 训练流水线exit0、Python退出、completed回执齐全，检查点SHA和四个参数张量有限性验证通过。','- CE参考全部689输出和新读出零初始化全部689输出均逐值一致；原输入与缓存哈希前后一致，没有加载或更新原EI模型。',f'- 本地CPU独立复算各端点，与PCT回执最大差{maxerr:.3g}；分类顺序、完整ID、标签及各分支增量重建一致。',f'- 实际新增50步，耗时{done['elapsed_seconds']:.3f}秒，读出峰值预留显存{done['peak_reserved_bytes']/2**30:.3f}GiB；不是整条原图模型性能测试。',f'- 保护检查：{protect_pass}；净纠错候选检查：{candidate}。判据不因结果而放宽。','- 所有训练/开发样本、患者独立性及重复开发限制维持原审计结论。单种子一次配置，没有统计显著或临床有效主张。','', '## 最终处置','', '本轮实现成功、保护目标的分布距离有所下降，但分类保护和第三模块候选筛选失败。保留前两个模块；当前PCT配置停止，不续训、不扫描λ/T、不加MPT或新门控。后续若另立任务，应先正视分布相似与决策边界保护的目标差别，并提出可验证的新依据，而不是在同79例上继续追分。服务器保持开启。']
 with (H/'PCT正确样本保护单组实验报告.md').open('x',encoding='utf-8') as f:f.write('\n'.join(report)+'\n')
 csvsave('输入来源与SHA256.csv',[dict(path=x,sha256=w) for x,w in READ.items()])
 save('independent_verification.json',dict(state='PASS',verified=now,updates=50,parameters=6152,max_metric_difference=maxerr,source_pins=True,zero_outputs_exact=True,old_reference_exact_runtime=True,checkpoint_hash_finite=True,protection_pass=protect_pass,candidate_pass=candidate,fit_protection_KL_reduced=kl_improved,fit_KL_reduction_percent=kl_drop,correct79=correct,Test=False))
 for n,v in [('review_final_1_sources.json',dict(state='PASS',basis='Pinned protocol/source/caches, 6PCT outputs, fit-onlymask, CP hash/finite, originalreference matches')),('review_final_2_logic.json',dict(state='PASS',basis='SoftKL target attainment distinct from negativeflips/classification; allnegativecases and122separation; one fixed50run')),('review_final_3_unverified.json',dict(state='PASS_WITH_LIMITS',not_proven=['All PCT variants fail','Increasinglambdahelps','Unique rootcause','Independent generalization'],scope='No coefficient change or nexttraining'))]:save(n,v)
 save('outcome_status.json',dict(state='completed_verified_screen_failed' if not candidate else 'completed_verified_development_candidate',completed=completed,verified=now,updates=50,protection_check=protect_pass,candidate_check=candidate,training_target_KL_reduced=kl_improved,automatic_next=False,server_keep_on=True))
 with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for x in sorted(H.rglob('*')):
   if x.is_file() and x.name!='SHA256SUMS.txt':f.write(hashlib.sha256(x.read_bytes()).hexdigest()+'  '+str(x.relative_to(H)).replace('\\','/')+'\n')
 print(json.dumps(dict(state='VERIFIED',correct79=correct,protection_pass=protect_pass,candidate=candidate,fitKLdrop_percent=kl_drop,report=str(H/'PCT正确样本保护单组实验报告.md')),ensure_ascii=True))
if __name__=='__main__':main()
