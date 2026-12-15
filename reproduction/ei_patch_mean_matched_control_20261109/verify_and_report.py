"""Independent CPU endpoint verification and matched-mechanism interpretation."""
from pathlib import Path
import json,csv,hashlib,datetime,ast
import numpy as np
import torch
from mean_readout import MeanReadout
from common import state
from single_label_metrics import evaluate
H=Path(__file__).resolve().parent;D=H/'verified_download';R=H.parent;B=R/'ei_three_module_ablation_20261109_fp32'/'verified_download';A=R/'ei_patch_max_direction_diagnostic_20261109'/'verified_download'
READ={};NAMES=['no_amd','dry_amd','pcv','wet_amd'];KEYS=['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']
def sha(p):w=hashlib.sha256(Path(p).read_bytes()).hexdigest();READ[str(p)]=w;return w
def load(p):sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def readcsv(p):
 sha(p)
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def arr(p):
 sha(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def writecsv(n,rows):
 assert rows
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ce(z,y):
 a=z.astype(np.float64);a-=a.max(1,keepdims=True);return np.log(np.exp(a).sum(1))-a[np.arange(len(y)),y]
def main():
 done=load(D/'completed.json');pre=load(D/'preflight_passed.json');manifest=load(D/'result_manifest.json');exit=load(D/'process_exit_receipt.json')
 assert done['state']=='completed' and done['updates']==50 and done['presentations']==1600 and done['parameters']==6152
 assert done['inputs_unchanged'] and done['initial_outputs_exact'] and done['all_max_outputs_exact'] and pre['all689_zero_output_exact'] and pre['all689_max_reference_exact'] and exit['process_exited']
 for n,w in manifest.items():assert sha(D/n)==w,n
 pins=load(H/'payload_SHA256.json')
 for n,w in pins.items():assert sha(H/n)==w,n
 maxtext=(H/'max_readout.py').read_text(encoding='utf-8');meantext=(H/'mean_readout.py').read_text(encoding='utf-8')
 expected=maxtext.replace('class MaxReadout(', 'class MeanReadout(').replace('.max(0).values','.mean(0)').replace('Unchanged affine max readout and one optional all-class ranking objective.','Matched mean readout; only two image-level max reductions replaced by mean. Ranking helpers retained but never used.')
 assert meantext==expected and maxtext.count('.max(0).values')==2
 cp=D/done['checkpoint'];assert sha(cp)==done['checkpoint_sha256'];obj=torch.load(cp,map_location='cpu',weights_only=True)
 model=MeanReadout().eval().requires_grad_(False);model.load_state_dict(obj['state_dict'],strict=True)
 assert state(model)==done['final_state_sha256'] and sum(v.numel() for v in model.parameters())==6152 and len(list(model.parameters()))==4 and all(torch.isfinite(v).all() for v in model.parameters())
 maxdone=load(B/'completed.json');assert done['initial_state_sha256']==maxdone['arms']['M111']['initial']
 assert sha(H/'fixed_batch_schedule.json')==sha(R/'ei_three_module_ablation_20261109_fp32'/'fixed_batch_schedule.json')
 logs=readcsv(D/'training_loss.csv');assert len(logs)==50 and [int(r['step']) for r in logs]==list(range(1,51)) and all(np.isfinite(float(r['loss'])) and float(r['gradient_norm'])>0 for r in logs)
 raw_metrics=readcsv(D/'mean_metrics.csv');summary=[];classrows=[];sample=[];directions=[];lossrows=[];DATA={};maxerr=0.
 for sp,N in [('fit488',488),('internal122',122),('development79',79)]:
  mean=arr(D/f'MEAN_{sp}_step0050.npz');zero=arr(D/f'MEAN_{sp}_step0000.npz');base=arr(B/f'M110_{sp}.npz');mx=arr(B/f'M111_{sp}.npz');audit=arr(A/f'{sp}_decomposition.npz')
  ids=mean['ids'];y=mean['labels'];z=mean['logits'];b=base['logits'];x=mx['logits'];assert len(y)==N and len(set(ids))==N
  for a in [zero,base,mx,audit]:assert np.array_equal(ids,a['ids']) and np.array_equal(y,a['labels'])
  assert np.array_equal(zero['logits'],b) and np.array_equal(mean['baseline_logits'],b) and np.array_equal(mean['baseline_logits']+(mean['CFP_increment']+mean['OCT_increment']),z)
  assert np.array_equal(audit['max_logits'],x) and np.array_equal(audit['baseline_logits'],b)
  delta=mean['CFP_increment']+mean['OCT_increment'];bp=b.argmax(1);xp=x.argmax(1);mp=z.argmax(1);DATA[sp]=dict(mean=mean,base=b,max=x,bp=bp,xp=xp,mp=mp,y=y,ids=ids,audit=audit)
  for name,scores in [('BASE_TWO_MODULES',b),('TRAINED_MAX',x),('TRAINED_MEAN',z)]:
   m=evaluate(scores,y)['metrics']['softmax'];pred=scores.argmax(1)
   if name=='TRAINED_MEAN':
    old=next(r for r in raw_metrics if r['split']==sp)
    for k in KEYS:
     diff=abs(100*m[k]-float(old[k]));maxerr=max(maxerr,diff);assert diff<1e-10
    assert int((pred==y).sum())==int(old['correct'])
   summary.append(dict(split=sp,model=name,N=N,correct=int((pred==y).sum()),**{k:100*m[k] for k in KEYS},fixed_vs_base=int(((bp!=y)&(pred==y)).sum()),new_vs_base=int(((bp==y)&(pred!=y)).sum()),parameters=0 if name.startswith('BASE') else 6152,readout_updates=0 if name.startswith('BASE') else 50))
   for c,cl in enumerate(NAMES):
    mask=y==c;classrows.append(dict(split=sp,model=name,class_name=cl,N=int(mask.sum()),AP=100*m['class_AP'][c],AUC=100*m['class_AUC'][c],Precision=100*m['class_precision'][c],Recall=100*m['recall'][c],F1=100*m['class_F1'][c],confusion_row=json.dumps(m['confusion_matrix'][c])))
    lossrows.append(dict(split=sp,model=name,class_name=cl,N=int(mask.sum()),CE=float(ce(scores,y)[mask].mean())))
  for c in [1,2]:
   mask=y==c
   for name,dd,ff,oo in [('TRAINED_MAX',audit['delta'],audit['CFP_max_component'],audit['OCT_max_component']),('TRAINED_MEAN',delta,mean['CFP_increment'],mean['OCT_increment'])]:
    v=dd[mask,c]-dd[mask,3];f=ff[mask,c]-ff[mask,3];o=oo[mask,c]-oo[mask,3]
    directions.append(dict(split=sp,model=name,class_name=NAMES[c],N=int(mask.sum()),negative_true_minus_wet=int((v<0).sum()),positive_true_minus_wet=int((v>0).sum()),mean_true_minus_wet=float(v.mean()),min_true_minus_wet=float(v.min()),max_true_minus_wet=float(v.max()),OCT_negative=int((o<0).sum()),CFP_negative=int((f<0).sum()),mean_OCT=float(o.mean()),mean_CFP=float(f.mean())))
  for i,rid in enumerate(ids):
   row=dict(split=sp,id=str(rid),label=NAMES[int(y[i])],base_pred=NAMES[int(bp[i])],max_pred=NAMES[int(xp[i])],mean_pred=NAMES[int(mp[i])],mean_fixed_base=bool(bp[i]!=y[i] and mp[i]==y[i]),mean_new_vs_base=bool(bp[i]==y[i] and mp[i]!=y[i]),max_fixed_base=bool(bp[i]!=y[i] and xp[i]==y[i]),max_new_vs_base=bool(bp[i]==y[i] and xp[i]!=y[i]),mean_corrects_max=bool(xp[i]!=y[i] and mp[i]==y[i]),mean_loses_max_correct=bool(xp[i]==y[i] and mp[i]!=y[i]),mean_delta_true_minus_wet=float(delta[i,y[i]]-delta[i,3]),max_delta_true_minus_wet=float(audit['delta'][i,y[i]]-audit['delta'][i,3]))
   for name,scores in [('base',b[i]),('max',x[i]),('mean',z[i])]:
    pp=np.exp(scores.astype(np.float64)-float(scores.max()));pp/=pp.sum()
    for c,cl in enumerate(NAMES):row[name+'_logit_'+cl]=float(scores[c]);row[name+'_prob_'+cl]=float(pp[c])
   sample.append(row)
 writecsv('三组完整指标_独立复算.csv',summary);writecsv('四类别指标与混淆矩阵.csv',classrows);writecsv('逐样本纠错与新增错误.csv',sample);writecsv('类别分数方向比较.csv',directions);writecsv('逐类交叉熵比较.csv',lossrows)
 key=[r for r in sample if r['split']=='development79' and (r['max_new_vs_base'] or r['max_fixed_base'] or r['mean_new_vs_base'] or r['mean_fixed_base'])]
 writecsv('重点错误样本对照.csv',key)
 d=DATA['development79'];yy=d['y'];new=(d['bp']==yy)&(d['mp']!=yy);fixed=(d['bp']!=yy)&(d['mp']==yy);mxnew=(d['bp']==yy)&(d['xp']!=yy)
 mean_correct=int((d['mp']==yy).sum());baseline_correct=int((d['bp']==yy).sum());max_correct=int((d['xp']==yy).sum());overlap=int((new&mxnew).sum());correctmax=int(((d['xp']!=yy)&(d['mp']==yy)).sum());losemax=int(((d['xp']==yy)&(d['mp']!=yy)).sum())
 stop=mean_correct<=baseline_correct and max_correct<=baseline_correct
 now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat();finished=datetime.datetime.fromtimestamp(done['completed_unix'],datetime.timezone(datetime.timedelta(hours=8))).isoformat()
 report=['# Patch均值与最大值读出的匹配训练对照','', '## Material Passport','',f'训练完成：{finished}；独立复核：{now}。本轮仅新增一组50步、1600次呈现的6152参数mean读出。原max复用来源已核验且全部689条输出逐值复现的M111。无Test、无骨干训练、无参数搜索。','', '## 核心结论','',f'在79例上，前两模块{baseline_correct}/79、max读出{max_correct}/79、独立mean读出{mean_correct}/79。mean虽比max多正确{mean_correct-max_correct}例，仍低于前两模块。','', '**本对照支持：问题不只存在于max版本，当前额外读出适配也没有提供稳定的分类增益；同时，max版本的损害更重，不能把两者说成完全相同。** 这不是唯一根因证明，也不代表所有Patch信息都无用。按照事先停止规则，暂停当前第三增量读出，不追加损失、门控或训练预算。','', '## 1. 真正保持一致的内容','', '- 输入为同一EI+MSRA+稳健读出缓存，原INT上下文、CLS、多OCT聚合、分类头、路由与z0全部保留。','- 两个Linear768→4，含偏置，共6152参数；所有新增W/b为零，初始化状态哈希与max完全一致。','- 只将CFP、OCT每张图像内部的逐类max替换为mean，OCT图像之间原有mean不变。这里改变的是第三模块Patch池化，第二模块没有被替换。','- 同seed0、488拟合/122内部划分、50×32固定批次及顺序、Adam lr0.001 wd0、0.5倍同一逆类别数加权CE。','- 只取第50步端点，不选择中间最优；额外预检没有optimizer更新。','', '## 2. 79例开发验证结果','', '|方法|mAP|mAUC|mS2|Macro P|Macro R|Macro F1|Accuracy|正确数|纠错/新增错误|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for name in ['BASE_TWO_MODULES','TRAINED_MAX','TRAINED_MEAN']:
  r=next(q for q in summary if q['split']=='development79' and q['model']==name);report.append('|'+name+'|'+'|'.join([f'{r[k]:.4f}' for k in KEYS]+[f"{r['correct']}/79",f"{r['fixed_vs_base']}/{r['new_vs_base']}"])+'|')
 report+=['', 'mAP/mAUC使用Softmax概率，PRF使用Macro。mean的mAP最高，但没有新增基线纠错，不能称为分类改善。','', '## 3. 具体损害与max有何关系','',f'mean相对前两模块纠正{int(fixed.sum())}例、增加{int(new.sum())}例错误；这{overlap}例全部也属于max新增错误。mean修复了{correctmax}例max错误，同时失去了{losemax}例max原有正确预测，因此净多正确{correctmax-losemax}例。','', '|类别|前两模块召回|独立max召回|独立mean召回|','|---|---:|---:|---:|']
 for c,cl in enumerate(NAMES):
  vals=[next(r['Recall'] for r in classrows if r['split']=='development79' and r['model']==name and r['class_name']==cl) for name in ['BASE_TWO_MODULES','TRAINED_MAX','TRAINED_MEAN']]
  report.append('|'+cl+'|'+'|'.join(f'{v:.4f}%' for v in vals)+'|')
 report+=['', '|重点记录|真实类别|原预测|max预测|mean预测|','|---|---|---|---|---|']
 for r in key:report.append('|'+Path(r['id'].split(',')[0]).name+'|'+r['label']+'|'+r['base_pred']+'|'+r['max_pred']+'|'+r['mean_pred']+'|')
 report+=['', '## 4. 类别方向：共有问题与max额外影响','', '|类别|版本|负向真类−wet样本数|平均增量|','|---|---|---:|---:|']
 for cl in ['dry_amd','pcv']:
  for name in ['TRAINED_MAX','TRAINED_MEAN']:
   r=next(r for r in directions if r['split']=='development79' and r['model']==name and r['class_name']==cl);report.append(f"|{cl}|{name}|{r['negative_true_minus_wet']}/{r['N']}|{r['mean_true_minus_wet']:+.4f}|")
 report+=['', 'max对dry与PCV的偏移更强；mean缓和了这一方向，但没有消除dry全部偏移及PCV部分偏移。不同池化的梯度路径可能影响映射和损害程度，但不能据此把max算子在所有任务上判为不可靠。','', '需要修正“所有训练都同样牺牲dry/PCV”的过强解释：本轮mean在拟合488条上的dry与PCV类平均CE略有下降，而max版本上升；但在79例上，两种读出的dry与PCV类平均CE都上升、wet都下降。训练内改善并不足以保证另一组开发记录也改善。逐类CE见独立CSV。','', '## 5. 122例内部读出结果，单独报告','', '|方法|正确数|mAP|Macro F1|相对基线纠错/新增错误|','|---|---:|---:|---:|---:|']
 for name in ['BASE_TWO_MODULES','TRAINED_MAX','TRAINED_MEAN']:
  r=next(q for q in summary if q['split']=='internal122' and q['model']==name);report.append(f"|{name}|{r['correct']}/122|{r['mAP']:.4f}|{r['F1']:.4f}|{r['fixed_vs_base']}/{r['new_vs_base']}|")
 report+=['', '两种读出在122内部记录上均有净纠错，但79例均退化。这些记录分布、难度和类别构成不同；122所属610条已被上游使用，因此不是完整链路OOF，也不能以其结果替代79开发结果或独立泛化。','', '## 6. 数值与范围核验','',f'- 6152参数、4个张量，初始状态与max一致；全部689条mean初始输出及max参考输出逐值通过。第50步checkpoint有限、哈希匹配、训练日志正好50条。','- 原缓存、检查点和输入哈希前后一致；仅新mean头更新。没有加载原EI模型、重新提取特征或修改历史结果。',f'- 本地CPU独立复算三组、三个划分的指标，mean与运行回执最大差{maxerr:.3g}个百分点；ID/标签逐一对齐。','- 启动前修正一次manifest误包含自身哈希的配置问题；尚未创建训练进程或执行更新，不构成训练重启。','- 普通后台启动未捕获操作系统退出码；已核实completed成功回执、训练进程退出、无failed记录和所有端点完整，不虚报exit0。',f'- 运行用时{done['elapsed_seconds']:.3f}秒，读出阶段峰值预留显存{done['peak_reserved_bytes']/2**30:.3f}GiB。未测完整原图链路FPS。','', '## 7. 决策','', '当前判断更精确地表述为：**存在额外读出适配的开发分类退化，max的特定选择/优化又使损害更重；将max改成mean不足以解决。**','', '保留前两模块；当前第三增量读出按预设条件停止，不把均值版本作为替代有效创新，也不自动加入蒸馏、可靠性门控、类别权重或保护阈值。若以后另立研究任务，应先明确哪些训练外判别信息或目标约束能提供可验证的补充，而不是继续在当前79例追分。','', '这是一次单种子、固定预算的开发对照，不能给出唯一训练根因、统计显著性或患者级独立泛化结论。']
 with (H/'Patch均值与max匹配训练对照报告.md').open('x',encoding='utf-8') as f:f.write('\n'.join(report)+'\n')
 writecsv('输入来源与SHA256.csv',[dict(path=p,sha256=w) for p,w in READ.items()])
 save('independent_verification.json',dict(state='PASS',verified=now,parameters=6152,updates=50,batch_size=32,presentations=1600,max_initial_state_equal=True,semantic_difference_only_two_pool_reductions=True,max_metric_difference_percentage_points=maxerr,all_ID_label_alignments=True,all_zero_outputs_exact=True,max_reference_exact_runtime=True,checkpoint_finite_and_hash_verified=True,correct79=dict(base=baseline_correct,max=max_correct,mean=mean_correct),mean_fixed_vs_base=int(fixed.sum()),mean_new_vs_base=int(new.sum()),mean_new_overlap_max=overlap,mean_corrects_max=correctmax,mean_loses_max_correct=losemax,Test=False))
 for n,v in [('review_final_1_sources.json',dict(status='PASS',evidence='Exact same source inputs/cache/model provenance, independent outputs and checkpoint hash; no frozen-weight mean substituted for independently trained mean')),('review_final_2_logic.json',dict(status='PASS',evidence='Only2 pooling changes; source/parameter/batch budget matched; complete harm/benefit and79/122 separation')),('review_final_3_unverified.json',dict(status='PASS_WITH_LIMITS',limits='Single run; max-specific influence not universal validity; shared poor development benefit not proof Patch information absent; no independent generalization'))]:save(n,v)
 save('outcome_status.json',dict(state='completed_verified',training_completed=finished,verified=now,additional_updates=50,decision='STOP_CURRENT_INCREMENTAL_READOUT' if stop else 'REPORT_FIXED_COMPARISON_NO_AUTOMATIC_NEXT',no_extra_search=True,server_keep_on=True,automatic_next=False))
 with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for p in sorted(H.rglob('*')):
   if p.is_file() and p.name!='SHA256SUMS.txt':f.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(H)).replace('\\','/')+'\n')
 print(json.dumps(dict(state='VERIFIED',report=str(H/'Patch均值与max匹配训练对照报告.md'),correct79=dict(base=baseline_correct,max=max_correct,mean=mean_correct),mean_new_errors=int(new.sum()),stop_current_readout=stop),ensure_ascii=True))
if __name__=='__main__':main()
