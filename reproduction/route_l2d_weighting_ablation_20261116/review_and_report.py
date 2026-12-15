from pathlib import Path
from datetime import datetime,timezone
import sys,csv,json,hashlib,time
sys.dont_write_bytecode=True
import numpy as np
import torch
from torch.nn import functional as F
from single_label_metrics import evaluate
O=Path(__file__).resolve().parent;P=O.parent/'route_l2d_candidate_conditioned_screen_20261115';START=time.perf_counter();READS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reg(p):
    p=Path(p);h=sha(p)
    if p in READS:assert READS[p]==h
    READS[p]=h;return p
def j(p):return json.loads(reg(p).read_text(encoding='utf-8-sig'))
def rc(p):
    with reg(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def load(p):
    with np.load(reg(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def wj(n,x):
    with (O/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(n,rr):
    assert rr
    with (O/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
protocol=j(O/'protocol.json');done=j(O/'run/completed.json');seal=j(O/'run/terminal_sealed.json')
for p,h in protocol['source_SHA256'].items():assert sha(reg(p))==h
for n,h in protocol['script_SHA256'].items():assert sha(reg(O/n))==h
assert done['updates']==200 and done['new_fits']==1
trace=rc(O/'run/training_trace.csv');assert [int(r['step']) for r in trace]==list(range(1,201))
cp=reg(O/'run/B_terminal0200.pt');assert sha(cp)==done['checkpoint_SHA256']==seal['checkpoint_SHA256']
sd=torch.load(cp,map_location='cpu',weights_only=True)['state_dict']
assert sum(a.numel() for a in sd.values())==9
src=j(P/'execution_protocol.json')['sources']
v=load(src['prepared_views']);t=load(src['prepared_training'])
g=t['R2_gains'];pos=g==1;neg=g==-1
weights=np.where(pos,(12/26)/pos.sum(),(14/26)/neg.sum())
rr=rc(O/'fixed_row_weights.csv')
assert np.array_equal(np.array([float(r['B_weight']) for r in rr]),weights)
assert np.array_equal(np.array([r['record_id'] for r in rr]),t['R2_record_ids'])
assert abs(weights[pos].sum()-12/26)<1e-14 and abs(weights[neg].sum()-14/26)<1e-14
saved=rc(O/'run/comparison_metrics.csv');checks=[];comparison={};changed=[]
for sub,ik in [('fit488','fit_indices'),('internal122','internal_indices')]:
    z=load(O/f'run/{sub}_predictions.npz');old=load(P/f'run/{sub}_predictions.npz');ix=v[ik]
    for key in ['record_ids','labels','anchor_logits','candidate_logits','R1_logits','R2_logits']:assert np.array_equal(z[key],old[key])
    assert np.array_equal(v['record_ids'][ix],z['record_ids'])
    with torch.inference_mode():score=F.linear(torch.tensor(v['R1_R2_candidate_conditioned'][ix].copy()),sd['decision.weight'],sd['decision.bias']).squeeze(1).numpy()
    logits=np.where((score>0)[:,None],z['candidate_logits'],z['anchor_logits'])
    assert np.array_equal(score,z['B_score']) and np.array_equal(logits,z['B_logits'])
    y=z['labels'];bp=logits.argmax(1);rp=z['R2_logits'].argmax(1);diff=(score>0)!=(old['R2_score']>0)
    comparison[sub]=dict(all_predictions_equal=bool(np.array_equal(bp,rp)),prediction_differences=int((bp!=rp).sum()),
        action_differences=int(diff.sum()),same_class_action_differences=int((diff&(bp==rp)).sum()),
        B_correct=int((bp==y).sum()),R2_correct=int((rp==y).sum()))
    for name,a in [('ANCHOR',z['anchor_logits']),('R1',z['R1_logits']),('B',logits),('R2',z['R2_logits'])]:
        m=evaluate(a,y)['metrics']['softmax'];row=next(q for q in saved if q['subset']==sub and q['model']==name)
        for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:
            delta=m[k]-float(row[k]);assert delta==0
            checks.append(dict(subset=sub,model=name,metric=k,recomputed=m[k],saved=float(row[k]),difference=delta))
    for i in np.flatnonzero(diff):
        changed.append(dict(subset=sub,record_id=str(z['record_ids'][i]),true_label=int(y[i]),B_pred=int(bp[i]),R2_pred=int(rp[i]),
            B_score=float(score[i]),R2_score=float(old['R2_score'][i]),B_adopt=bool(score[i]>0),R2_adopt=bool(old['R2_score'][i]>0)))
wc('independently_recomputed_metrics.csv',checks)
if changed:wc('B_R2_action_differences.csv',changed)
wj('review_receipt.json',dict(state='PASS_SINGLE_WEIGHTING_ABLATION_RECONSTRUCTION',
    weights_formula_exact=True,positive_negative_FP64_mass_preserved=True,source_hashes_unchanged=True,
    checkpoint_logits_reconstructed_bitwise=True,all56_metrics_recomputed_exactly=True,
    B_vs_R2=comparison,new_training_reruns=0,original_model_forward=0,Test=False,DEV79=False,
    purpose='Mechanism dissection,not best-model selection',no_auto_followup=True))
table=[]
for sub,cn in [('fit488','拟合488'),('internal122','内部122')]:
    for name,desc in [('ANCHOR','固定锚点'),('R1','26条原监督'),('B','109条符号组内逐条等权'),('R2','109条按记录分配权重')]:
        r=next(q for q in saved if q['subset']==sub and q['model']==name)
        table.append('|'+ '|'.join([cn,desc,r['correct']]+[f'{float(r[k])*100:.6f}' for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']])+'|')
report=f'''# 补充动作监督与按记录权重：单组机制消融

## 结论

**B组也达到116/122，与R2的全部122条预测类别逐项一致。** 两者相对锚点均纠正5例、没有新增错误。因此不能将116例正确或全部分类收益归功于按记录分配权重。

R2相对B的额外价值是本批内部记录上的排序改善：mAP增加0.151449个百分点，mAUC增加0.090161个百分点；没有新增分类纠错。拟合侧R2反而比B少正确1条，mAP、mAUC也略低，不能写成全面优越或稳定泛化。

现有证据更支持“补充动作监督设置可以实现额外分类收益，按记录权重在本固定配置下进一步改善内部排序”。不是新网络或新损失得到验证。

## 1. 唯一改变

B与R2使用相同109条偏好、82个记录ID、相同候选条件8维输入和冻结标准化、相同Linear(8,1)与偏置、相同0初始化、相同正负监督总质量、相同Adam0.001和200步、种子0、CPU FP32及确定性配置。

**本轮从0初始化，不从R2终点继续训练。** 固定平局规则仍为保留锚点，分数大于0才采用候选；未加入病例约束、概率混合、输出恢复或新阈值。

唯一改变是权重：R2按不同记录及其动作分配权重；B在每种正负符号内部逐条等权。实际38条正向、71条负向，权重分别为：

- gain=+1：w=(12/26)/38=0.012145748987854251。
- gain=-1：w=(14/26)/71=0.007583965330444203。

不是109条全局1/109，也没有改变正负总质量12/26和14/26。FP64权重只转换一次FP32，与原训练精度约定相同；没有在训练中再次归一化或改变来源比例。

## 2. 执行与完整结果

只新增一组B，200步全部完成。0步610条锚点logits逐值复现，梯度有限、非零且与解析导数一致，预检无参数更新。原EI、MSRA、第二模块和动作生成器未加载或更新。终点权重先保存封存，再打开内部标签数组，只有终点评价，没有按内部指标选中间步。

以下均为百分数；mAP、mAUC采用统一Softmax口径，P、R、F1均Macro。

|集合|条件|正确数|mAP|mAUC|mS2|P|R|F1|Accuracy|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

R1→B：内部112→116，纠正4条、无新增错误；但mAP下降0.034622个百分点、mAUC下降0.154179个百分点，不能写成全部指标改善。拟合460→455，新增5条相对R1错误。相同的是200次更新上限，26行与109行每步运算量并不完全相同。

B→R2：内部正确记录和全部预测类别一致；拟合455→454，R2新增1条相对B错误。完整总体、逐类AP/AUC、Macro指标和混淆矩阵分别另存，不按有利指标数量认定优劣。

## 3. 相同正确数为何排序不同

内部B与R2共有{comparison['internal122']['action_differences']}条动作不同，但这些动作切换没有改变最终类别。两种完整输出对同一类别可给出不同概率，改变跨记录排序。因此R2的mAP/mAUC额外提高是排序价值，不是新增纠错或病灶信息。

拟合动作与分类差异另见B_R2_action_differences.csv。不能由一组结果将所有排序差异归为概率校准改善，未进行独立校准验证。

## 4. 机制贡献应如何表述

- 可以保留：在相同输入和线性选择头下，109条扩充监督设置即使不按记录分配权重，也能复现116条分类结果；R2的权重设置进一步提高本批内部排序指标。
- 不应再写：按记录权重带来4条额外分类纠错；9参数头本身原创；增加数据独立病例数；同一总权重自动保证可靠性；所有类别均改善。
- R1→B仍是完整扩充设置的比较，新增动作来源、记录覆盖及组内分布相连，不能归功于某一条记录、某一模态或某一种病灶。
- B→R2只有每行权重改变，因此在此固定配置下可以把观察到的排序差异对应到该权重设置及其优化轨迹，但单种子不证明稳定性或独立泛化。
- 普通线性选择就是当前架构，不再额外训练一个数学相同的头作为“新对照”。

## 5. 验收、局限与停止

B内部原保护条件通过，但拟合侧完整保护仍失败：原多参照并集缺5条，PCV召回低于原下限，多项总体指标也未满足包络。R2原有完整拟合保护失败结论不变；本轮不放宽合同，也不选B或R2为新的已通过最终模型。

内部122条反复用于开发，上游已见全部610条，不能称完整链路折外或患者级独立验证。患者、眼别和检查映射仍未知；dry拟合15条、内部4条。所有结论仅为本固定开发配置的机制证据。

独立审查由新终点权重和冻结输入重建分数、选择及四类输出，两集合逐值一致；56项总体指标重新计算与保存值完全一致；权重公式、正负总质量、200步计数、原文件哈希前后不变均核验。

本轮是机制消融，不是再挑最好模型。保留原R2及全部旧实验，不追加种子、重训、阈值或权重搜索，不自动开始下一项实验。

## 6. 产物

protocol.json；fixed_row_weights.csv；weight_mass_by_source.csv；initialization_and_gradient_receipt.json；run/training_trace.csv；run/B_terminal0200.pt；run/terminal_sealed.json；run/comparison_metrics.csv；run/per_class_metrics.csv；run/pairwise_contrasts.csv；run/per_record_predictions.csv；两集合预测NPZ；run/protection_gates.json；review_receipt.json；独立复算、来源及哈希清单。

新检查点SHA256：`{done['checkpoint_SHA256']}`。本轮新增训练1组、200步；代码内预检、训练与评价总耗时约{done['elapsed_seconds']:.3f}秒，外部Python依赖启动不计入该数字。无GPU、无原图或原模型前向、无79例或Test访问。
'''
with (O/'补充监督与记录权重机制消融报告.md').open('x',encoding='utf-8') as f:f.write(report)
for p,h in READS.items():assert sha(p)==h,p
wc('review_source_manifest.csv',[dict(path=str(p),SHA256_before=h,SHA256_after=sha(p),unchanged=True) for p,h in READS.items()])
wj('execution_log.json',dict(command=f'D:/python/python.exe {__file__}',review_completed_utc=datetime.now(timezone.utc).isoformat(),
    review_seconds=time.perf_counter()-START,training_and_evaluation_seconds=done['elapsed_seconds'],
    inputs_read=[str(p) for p in READS],actual_new_fits=1,actual_new_updates=200,review_updates=0,
    original_model_forward=0,GPU=False,Test=False,DEV79=False,no_auto_followup=True))
paths=set(READS)
for r in rc(O/'source_manifest.csv'):
    p=Path(r['path']);assert sha(p)==r['SHA256_before']==r['SHA256_after'];paths.add(p)
paths|={p for p in O.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'}
with (O/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for p in sorted(paths,key=lambda p:str(p).lower()):f.write(sha(p)+'  '+str(p)+'\n')
print(json.dumps(dict(comparison=comparison,report=str(O/'补充监督与记录权重机制消融报告.md'),new_fits=1,updates=200),ensure_ascii=True,indent=2))
