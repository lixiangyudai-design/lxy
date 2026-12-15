"""Independent zero-update verification plus conditional-loss equivalence check."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import hashlib,json
import numpy as np
import torch
from torch.nn import functional as F
from specialist import redistribute
H=Path(__file__).resolve().parent;R=H.parent.parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def main():
 done=read(H/'completion_and_serial_review.json');assert done['state']=='INITIAL_INTERFACE_PASS_ONLY' and done['parameter_updates']==0
 assert all(sha(p)==d for p,d in done['inputs'].items())
 with np.load(R/'reproduction/ei_local_response_probe_20261106/train_baseline_reference.npz',allow_pickle=False) as z:logits=z['baseline_logits'].astype(np.float64);labels=z['labels']
 split=read(R/'reproduction/ei_local_response_probe_20261106/split_locked.json');fit=np.array(split['fit_indices']);pair=fit[np.isin(labels[fit],[2,3])]
 score=logits[pair];p=np.exp(score-score.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
 base=torch.from_numpy(p);delta=torch.zeros(len(pair),dtype=torch.float64,requires_grad=True);out=redistribute(base,delta)
 conditional=out[:,2]/out[:,2:4].sum(1);target=torch.tensor(labels[pair]==2,dtype=torch.float64)
 bce=F.binary_cross_entropy(conditional,target);nll4=-torch.log(out[torch.arange(len(pair)),torch.from_numpy(labels[pair])]).mean()
 g1=torch.autograd.grad(bce,delta,retain_graph=True)[0];g2=torch.autograd.grad(nll4,delta)[0]
 expected_constant=float(-base[:,2:4].sum(1).log().mean())
 error=float((g1-g2).abs().max());assert error<1e-14 and abs(float((nll4-bce).detach())-expected_constant)<1e-14
 eligible=torch.isin(base.argmax(1),torch.tensor([2,3]));assert int(eligible.sum())==347 and int((~eligible).sum())==2
 assert torch.equal(g1[~eligible],torch.zeros_like(g1[~eligible]))
 save('conditional_objective_equivalence.json',dict(conditions='Same pair records,per-record weighting/reduction,frozen pair mass S;only conditionalPCV/wetallocation changes',
  pair_fit_records=len(pair),routed_fit_records=int(eligible.sum()),nonrouted_pair_records=int((~eligible).sum()),nonzero_conditional_delta_gradients=int((g1!=0).sum()),
  gradient_max_abs_difference=error,binary_BCE=float(bce.detach()),four_class_NLL_on_same_pairs=float(nll4.detach()),constant_negative_log_pair_mass=expected_constant,
  equality='NLL4(pair_records)=BCE_conditional+constant(-log S);gradient equivalent under same sample weights/reduction',
  interpretation='Changing label count alone does not create additional discriminative supervision. This does not prove restricted specialist readout cannot help;it limits mechanism/novelty claims.',
  parameter_updates=0,optimizer_instances=0,Test_access=False))
 # Independently confirm the probability-domain identity from saved arrays.
 with np.load(H/'initial_outputs.npz',allow_pickle=False) as z:
  for s,k in [('train','train'),('val','val')]:
   with np.load(R/f'reproduction/ei_local_response_probe_20261106/{s}_baseline_reference.npz',allow_pickle=False) as ref:
    x=ref['baseline_logits'].astype(np.float64);q=np.exp(x-x.max(1,keepdims=True));q/=q.sum(1,keepdims=True)
    assert np.array_equal(z[k+'_probabilities'],q)
 stamp=datetime.now(timezone(timedelta(hours=8))).isoformat()
 text=f'''# PCV/wet专属接口零更新预检

完成时间：{stamp}。只运行本地CPU新头前向、梯度和概率算术，没有优化器、参数更新、原EI前向或Test访问。没有训练效果结果。

## 接口实现

读取冻结CFP/OCT均值CLS拼接1536维，新头Linear(1536,1)，1537参数，权重和偏置全零。输出是对原PCV/wet条件对数几率的增量，并按原二类概率质量重分配；不是随机重建原分类能力。它属于针对原条件概率的受限增量读出，不是完整DivGI移植，也不是已经成立的新判别模块。

只有原模型预测PCV/wet的记录进入调整，原预测no_amd/dry的记录逐值旁路。真实标签不参与路由，原CLS与概率输入detach。specialist.py使用分正负方向、指数不超过1的等价算式，避免极端增量指数溢出，并在增量0时严格加0；没有根据验证结果搜索温度或门槛。

## 实测核验

- 610条训练与79条开发记录的初始化概率逐值相等，最大差0；预测类别完全一致，仍559/610与70/79。
- 原有mAP、mAUC、mS2、Macro Precision/Recall/F1、Accuracy、逐类指标与混淆矩阵均与原评价的Softmax口径逐项完全相等。
- 独立概率评价入口直接使用概率，不执行Softmax或二次归一化；历史single_label_metrics.py未修改。
- 全批、batch8与尾批初始化输出一致。原logits缓存未改；新接口输出概率，不宣称生成了与原logits逐值相同的新logits。
- 使用拟合488中349条真实PCV/wet记录做一次普通BCE反向连通检查。权重梯度范数2.3539019、偏置0.09543848，均有限非零。349条中347条按原预测进入分支，另外2条原预测dry，不收到专属增量梯度。输入特征/原概率梯度None；反向后清空新头梯度，参数哈希前后不变。
- 合成极端正负增量有限、概率非负、行总质量误差在双精度舍入范围内；原no_amd/dry概率分量与组外旁路保持。这里的增量是合成接口压力输入，不是训练后候选或参数搜索。

## 已知保护边界

初始化逐值保持不保证训练后原34条组内正确样本不变。PCV/wet总概率固定，也不普遍保证四分类argmax永远留在二类组；合成反例仍可从原PCV跳到no_amd。数值稳定是接口性质，不是纠错可靠性。此限制已在numerical_stress.json保留，没有通过修改接受条件掩盖。

## 额外发现：二分类监督的等价性

同一批PCV/wet样本、相同权重和损失归约、原二类总概率S冻结时：

`四分类NLL = 条件二分类BCE - log(S)`。

后项与新头参数无关。因此，把这批样本称为“二分类监督”本身不会产生新的梯度方向。本次349条上，梯度最大差{error:.3g}，损失差等于固定的负log组质量。这是数学条件下的直接核验，不是所有多任务/层级学习都等价；DivGI的多级联合表征训练也不能简化为这里的冻结质量特例。

结论应区分：**初始化/梯度/概率评价接口通过；专属监督带来独立判别信息尚未证明。** 后续如试训，应定位为“受限类别对读出对照”，比较同参数、同初始化的普通条件二分类头与真实层级联合学习，而不能仅把四分类改为二分类就声称有新监督或新创新。

## 下一阶段边界

本轮到预检结束，不自动拟合。下一阶段需先锁定训练数据、样本权重、损失归约、同参数对照与预算，并明确研究的是决策范围约束还是额外层级表征监督；两者不能混在一起归因。固定质量下只改损失名字的对照没有信息价值，不建议执行。

610源记录已参与上游训练，488/122不是完整OOF，79例反复开发，患者映射未知；没有独立泛化、临床有效或模块创新成立结论。
'''
 with (H/'专属接口初始化与梯度预检报告.md').open('x',encoding='utf-8') as f:f.write(text)
 save('independent_review.json',dict(time=stamp,source='PASS:pinned source arrays andmetricunchanged,saved initialization bitwise checked',logic='PASS:parameteridentity,gradientcoverage,probabilitysemantics andconditionalobjective equivalence separately verified',unsupported='PASS:interfacepass not efficacy/novelty/clinical/generalization proof',parameter_updates=0,Test_access=False,next='STOP_NO_FIT'))
 with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for p in sorted(H.iterdir()):
   if p.is_file() and p.name!='SHA256SUMS.txt':f.write(f'{sha(p)}  {p.name}\n')
 print(json.dumps(dict(initialization='PASS',gradients='PASS',metrics='PASS',conditional_loss_gradient_difference=error,routed_fit_records=347,parameter_updates=0,next='STOP_NO_FIT')))

if __name__=='__main__':main()
