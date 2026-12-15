"""Independent coverage verification and source-interface report, no fitting."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv,hashlib,json
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent.parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def main():
 done=read(H/'completion.json');summaries={r['split']:r for r in done['summaries']};interfaces={r['split']:r for r in done['interfaces']}
 records=list(csv.DictReader((H/'coverage_and_protection_cases.csv').open(encoding='utf-8-sig')))
 for name,s in summaries.items():
  rs=[r for r in records if r['split']==name];assert len(rs)==s['N']
  assert sum(r['case_type']=='PROTECT_PAIR_CORRECT' for r in rs)==s['protected_correct_inside_pair']
  assert sum(r['case_type']=='PROTECT_OUTSIDE_CORRECT' for r in rs)==s['protected_correct_outside_pair']
  assert sum(r['case_type']=='POTENTIAL_PAIR_CORRECTION_LABEL_ORACLE_ONLY' for r in rs)==s['potentially_correctable_cross_pair_errors']
  assert sum(r['true_class']==r['baseline_prediction'] for r in rs)==s['baseline_correct']
  assert s['baseline_errors']==s['potentially_correctable_cross_pair_errors']+s['eligible_true_outside_pair_errors']+s['unreachable_errors_outside_routing']
 # A synthetic counterexample: conserving pair mass alone need not preserve a
 # flat4-wayargmax. This is not an observed patient or a trained model output.
 original=np.array([.35,.05,.36,.24]);equal=original.copy();equal[2:]=original[2:].sum()/2
 assert original.argmax()==2 and equal.argmax()==0 and np.array_equal(original[:2],equal[:2])
 save('probability_mass_counterexample.json',dict(kind='SYNTHETIC_INTERFACE_COUNTEREXAMPLE',original=original.tolist(),same_pair_mass_new=equal.tolist(),original_prediction='pcv',new_prediction='no_amd',pair_mass_unchanged=True,other_probabilities_unchanged=True,not_a_patient=True))
 author=read(H/'author_source_manifest.json');assert len(author)==3 and all(sha(r['local'])==r['sha256'] for r in author)
 model=Path(author[0]['local']).read_text(encoding='utf-8');trainer=Path(author[1]['local']).read_text(encoding='utf-8')
 assert 'def root2leaf' in model and 'return y' in model and 'nn.BatchNorm1d' in model and 'logits[i][-1].softmax' in trainer
 metric=R/'reproduction/demo_metric_audit_20261022/single_label_metrics.py';assert sha(metric)=='8a6baefa2336f7f9cdc4b78c1660c428c7ebc598ae289d5882de61ca415fad37'
 edge=[]
 for name in ['train','val']:
  with np.load(R/f'reproduction/ei_local_response_probe_20261106/{name}_baseline_reference.npz',allow_pickle=False) as z:
   x=z['baseline_logits'].astype(np.float64);pred=x.argmax(1);q=np.exp(x-x.max(1,keepdims=True));q/=q.sum(1,keepdims=True);eligible=np.isin(pred,[2,3]);gap=(q[:,2]+q[:,3])/2-q[:,:2].max(1)
   edge.append(dict(split=name,eligible=int(eligible.sum()),min_half_pair_mass_minus_outside_max=float(gap[eligible].min()),eligible_with_nonpositive_gap=int((gap[eligible]<=0).sum()),interpretation='Current cached eligible records stay inpair for any conditional split because gap>0. Not a universal guarantee.'))
 save('current_cache_mass_margin.json',edge)
 stamp=datetime.now(timezone(timedelta(hours=8))).isoformat();v=summaries['development79']
 text=f'''# PCV/wet专属判别覆盖范围与接口审计

完成时间：{stamp}。本轮只读现有训练/验证缓存及源码，执行概率算术。没有新模型、训练、反向、优化器、GPU或Test访问。

## 固定当前基线与推理范围

对象为当前EI+MSRA+多OCT均值+稳健读出基线，四类顺序no_amd、dry_amd、pcv、wet_amd。训练610条、开发验证79条，ID/标签与已核验输出对齐。既定488/122是610条的两个子集，表格分集合用于追溯，不能将它们相加当作新增样本。

本轮评估一个可审查的拟议范围：**仅当原基线预测为PCV或wet时，允许专属判别调整两类之间的分配；原预测no_amd/dry的记录保持原输出。** 这个入口只使用原预测，不使用真实标签。真实标签只用于覆盖统计与未来训练集二分类监督。

## 覆盖与保护数量

| 集合 | 当前正确 | 潜在可纠PCV↔wet错误 | 组内需保护正确 | 组外需保护正确 | 路由组内但真类为其他类 | 路由组外错误 |
|---|---:|---:|---:|---:|---:|---:|
'''
 for name in ['train610','fit488','internal122','development79']:
  s=summaries[name];text+=f'|{name}|{s["baseline_correct"]}/{s["N"]}|{s["potentially_correctable_cross_pair_errors"]}|{s["protected_correct_inside_pair"]}|{s["protected_correct_outside_pair"]}|{s["eligible_true_outside_pair_errors"]}|{s["unreachable_errors_outside_routing"]}|\n'
 text+='''
79例共有41条会进入拟议分支：34条原本正确、4条PCV↔wet错误、3条真实dry却被原模型判成PCV/wet的错误。后二分类分支无法把这3条恢复为dry。另有2条组外错误（dry→no_amd、PCV→dry）不会进入分支，也不能由其纠正。

如果4条目标错误全部纠正且不损害任何原正确记录，79例最高74/79。这是使用真实标签计算的理想覆盖上界，不是预期性能、可部署选择规则或接受门槛。同理122例理想覆盖上界120/122，不代表模型能达到。

## 开发79例的4条目标记录

'''
 for r in records:
  if r['split']=='development79' and r['case_type']=='POTENTIAL_PAIR_CORRECTION_LABEL_ORACLE_ONLY':text+=f'- {r["record_id"]}：{r["true_class"]}→{r["baseline_prediction"]}。\n'
 text+='''
## 训练资源是否足够做接口预检

已有当前版本的CFP和OCT均值CLS均为768维，拼接1536维，N=610/79；还有原始Patch四区摘要N×6144。所有ID、标签和基线分数对齐；本轮不按结果选择特征家族。最低成本接口预检可以先用现有CLS，不需要新的图像提取、下载骨干或医生标注。

如果后续沿用现有内部划分，二分类训练只能使用拟合488中真实PCV115条、wet234条，共349条；内部122含29条PCV、58条wet，共87条。不能把这些真实类别当作推理入口，也不能用79例标签拟合分支。分支若仅基于冻结CLS，需要理论1537参数的单logit线性头，或3074参数的双logit头；本轮未实例化它们，也未证明线性可分。

## 初始化接口发现

设原四类Softmax概率为p，S=p_PCV+p_wet，q0=p_PCV/S。条件分解p_PCV=S*q0、p_wet=S*(1-q0)在现存缓存恢复原预测，最大概率舍入差约1.11e-16。它没有逐值概率相等的保证。

普通二分类头如果权重和偏置全零，则q=0.5，不等于每条样本的q0。当前79例会立刻改变19条预测；122例改变54条，训练610例改变261条。这只是预先固定的接口反例，不是新候选性能评价，也不能作为训练起点“基线等价通过”。

在纯概率算术中，用q-q0作为变化项、q=q0时直接加0，可以逐值保留原p。这只证明存在代数等价的接口表达，不表示一个真实可训练专属头已经实现或通过梯度检查。后续首先需要验证真实模块的全批初始化等价性，不能只展示公式。

**保留PCV/wet总概率质量与保留其他两类概率，不普遍等于保留四分类argmax。** 合成例子[0.35,0.05,0.36,0.24]原判PCV；两类质量0.60均分后[0.35,0.05,0.30,0.30]会判no_amd。当前缓存的路由组内均满足S/2高于另两类概率，所以此特定跳组问题未在当前记录出现；不能推广成未来样本保证。

此外，现有single_label_metrics.py的evaluate入口接受logits并执行Softmax。新接口若直接输出概率，不能把它们再当作logits输入该函数；需要独立、核验过的概率评价入口或严格等价适配。原历史函数和评价结果均未修改。

## 原EI与作者代码的适配边界

EI中nets/ei_fusion.py:109–113读取CLS并调用各模态Linear；119–130从两路CLS生成每记录2权重，融合四类logits。分支已经过INT，不是纯独立单模态。拟议专属读出只能独立接在已冻结特征/输出之后，不能把DivGI原骨干直接替换成EI并称为接口兼容。

DivGI作者代码固定提交：'''+author[0]['commit']+'''。已读取models/get_model.py、train_update_ab.py、README，未执行训练或预训练权重下载。其M3使用CNN多阶段特征、BatchNorm与ELU，root2leaf按通道切分并detach其他层级的片段；输出为多尺度、多标签级别的嵌套列表。训练将类别转换为多级标签并累加CE；验证主要使用最细层级输出，多个尺度概率平均。

因此，作者代码不是“冻住原EI粗判断、只调整PCV/wet”的现成插件，也没有现成的上述概率质量保护接口。可借鉴的是层级监督/判别分工思想；本方案的概率接口与初始化保持是待验证的适配设计，不能声称已经复现DivGI。论文全文本轮未完成读取；方法公式与独立消融的完整审查仍未完成。

## 结论与最低成本下一步

**有明确但有限的纠错空间；允许进入隔离初始化接口预检，不直接批准训练或认定有效。** 组内34条原正确记录是主要保护对象，组外36条原正确记录需要严格旁路原输出；3条错误dry被路由进组，揭示二分类分支存在适用范围外样本。专属判别最多覆盖当前4条目标错误。

下一步只实现独立概率接口及一个低参数专属头的初始化测试，复用缓存，检查真实批次下输出、类别顺序、概率和、原基线逐值保持及评价入口。若初始化/评价语义不能保持，停止并报告具体差异。通过以后再固定一组二分类对照与训练预算；不能直接把普通二分类头的效果当作层级创新，也不能根据这4条验证错误手工拟合决策规则。

当前610条源特征来自使用这些记录拟合的上游模型，488/122仅为读出内部开发划分，不是完整OOF。79例已反复开发，患者级映射未知。覆盖上界不能作为独立泛化、统计显著性或新颖性证据。本轮到此停止，无后续训练。
'''
 with (H/'专属判别覆盖与接口审计报告.md').open('x',encoding='utf-8') as f:f.write(text)
 assert all(sha(p)==d for p,d in done['source_hashes'].items())
 save('independent_verification_and_review.json',dict(time=stamp,source_review='PASS:existing arrays hashes,label/ID alignment,pinned author code',logic_review='PASS:coverage partitions verified;oracle bounds distinguished from achieved performance;zero-init and mass-preservation counterexamples checked',unsupported_claim_review='PASS:no binary head implemented,clinical feature,efficacy,independent validation or novelty claimed',new_models=0,model_forwards=0,training_updates=0,Test_access=False,decision='INTERFACE_PREFLIGHT_ONLY_NO_TRAINING'))
 with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for p in sorted(H.rglob('*')):
   if p.is_file() and p.name!='SHA256SUMS.txt':f.write(f'{sha(p)}  {p.relative_to(H)}\n')
 print(json.dumps(dict(verified=True,development79=summaries['development79'],zero_initialized_head_prediction_changes=interfaces['development79']['zero_binary_head_q_half_prediction_changes'],next='CPU_INTERFACE_PREFLIGHT_ONLY'),ensure_ascii=False))

if __name__=='__main__':main()
