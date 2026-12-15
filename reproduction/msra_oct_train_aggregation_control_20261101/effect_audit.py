"""CPU-only audit that different aggregation really changed optimization."""
from pathlib import Path
import sys,json,csv,hashlib
import numpy as np
import torch
OUT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def arr(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
torch.set_num_threads(4)
states={};values={};loss={}
for arm in ['SINGLE','BAG_MEAN']:
    states[arm]=torch.load(OUT/arm/'endpoint147_adapter.pt',map_location='cpu',weights_only=True)['adapter_state']
    values[arm]=arr(OUT/arm/'validation_step0147.npz')
    loss[arm]=list(csv.DictReader((OUT/arm/'training_losses.csv').open(encoding='utf-8-sig')))
different=[n for n in states['SINGLE'] if not torch.equal(states['SINGLE'][n],states['BAG_MEAN'][n])]
max_parameter=max(float((states['SINGLE'][n]-states['BAG_MEAN'][n]).abs().max()) for n in states['SINGLE'])
logits=float(np.max(np.abs(values['SINGLE']['mean']-values['BAG_MEAN']['mean'])))
def softmax(z):
    z=z.astype('float64');z=np.exp(z-z.max(1,keepdims=True));return z/z.sum(1,keepdims=True)
prob=float(np.max(np.abs(softmax(values['SINGLE']['mean'])-softmax(values['BAG_MEAN']['mean']))))
assert len(different)>0 and max_parameter>0 and logits>0 and prob>0
traces=read(OUT/'SINGLE/training_batch_trace.json');assert traces==read(OUT/'BAG_MEAN/training_batch_trace.json')
assert len(traces)==147
v=dict(state='PASS',different_parameter_tensors=different,max_parameter_abs_difference=max_parameter,
    mean_logits_max_abs_difference=logits,mean_probability_max_abs_difference=prob,
    final_predictions_different=int((values['SINGLE']['mean'].argmax(1)!=values['BAG_MEAN']['mean'].argmax(1)).sum()),
    loss_difference_batches=sum(float(a['total_loss'])!=float(b['total_loss']) for a,b in zip(loss['SINGLE'],loss['BAG_MEAN'])),
    maximum_loss_difference=max(abs(float(a['total_loss'])-float(b['total_loss'])) for a,b in zip(loss['SINGLE'],loss['BAG_MEAN'])),
    training_record_occurrences=sum(len(x['ids']) for x in traces),
    stage2_candidate_occurrences_if_all_used=sum(sum(x['OCT_counts']) for x in traces),
    interpretation='Optimization changed (weights, losses, raw scores), but all79 mean prediction classes unchanged. Extra-view gradient connectivity measured in no-update preflight; source fixed to use all listed candidates in BAG, no per-update activation capture claimed.')
with (OUT/'verification/effect_audit.json').open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
summary=read(OUT/'verification/summary.json')
text='''## Material Passport
类型：受控输入聚合实验的结果解释；来源为真实检查点、训练损失和已保存输出的CPU复算，无新增推理或更新。

# 本轮明确结论
将第二阶段训练从随机单张改为同记录全部OCT的可微均值，未能修复这次额外CE微调退化。两组均64/79，逐例预测相同：相对原69/79起点，各纠正1例、新增6例错误。
dry正确16→14，PCV17→13，wet16→17，no_amd20→20；dry→wet从2增至5，PCV→wet从2增至6。因此不接受替换原基线。

# 并非两组没有区别
'''+json.dumps(v,ensure_ascii=False,indent=2)+'''

# 已经排除到哪里
第一步已显示：换回旧路由不能挽回新增错误，分支证据变化足以复现全部6例新增错。
第二步显示：仅改变第二阶段训练聚合方式，在本次相同147更新和固定原CE/优化器下，未使这些错误消失。它不支持“只要训练也使用全部OCT就能修好”的简单解释；不证明所有bag训练方案都无效，也不证明训练输入完全无关。
本次没有改变第一阶段随机锚点、图像增强、辅助CE、学习率日程、分类头或样本多样性，因此尚不能唯一归因于其中任何因素。

# 对研究决策的含义
保留原EI＋MSRA＋多OCT均值池化69/79检查点。停止这两组额外微调，不加步、不换种子、不调参、不叠模块。
现有证据支持进一步询问“同一损失在有限训练病例上的优化方向，为何削弱原OCT dry/PCV相对wet的边界”，但还没有证明哪一种保护约束有效。若要继续，应另行固定最小验证和预算；本次不自动开始。
79例已反复用于开发，患者级独立性未知，不作独立泛化、统计显著、临床有效或创新成立主张。
'''
with (OUT/'verification/为什么全OCT训练仍未补救.md').open('x',encoding='utf-8') as f:f.write(text)
print(json.dumps(v))
