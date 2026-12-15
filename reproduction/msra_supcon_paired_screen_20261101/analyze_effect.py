"""Saved-state/output arithmetic only; no inference or new training."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
import torch
OUT=Path(__file__).resolve().parent;DEST=OUT/'verification'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sm(x):
    p=np.exp(x.astype('float64')-x.max(1,keepdims=True));return p/p.sum(1,keepdims=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
states={arm:torch.load(OUT/arm/'endpoint147_adapter.pt',map_location='cpu',weights_only=True)['adapter_state'] for arm in ['CE_ONLY','CE_SUPCON']}
different=[]
for name,v in states['CE_ONLY'].items():
    delta=(states['CE_SUPCON'][name]-v).double()
    different.append(dict(parameter=name,max_abs=float(delta.abs().max()),L2=float(delta.norm())))
arrays={arm:dict(np.load(OUT/arm/'validation_step0147.npz',allow_pickle=False)) for arm in states}
summary=read(DEST/'summary.json')
effect=dict(parameter_tensors_with_differences=sum(row['max_abs']>0 for row in different),
    max_parameter_difference=max(row['max_abs'] for row in different),per_parameter=different,
    output_difference={kind:dict(max_abs_logits=float(np.abs(arrays['CE_SUPCON'][kind]-arrays['CE_ONLY'][kind]).max()),
        max_abs_probability=float(np.abs(sm(arrays['CE_SUPCON'][kind])-sm(arrays['CE_ONLY'][kind])).max()),
        changed_predictions=int((arrays['CE_SUPCON'][kind].argmax(1)!=arrays['CE_ONLY'][kind].argmax(1)).sum())) for kind in ['single','mean']},
    extra_loss_used=True,extra_loss_rule='original_loss +0.1*(SupCon_F+SupCon_O)/2',
    interpretation='Same labels do not imply identical computation; weights and scores differ. Added loss did not prevent shared classification decline.',
    not_proved=['Local gradient conflict is not established as unique cause of decline; CE-only has same changed labels',
                'No conclusion about all temperatures, loss coefficients or longer budgets',
                'Random-batch first/last losses do not independently prove overfitting or loss decrease'])
with (DEST/'optimization_effect_analysis.json').open('x',encoding='utf-8') as f:json.dump(effect,f,ensure_ascii=False,indent=2)
text='''## Material Passport
类型：已保存权重、训练日志及输出的算术分析；无新推理、无新增训练。

# 新损失是否真的参与？

两个端点的MSRA权重确实不同，分数/概率也不同；具体最大差值见optimization_effect_analysis.json。相同的79例分类标签不代表损失未被执行或两个检查点相同。统一CPU验证已逐行核对总loss等于原loss加0.1倍两模态平均SupCon；实际147批次和增强输入相同。

# 本轮能解释到哪里？

两组都从69/79降到64/79，并且最终79例类别逐项相同；各自相对起点纠正1例、新增6例错误，另1例从一种错误变成另一种错误。具体表现为dry正确16→14、PCV17→13、wet16→17、no_amd20→20；dry→wet数量2→5、PCV→wet数量2→6。

这说明在本轮共同的额外微调路线下，两组都出现了相同的类别边界取舍；0.1权重SupCon没有阻止这种退化，也没有带来额外纠错。不能把下降全部归咎于SupCon或此前看到的某个负梯度余弦，因为没有SupCon的配对对照同样下降。

局部冲突、训练目标偏好、固定原分类头/路由、随机单OCT训练与多图均值验证的差异等仍是可能的解释，当前没有隔离其中任何一个为唯一根因。训练batch损失在不同样本上波动，不能单凭首尾loss认定过拟合。

本次只评估一个固定权重、温度和额外147更新，且这147步仅为重启日程warmup。没有借结果追加预算或扫描参数；结论是该固定配置未通过筛选，不是宣称监督对比学习在所有条件下无效。

# 决策

保留未被覆盖的原已训练MSRA＋多OCT均值池化69/79基线；两个新端点仅保留为对照证据。当前不以本轮结果支撑新增有效模块或独立创新，不自动启动补救。
'''
with (DEST/'新增损失实际作用与退化解释.md').open('x',encoding='utf-8') as f:f.write(text)
with (DEST/'FINAL_SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    f.write('\n'.join(sha(p)+'  '+p.name for p in sorted(DEST.iterdir()) if p.is_file() and p.name!='FINAL_SHA256SUMS.txt')+'\n')
print(json.dumps({k:v for k,v in effect.items() if k!='per_parameter'}))
