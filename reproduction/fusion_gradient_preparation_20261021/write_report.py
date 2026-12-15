"""Render independent 441-step repair results without changing selection."""
from pathlib import Path
import json
P=Path(__file__).resolve().parent
a=json.loads((P/'independent_analysis.json').read_text(encoding='utf-8'))
pre=json.loads((P/'verified_small/preflight/passed.json').read_text())
c=a['arms']['control'];r=a['arms']['repair'];bm=a['baseline']
def row(name,step,m):return '| '+name+' | '+str(step)+' | '+' | '.join(f'{100*m[k]:.4f}' for k in ['mAP','mAUC','mS2','Precision','Recall','F1','Accuracy'])+' |'
passed=a['additional_gradient_effect_supported']
text=['# 融合梯度闭环：441步单因素验证','',
      '## Material Passport','',
      'Experiment: EI/MMC-AMD seed0 fusion-gradient repair, 2026-10-21. Verification: saved-prediction recomputation and CPU state reconstruction. No Test. Current main agent only, serial execution.','',
      '核验完成时间：'+a['time']+'。服务器保持开启，原数据与模型保留。','',
      '## 结论','',
      ('本轮通过预先固定的探索性接受规则：修复组按最高未舍入mAP选出的点，相对起点和同预算对照，mAP更高且mS2不下降。保留该候选的MSRA小型状态文件；收益幅度、单种子和重复验证偏差须同时披露。' if passed else '本轮441步短筛选未通过预先固定的接受规则，保留原EI+MSRA。融合梯度已接通，但该干预没有提供满足规则的验证收益；不续训、调参或扩大搜索。'),'',
      '## 验证集结果','',
      '相同79例、四类支持20/20/20/19，单位%。Precision/Recall/F1为四类等权宏平均，Accuracy为总体准确率；mS2为各类敏感性和特异性的调和均值再做宏平均。best按最高原始mAP选择，相同取最早点，不按mS2重选。','',
      '| 配置 | 更新步 | mAP | mAUC | mS2 | Precision | Recall | F1 | Accuracy |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
      row('原EI+MSRA起点',0,bm),row('原梯度对照 best',c['best']['iteration'],c['best']['metrics']),row('融合梯度修复 best',r['best']['iteration'],r['best']['metrics']),row('对照终点',441,c['final']['metrics']),row('修复终点',441,r['final']['metrics']),'',
      '修复best相对起点百分点差：'+', '.join(f'{k} {v:+.6f}' for k,v in a['repair_best_vs_start_pp'].items())+'。',
      '修复best相对对照各自best百分点差：'+', '.join(f'{k} {v:+.6f}' for k,v in a['best_vs_best_difference_pp'].items())+'。',
      '修复best与同一步对照的差值：'+json.dumps(a['paired_same_step_differences'][r['best']['iteration']//147],ensure_ascii=False)+'。','',
      '## 类别取舍','',
      '| 类别 | 起点召回 | 对照best召回 | 修复best召回 | 起点AP | 修复best AP |',
      '|---|---:|---:|---:|---:|---:|---:|']
for i,name in enumerate(['no_amd','dry_amd','PCV','wet_amd']):
    text.append('| '+name+' | '+' | '.join(f'{100*x:.4f}' for x in [bm['recall'][i],c['best']['metrics']['recall'][i],r['best']['metrics']['recall'][i],bm['class_AP'][i],r['best']['metrics']['class_AP'][i]])+' |')
text+=['','逐病例预测变化、混淆矩阵及4个相同步数比较见independent_analysis.json。','',
       '## 单因素干预与预检','',
       '两组从同一既有EI+MSRA checkpoint重新加载。原EI1494个状态张量及路由参数冻结，只训练198016个MSRA参数，不新增任何参数；原分类头、路由、原INT和推理公式保持。前一轮原型约束不参与本轮。',
       '训练时，按原路由权重对第二阶段logits加权的数值保持逐值相同。对照继续使用detach后的融合分数；修复组用同一数值的非detach分支logits计算融合CE，并将路由权重detach。因此只改变融合CE对MSRA的梯度，原融合CE系数1和全部其他损失权重保持。没有放开路由输入的梯度或路由参数。',
       '真实训练4例各8步及batch8预检通过；两组第一步输出和总损失逐值一致，原EI状态不变。CPU单元核验数值一致与梯度存在；实际GPU预检确认修复组融合梯度非零。预检状态不用于正式初始化。',
       '预检第一步，两模态分支梯度范数约0.63869/0.99704，新增融合梯度约0.06845/0.94375，对应余弦约-0.45075/0.99998。实际总梯度由对照0.63869/0.99704变为修复0.61113/1.93573；该4例探针中一路主要增强已有方向，并非自动提供全新纠偏方向。训练记录包含第1/147/294/441步两模态探针，须以全部记录解释，不能把局部观察当唯一原因。','',
       '## 固定预算和核验','',
       '原Trainer+Accelerate，seed0，原随机训练图像选择与增强，1168行平衡列表，batch8，448，BF16/SDPA，SGD；两组学习率1e-4，147步warmup后Cosine到441步的1e-7。每组额外441步，是新短筛选计划；并非上一轮1470步曲线的等价前缀，不能混用旧对照。',
       '两组第0步79例分数与原EI+MSRA保存预测逐值相同。各4个验证点共8份NPZ已本机独立重算七指标、逐类AP/召回并核对原JSON及ID/标签。全部441步病例/标签及采样输入哈希匹配；第1/147/294/441步完整增强输入哈希匹配，不宣称已逐字节核验所有步骤的所有像素。',
       '训练退出码0、实际训练Python退出；两组源输入与1776个训练/验证影像文件SHA保持。服务器CPU独立核验4份best/final小型MSRA状态的SHA、28个张量形状/有限性，以及替换回原完整checkpoint后的状态hash；1494个冻结张量与原权重逐项相等。核验阶段不新增GPU推理，不评估Test。','',
       '## 解释边界与保存','',
       '梯度断点是代码可确认的事实，但不能直接推出它是此前指标下降的唯一原因。若接通后不改善，证据只否定本次起点、损失权重、冻结参数集合和441步预算下的修复效果，不能声称所有训练预算或融合训练均无效。若改善，也属于训练机制修复，不能直接包装成已经成立的第二独立创新模块。',
       'seed0是在查看历史Test后选择的探索性种子，验证集被多个候选重复使用；不报告种子均值/SD、显著性、无偏泛化或Test改善。',
       '本地：'+str(P)+'。服务器：/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/fusion_gradient_repair_20261021。原模型和数据保留；只下载约数MB新代码、记录、MSRA状态和验证NPZ。']
with (P/'融合梯度闭环_441步补救结果.md').open('x',encoding='utf-8') as f:f.write('\n'.join(text)+'\n')
print('independent report written')
