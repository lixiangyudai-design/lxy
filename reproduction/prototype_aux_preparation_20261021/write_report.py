"""Render the independently verified finite-budget comparison; no training."""
from pathlib import Path
import json
P=Path(__file__).resolve().parent
a=json.loads((P/'independent_analysis.json').read_text(encoding='utf-8'))
c=a['arms']['control'];p=a['arms']['prototype'];bm=a['baseline']
def row(name,step,m):return '| '+name+' | '+str(step)+' | '+' | '.join(f'{100*m[k]:.4f}' for k in ['mAP','mAUC','mS2','Precision','Recall','F1','Accuracy'])+' |'
accepted=a['additional_prototype_effect_supported']
text=['# 保留EI预测路径的原型辅助约束：有界补救结果','',
      '核验完成时间：'+a['time']+'。当前主智能体串行完成；无Test评估；服务器保持开启。','',
      '## 决策','',
      ('本轮候选通过预先固定的探索性筛选规则：相对起点和同预算对照，最佳mAP更高且mS2不下降。此结果仍只属于单种子、反复使用验证集的筛选证据。' if accepted else '本轮未证明原型辅助约束提供满足预设规则的额外收益。保留既有EI+MSRA基线，不追加训练或继续扫描参数。'),'',
      '## 同79例验证集指标','',
      '单位为%。Precision/Recall/F1为四类等权宏平均，Accuracy为总体准确率；mS2为各类敏感性与特异性调和均值的宏平均。每组best严格按最大未舍入mAP、相同取最早点选择；终点单列。','',
      '| 配置 | 更新步 | mAP | mAUC | mS2 | Precision | Recall | F1 | Accuracy |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
      row('既有EI+MSRA起点',0,bm),row('原损失继续训练对照 best',c['best']['iteration'],c['best']['metrics']),row('原型辅助候选 best',p['best']['iteration'],p['best']['metrics']),row('对照终点',1470,c['final']['metrics']),row('候选终点',1470,p['final']['metrics']),'',
      '候选best相对起点百分点差：'+', '.join(f'{k} {v:+.6f}' for k,v in a['prototype_best_vs_start_pp'].items())+'。',
      '候选best相对对照各自best百分点差：'+', '.join(f'{k} {v:+.6f}' for k,v in a['best_vs_best_difference_pp'].items())+'。',
      '候选best与同一步对照的差值：'+json.dumps(a['paired_same_step_differences'][p['best']['iteration']//147],ensure_ascii=False)+'。','',
      '## 类别取舍','',
      '| 类别 | 起点召回 | 对照best召回 | 候选best召回 | 起点AP | 候选best AP |',
      '|---|---:|---:|---:|---:|---:|']
for i,name in enumerate(['no_amd','dry_amd','PCV','wet_amd']):
    text.append('| '+name+' | '+' | '.join(f'{100*x:.4f}' for x in [bm['recall'][i],c['best']['metrics']['recall'][i],p['best']['metrics']['recall'][i],bm['class_AP'][i],p['best']['metrics']['class_AP'][i]])+' |')
text+=['','逐病例预测变化、混淆矩阵与全部11个相同步数比较见independent_analysis.json。','',
       '## 本轮实际改变与对照','',
       '从同一已选EI+MSRA checkpoint重新加载，冻结原EI全部参数和缓冲，只允许198016个既有MSRA参数更新。两组都额外训练1470步，沿用原训练随机图像选择、增强、平衡1168行、batch8、SGD、BF16/SDPA；学习率1e-4，147步warmup后Cosine至1e-7。两组第0步79例分数与基线逐值一致。',
       '候选另用两个768→64投影和4×64共享类原型，98560个参数，仅在训练时产生类别原型交叉熵约束；不替换原分类头/路由，不把原型分数相加到预测，不新增残差或编码块。原型初始化仅用610条去重训练标注记录，不使用验证标签拟合；类支持155/19/144/292，不能称作610名独立患者。',
       '辅助权重上限0.05，按固定的训练4例梯度标定规则确定为0.05，再用147步线性升权。初始两模态MSRA升维权重上的辅助/原任务梯度范数比约2.25%/0.66%；只是该训练探针上的比例，不保证全过程上界。','',
       '## 可以确认的原因与边界','',
       '上轮大幅下降的直接结构事实：使用冻结patch原型头整体替换成熟CLS分类与路由，同时限制为同类非负证据汇聚；它在训练条目上也明显弱于基线。增强为带正负权重的全类别头后，训练CE下降而验证仍未恢复，不能把问题仅归为优化没有执行。',
       '本轮消除了“直接替代原决策路径”并恢复在线MSRA表征适配，保留原预测机制，通过实际梯度和状态哈希核验连接有效。是否产生验证收益必须看同预算对照，不能把额外训练本身当成新模块贡献。',
       '另一个可由代码直接确认的边界：nets/ei_fusion.py将融合前的分支logits及路由输入detach；本轮原路由参数冻结，所以最终融合CE不会向MSRA提供梯度。MSRA仍由原分支分类CE以及候选原型CE更新。路由输入数值会随MSRA变化，但冻结路由不能学习适应新表征；因此“分支/原型训练损失下降”不等同于“融合决策或mS2被直接优化”。这是梯度路径事实，不是已被单因素实验证明的唯一退化原因。',
       '原型损失与分类损失的梯度可能局部相反；日志提供每147步的两模态梯度范数及余弦值。局部负余弦只能表明目标冲突，不足以证明某一个负梯度独自造成最终退化。具体数值、训练损失变化和病例错误均保留，不能以一句“训练不充分”代替证据。',
       '若辅助训练损失改善而验证无收益，准确结论是当前CLS共享类别原型约束在此起点、损失权重和1470步预算内没有带来满足规则的额外判别收益；不能由此证明所有原型学习都无效，也不能保证增加预算或改参数就能补回。近黑patch审计没有发现明显整体富集，不将背景作为已证实主因。','',
       '## 核验与保留','',
       '两组各11个原始NPZ的79例ID、标签、mAP/mAUC/mS2、混淆矩阵、逐类召回由本机独立复算；补算宏Precision/Recall/F1及总体Accuracy。全部1470步病例顺序和采样输入哈希一致，11个探针步骤完整增强输入哈希一致；不冒充已逐字节核验所有步骤的所有像素。',
       '服务器CPU独立核验4份best/final小型增量的SHA、形状、有限性及完整状态还原哈希；原EI冻结张量与基线逐项相等，源输入和训练/验证影像文件哈希保持。无新模型推理或Test核验。完整权重和原始数据留在服务器，只下载小型记录、增量和验证预测。',
       '本地：'+str(P)+'。服务器：/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/prototype_aux_repair_20261021。',
       '该筛选改变了训练目标并增加每组1470步预算，不是旧直接原型头的单因素修补或PNP原论文复现。seed0在看过历史Test后选择，验证集已多次探索，不能据此宣称无偏泛化、显著性、Test提升或第二创新点已经成立。']
with (P/'原型辅助约束_精准补救结果.md').open('x',encoding='utf-8') as f:f.write('\n'.join(text)+'\n')
print('report written')
