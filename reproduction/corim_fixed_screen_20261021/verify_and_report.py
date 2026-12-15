"""Independent NumPy/ sklearn recomputation of saved fixed-screen outputs."""
import csv
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

P = Path(__file__).resolve().parent
PROJECT = P.parents[1]
result = json.loads((P/'results.json').read_text(encoding='utf8'))
protocol = json.loads((P/'protocol.json').read_text(encoding='utf8'))
extra = []
for seed, saved in enumerate(result['results']):
    a = np.load(P/f'seed{seed}_fixed_predictions.npz', allow_pickle=False)
    b = np.load(PROJECT/protocol['inputs'][seed], allow_pickle=False)
    y = a['labels']; z = a['corim_logits']; w = a['weights']
    assert np.array_equal(a['ids'], b['ids']) and np.array_equal(y, b['labels'])
    np.testing.assert_array_equal(z, w[:, :1]*b['cfp_second_logits']+w[:, 1:]*b['oct_second_logits'])
    assert np.isfinite(w).all() and np.isfinite(z).all() and np.all(w >= 0)
    np.testing.assert_allclose(w.sum(1), 1, atol=1e-7)
    pred = z.argmax(1)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2, 3])
    tp = cm.diagonal().astype(float)
    fn = cm.sum(1)-tp; fp = cm.sum(0)-tp; tn = cm.sum()-tp-fn-fp
    sens, spec = tp/(tp+fn), tn/(tn+fp)
    s2 = (2*sens*spec/(sens+spec)).mean()
    ap = average_precision_score(np.eye(4)[y], z, average='macro')
    auc = roc_auc_score(np.eye(4)[y], z, average='macro')
    recorded = saved['metrics']['CoRiM_fixed']
    assert abs(s2-recorded['mS2']) < 1e-12 and abs(ap-recorded['mAP']) < 1e-12
    assert abs(auc-recorded['mAUC']) < 1e-12 and cm.tolist() == recorded['confusion_matrix']
    assert int((pred == y).sum()) == recorded['correct']
    uniform = (b['cfp_second_logits']+b['oct_second_logits'])*.5
    assert np.array_equal(uniform.argmax(1), pred)
    wrong = uniform.argmax(1) != y
    def prob(x):
        e = np.exp(x.astype('float64')-x.max(1, keepdims=True))
        return e/e.sum(1, keepdims=True)
    pu, pz = prob(uniform), prob(z)
    unique, counts = np.unique(w[:, 1], return_counts=True)
    extra.append({'seed': seed, 'CoRiM_argmax_equals_uniform_on_all79': True,
                  'uniform_wrong': int(wrong.sum()),
                  'wrong_cases_initial_max_probability_mean': float(pu[wrong].max(1).mean()),
                  'wrong_cases_final_max_probability_mean': float(pz[wrong].max(1).mean()),
                  'wrong_cases_with_increased_confidence': int((pz[wrong].max(1) > pu[wrong].max(1)+1e-8).sum()),
                  'OCT_weight_values_and_counts': [[float(v), int(c)] for v, c in zip(unique, counts)]})
for path, expected in result['input_sha256'].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, path
verification = {'state': 'verified_saved_output_arithmetic', 'time': datetime.datetime.now().astimezone().isoformat(),
                'all_3_saved_predictions_recombined_exactly': True,
                'independent_mAP_mAUC_mS2_CM_recomputed': True,
                'all_inputs_unchanged': True, 'no_new_model_inference': True,
                'no_Test_evaluation': True, 'diagnostics': extra,
                'not_verified': ['Full CoRiM training reproduction', 'EI+MSRA combination', 'Independent generalization']}
(P/'independent_verification.json').write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding='utf8')

keys = ['mAP', 'mAUC', 'mS2', 'Precision', 'Recall', 'F1', 'Accuracy']
primary = result['results'][0]
def row(name, m):
    return '| '+name+' | '+' | '.join(f'{m[k]*100:.4f}' for k in keys)+' |'
lines = ['# CoRiM与EI框架适配性：固定规则筛查', '', '## Material Passport', '',
         '- 日期：'+verification['time'],
         '- 模式：保存输出的CPU算术实验与复核；状态：VERIFIED（仅限该范围）。',
         '- 执行：当前主智能体串行；没有新训练、GPU推理或Test评估；服务器保持开启。',
         '- 对象：原EI的3个历史种子最佳验证checkpoint、同一79例。主判定seed0，其他种子仅辅助检查。',
         '- 不包含：当前接受的EI+MSRA checkpoint与CoRiM的组合结果。', '',
         '## 结论', '',
         '**接口可接，但当前固定默认规则不适合直接替换EI路由；不建议据此投入新的完整训练。**',
         'seed0未达到事先固定的“mAP严格提高且mS2不下降”条件；其他两个历史种子的mAP也下降。这是对当前输出与默认融合规则的否定证据，不是证明整篇CoRiM在任何训练方式下都无效。', '',
         '当前MSRA的已下载验证文件只保存融合输出；本机全量候选输出清单及服务器MSRA/融合梯度目录的只读检查未找到对应原始分支logits。不能把旧SMSA未达标checkpoint或原EI分支冒充MSRA分支。为遵守快速筛查范围，没有重新提取图像特征。', '',
         '## 固定设置', '',
         '- [作者实现](https://github.com/Z-yolo/CoRiM-main/blob/57864fbf92504316866df845b8926e7cf07516d7/src/models/latefusion_fw.py)，固定提交57864fb；AST直接读取原函数与FWWeightOptimizer，未改计算公式。',
         '- 作者训练入口默认alpha=1、beta=0.5、gamma=0.5、delta=0.2；提供的训练shell没有覆盖这些值。2步FW，momentum=0.5，trust=0.2，均匀初始权重，T=1+1e-6。',
         '- 标签不参与权重优化；所有预测在指标计算前固定。没有参数搜索、温度拟合或事后按mS2挑版本。',
         '- mAP/mAUC沿项目的原始logit口径；Precision/Recall/F1为四类宏平均；mS2为每类敏感度与特异度调和平均，再取宏平均。所有数值为百分数。', '',
         '## 主结果：原EI seed0验证集', '',
         '| 方法 | '+' | '.join(keys)+' |', '|---|'+'---:|'*len(keys)]
for name in ['EI_original', 'CoRiM_fixed', 'Uniform_second', 'CFP_second', 'OCT_second']:
    lines.append(row(name, primary['metrics'][name]))
lines += ['| CoRiM−EI（百分点） | '+' | '.join(f'{primary["difference_vs_EI_pp"][k]:+.4f}' for k in keys)+' |', '',
          f'原EI正确66/79，CoRiM正确57/79；修正1例，同时把原来正确的10例改错。两路简单平均也是57/79，且CoRiM与简单平均在全部79例上的最终类别完全相同。', '',
          '| 类别 | EI召回 | CoRiM召回 | EI类别AP | CoRiM类别AP |', '|---|---:|---:|---:|---:|']
for i, name in enumerate(result['classes']):
    a, b = primary['metrics']['EI_original'], primary['metrics']['CoRiM_fixed']
    lines.append(f'| {name} | {100*a["class_recall"][i]:.4f} | {100*b["class_recall"][i]:.4f} | {100*a["class_AP"][i]:.4f} | {100*b["class_AP"][i]:.4f} |')
lines += ['', 'wet由12/19降为5/19，PCV由18/20升为19/20，dry由16/20降为13/20。主要类别取舍不能被更高的PCV召回掩盖。', '',
          '## 历史种子辅助结果', '', '| 种子 | EI mAP | CoRiM mAP | EI mS2 | CoRiM mS2 | 接受规则 |', '|---|---:|---:|---:|---:|---|']
for item in result['results']:
    a, b = item['metrics']['EI_original'], item['metrics']['CoRiM_fixed']
    lines.append(f'| {item["seed"]} | {100*a["mAP"]:.4f} | {100*b["mAP"]:.4f} | {100*a["mS2"]:.4f} | {100*b["mS2"]:.4f} | 未通过 |')
lines += ['', '三个种子使用同一批79例，不能当237个独立样本；不同种子的历史最佳点也不是匹配步数重跑，不计算显著性或据此选新种子。', '',
          '## 原因与边界', '',
          '1. **风险下降不等于分类纠错。** 三个种子的逐例风险均未增加，但最终预测与均匀融合逐例相同。seed0均匀融合的22个错误全部保留，其中20例置信度升高；错误样本平均最大概率从72.93%升到82.87%。该默认风险在本批输出上主要提高当前决策信心，没有找回正确类别。',
          '2. **分支权重没有识别可靠专家。** seed0只有一路正确的20例中，CoRiM仅8例把更高权重给正确分支。原EI平均OCT权重约95.02%，CoRiM约50.38%；此处OCT分支正确67/79、CFP分支51/79。不能因原路由偏OCT就认定它错，也不能因新权重更均衡就认定融合更好。',
          '3. **作用范围有限：只重组现有logits，不改变编码器特征。** EI第二阶段已经受INT交互，两路并非彼此独立的纯单模态输出。本次不能由此证明INT违反CoRiM理论前提，也不能定位特征提取错误的唯一成因；只能确认该固定输出融合没有带来预期纠错。',
          '4. **额外数值隐患：能量项不具有分支常数偏移不变性。** 固定给seed0某一路全部类别logits加5，分支softmax不变，但CFP侧30例、OCT侧24例的权重变化，最大0.6。关闭能量项或逐行中心化的机制探针均消除此权重变化。本次这些偏移没有改变最终argmax，所以不能把它直接指认为上述准确率下降的唯一原因。没有把探针变体当新候选挑指标。',
          '5. **部署接口需要处理。** EI已有学习路由，CoRiM应作为替换比较；直接再叠一层会重复路由。其FW需要对权重求导，不能直接放入现有ProcessorEI.predict的torch.inference_mode上下文；可在编码器输出复制到普通张量后单独优化权重。公开train_fw.py第182行还存在缩进错误。本次只运行已审查的独立核心，避开原训练入口。', '',
          '## 排除指标口径误导', '',
          '对每种方法也固定报告softmax后的AP/AUC，未选择较好口径。seed0原EI的softmax mAP为90.3083%，CoRiM为80.2373%；下降并非只由原始logit评价口径造成。完整两种口径见results.json。', '',
          '## 核验与下一步判断', '',
          '- 保存的原EI融合可由原权重和两路logits逐值重建；所有ID、标签顺序一致；所有结果有限、权重非负且和为1。',
          '- B=1与整批处理权重逐值一致；交换模态再交换权重后逐值一致。独立脚本重算mAP/mAUC/mS2/混淆矩阵并逐值重组输出通过；所有只读输入SHA未变。',
          '- 可接入性：通过；默认即插即用收益：未通过；当前MSRA组合收益：没有证据。',
          '- 当前不建议为默认CoRiM启动完整训练，也不自动围绕79例继续调风险权重。若以后仍研究此路线，应单独定义MSRA分支缓存、校准策略和匹配对照，不能把本次探针改成事后调参证据。',
          '- 当前数据被反复用于探索；没有新增Test、外部验证或独立泛化结论。', '',
          '## 复核文件', '',
          '- protocol.json / implementation_review.json：计算前固定的规则及实施审查。',
          '- results.json：七指标、逐类指标、风险分解、权重与数值探针。',
          '- seed*_fixed_predictions.npz / seed*_case_comparison.csv：可重算输出与以行号标识的病例变更，不输出患者ID到报告。',
          '- independent_verification.json：独立算术复核；输入源码和原输出的SHA包含在results.json。',
          '- completion_review.json：信源、逻辑、未证实信息三级串行自审。', '']
(P/'CoRiM固定规则筛查_框架适配结论.md').write_text('\n'.join(lines), encoding='utf8')
print(json.dumps({'verification': verification['state'], 'report': str(P/'CoRiM固定规则筛查_框架适配结论.md')}, ensure_ascii=False))
