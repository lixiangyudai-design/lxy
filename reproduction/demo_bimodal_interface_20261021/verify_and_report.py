"""Independent capacity formula and additional source-equivalence audit."""
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path

import torch
from torch import nn

from bimodal_demo import BimodalDeMo

P = Path(__file__).resolve().parent
PROJECT = P.parents[1]
torch.set_num_threads(2)
torch.manual_seed(20261021)
r = json.loads((P/'cpu_interface_checks.json').read_text(encoding='utf8'))
assert r['state'] == 'passed_synthetic_CPU_engineering_checks'
for path, expected in r['sha256'].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, path
implementation = json.loads((P/'implementation_review.json').read_text(encoding='utf8'))
for path, expected in implementation['old_source_sha256'].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, path

formula = {}
for d in [64, 128, 768]:
    h = d//64
    parts = {'projections': 2*(768*d+d), 'queries': 3*d, 'attentions': 3*(4*d*d+4*d),
             'reduce': 3*d*d+3*d, 'gate_q': d*d, 'gate_k': d*d,
             'experts': 3*h*((d//h)**2+3*(d//h)), 'bottleneck': 6*d, 'classifier': 12*d}
    for key, count in parts.items():
        assert count == r['parameter_breakdown'][str(d)][key]['total'], (d, key)
    total = sum(parts.values())
    assert total == r['parameter_breakdown'][str(d)]['total']['total']
    assert total-3*d == r['parameter_breakdown'][str(d)]['total']['trainable']
    formula[str(d)] = {'total': total, 'trainable': total-3*d, 'parts': parts}

source = PROJECT/'reproduction/cross_domain_module_search_20261021/DeMo/modeling/moe/AttnMOE.py'
spec = importlib.util.spec_from_file_location('demo_source_gate_reference', source)
original = importlib.util.module_from_spec(spec); spec.loader.exec_module(original)
model = BimodalDeMo().eval()
# Original gate/expert forward functions already accept N keys/num_experts.
# Only replace its hardcoded7d input layer by3d, then copy candidate weights.
gate = original.GatingNetwork(64, 1).eval()
gate.gate.linear_re[0] = nn.Linear(3*64, 64)
gate.gate.linear_re.load_state_dict(model.reduce.state_dict())
gate.gate.q_.load_state_dict(model.gate_q.state_dict())
gate.gate.k_.load_state_dict(model.gate_k.state_dict())
experts = original.ExpertHead(64, 3).eval()
for a, b in zip(experts.expertHead, model.experts[0]):
    a.mlp.load_state_dict(b.net.state_dict())
groups = [torch.randn(3, 64) for _ in range(3)]
with torch.no_grad():
    ref_gates = gate(torch.cat(groups, -1), torch.stack(groups, 1))
    ref_features = experts(groups, ref_gates[:, 0]).flatten(1)
    features, gates = model.atmoe(groups)
torch.testing.assert_close(gates, ref_gates[:, :, 0], atol=1e-7, rtol=1e-6)
torch.testing.assert_close(features, ref_features, atol=1e-7, rtol=1e-6)
source_check = {'gate_max_abs_error': float((gates-ref_gates[:, :, 0]).abs().max()),
                'expert_output_max_abs_error': float((features-ref_features).abs().max()),
                'scope': 'Source gate/expert forwards with seven-group input layer generalized to three; not full DeMo reproduction'}
assert all(v == 0 for v in r['HDM_source_subset_max_error'].values())

def tensor_hash(module):
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        h.update(name.encode()); h.update(value.detach().contiguous().numpy().tobytes())
    return h.hexdigest()
fresh = BimodalDeMo()
assert tensor_hash(fresh) == r['initialization']['initial_state_sha256']
torch.save({'state_dict': fresh.state_dict(), 'trained': False,
            'scope': 'Only newly initialized DeMo bimodal prototype; NOT an EI/MSRA checkpoint',
            'initial_tensor_sha256': tensor_hash(fresh), 'input_dim': 768, 'latent_dim': 64,
            'groups': ['cfp', 'oct', 'joint'], 'source_commit': 'b4f323a430b32e3a1637c3e7acb25868cb52e9cd'},
           P/'untrained_bimodal_initial_state.pt')
verification = {'state': 'verified_engineering_receipts', 'time': datetime.datetime.now().astimezone().isoformat(),
                'independent_parameter_formula': formula, 'ATMoE_source_function_equivalence': source_check,
                'same_initial_state_hash_reproduced': True, 'old_project_source_files_unchanged': True,
                'all_receipt_input_hashes_valid': True, 'no_validation_metrics_used': True,
                'formal_training_eligible': False, 'real_checkpoint_preflight_eligible': True}
(P/'independent_verification.json').write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding='utf8')

count = formula['64']; values = r['parameter_breakdown']['64']
lines = ['# DeMo双模态版本：接口、参数量与初始化检查', '', '## Material Passport', '',
         '- 日期：'+verification['time'],
         '- 状态：工程原型检查通过；真实checkpoint预检和正式训练均未执行。',
         '- 执行：当前主智能体串行；合成CPU张量、一次合成优化器更新；无医学图像、验证集指标、Test或GPU调用。',
         '- 原型目录独立保存；没有修改EI、MSRA或原论文源码。', '',
         '## 判断', '',
         '**64维双模态版本在代码层可接入，值得进入真实checkpoint的小样本预检；目前不应直接启动正式训练。**',
         '新头会替换分类读出，因此没有“初始等于原EI”的保证。尚未证明其能维持或提高现有EI+MSRA的验证指标，也不能据工程检查认定第二个创新点成立。', '',
         '## 接口与结构', '',
         '每路读取第二阶段最终LayerNorm后的CLS[B,768]和patch[B,1024,768]。按已保存真实预检布局，原序列为1个CLS、4个register、1024个patch和1个INT；新头的patch池排除CLS/register/INT，CLS单独输入。',
         '每模态：非仿射LN → Linear768→64；HDM三查询分别汇聚CFP路、OCT路和两路联合token；ATMoE三专家按注意力加权后拼接为[B,192]，再BN和Linear192→4分类。',
         '这是对原三模态7组的双模态3组适配，保留HDM及ATMoE的核心操作。原任务为重识别，原检索评估返回embedding；本原型明确增加适用于疾病分类的统一train/eval logits读出，不照搬检索评估。没有加回原logits的残差旁路。',
         '第二阶段已接收INT，因此这里应称“CFP条件表示、OCT条件表示、联合表示”，不能仅凭三条分支命名就声称严格共享／独有信息解耦。', '',
         '## 参数量', '',
         '| 组成 | 总参数 | 可训练参数 |', '|---|---:|---:|']
for name in ['projections', 'queries', 'attentions', 'reduce', 'gate_q', 'gate_k', 'experts', 'bottleneck', 'classifier', 'total']:
    item = values[name]
    lines.append(f'| {name} | {item["total"]:,} | {item["trainable"]:,} |')
lines += ['', 'BN neck的192个bias参数按原实现冻结。总计183,232个参数、183,040个可训练参数；参数本体FP32约0.70MiB。参数、梯度和SGD动量的粗略合计约2.10MiB，**不包含编码器、激活、输入token或CUDA工作区**。', '',
          '| 宽度 | ATMoE头数 | 总参数 | 可训练参数 |', '|---|---:|---:|---:|']
for d in [64, 128, 768]:
    item = formula[str(d)]
    lines.append(f'| {d} | {d//64} | {item["total"]:,} | {item["trainable"]:,} |')
lines += ['', '三种宽度仅用于容量核算，没有训练或比较验证指标；默认固定64。上述均包含独立输入投影，768维行也包含768→768投影，不能与去投影的原版成本混淆。', '',
          '## 初始化检查', '',
          '- 新模块构造不推进调用方CPU RNG；相同seed初始完整状态hash一致，不同seed不同。',
          '- HDM查询按原式N(0,d^-1)采样；线性层和注意力采用PyTorch默认初始化；BN初始weight=1、bias=0、running mean=0、running var=1。',
          '- 分类器无bias，按原DeMo的std=0.001正态初始化。实测有限样本std为'+f'{r["initialization"]["classifier_weight_std"]:.8f}，不是全零。',
          '- 新增39个可训练张量在合成batch8 CE中梯度均存在、有限且非零；两路CLS与patch输入梯度也连通。优化器参数覆盖精确。',
          '- 取特征hook不改变原EI输出；**使用新分类头则不等于原EI预测**。未把零初始化残差或初始回退结果包装成新模块输出。',
          '- untrained_bimodal_initial_state.pt只含约18万新参数的初始化状态，未训练，不包含原EI/MSRA大权重。', '',
          '## 已通过的接口检查', '',
          '1. 按实际1024 patch、768维输入，eval batch1/2/8输出均为[B,4]且有限；三组表示[B,3,64]、门控[B,1,3]且权重和为1。',
          '2. 原DeMo三模态核心复制r/n/rn权重到本原型后，三组HDM输出逐值相同；进一步复用原版gate/expert forward，将唯一写死的7d输入层改为3d，ATMoE门控及专家输出也逐值相同。',
          '3. 使用项目真实EIFusion.forward和已有attach_smsa_adapters接法、配合明确标注的mock编码器：原输出逐值不变、参数及缓冲区hash不变；特征能送入新头并反传，冻结基线无梯度。hook退出后全部移除。',
          '4. 哨兵token测试覆盖register0/4、每例图像1/2张，确认排除register/INT且图像轴mean与EI第二阶段一致；不要求CFP/OCT像素逐点配准。',
          '5. inference_mode捕获后，在其外部clone为普通张量，才能供可训练线性层保存反传输入；已验证此路径。CPU BF16 autocast前后向有限，不代表CUDA精度、显存或性能验证。',
          '6. 保留原BatchNorm：train batch1会报错，eval batch1正常。后续训练数据加载需保证批次不小于2；原1168行/batch8可整除，但不得假设所有去重或采样方式均满足。', '',
          '首次mock集成检查漏提供x_norm_regtokens字段，已修复mock返回契约并保留attempt1记录与旧检查脚本。候选模块及项目原代码未因此改动；这不是正式训练失败。', '',
          '## 尚缺的真实预检及训练条件', '',
          '- CPU mock检查没有执行真实DINO，也没有加载当前接受的EI+MSRA checkpoint。必须先核对该checkpoint及源文件hash，并确认无新头时79例或预先指定样本复现原输出；不能用本报告代替真实加载回执。',
          '- 在真实4对训练样本上做数步梯度/形状检查，检查冻结参数和缓冲区不变，再测一次batch8显存。检查通过前不建议正式启动；本轮没有执行这些GPU操作。',
          '- 原ProcessorEI.fit仍服务于原路由及分支损失。本原型用独立CE检查新头反传，尚未接入正式Trainer；后续必须明确新头的loss和optimizer接线，不能直接运行旧脚本期待它自动训练新头。',
          '- 该路线是“冻结已选EI+MSRA特征、训练新的特征分类头”的新筛选，分类头需要学习；不能把新头初始化指标低误判为代码坏，也不能隐瞒它与原路由读出的差异。',
          '- 若后续训练，必须保留旧EI+MSRA作为参考，并安排相同特征/预算的普通融合头对照，以区分HDM/专家选择与单纯增加容量。不要把额外训练预算当作冷启动公平比较。',
          '- 已有cached_head_features.pt的pooled向量不是本模块要求的完整patch+CLS，不能直接拿来声称完成真实接口验证。若缓存冻结特征，需披露固定图像和增强策略相对原在线训练的变化。',
          '- 初始化不保原预测、BatchNorm小批次限制、第二阶段已混合信息、低维投影压缩，均是需要实证处理的风险；尚无mAP/mS2收益、严格解耦或新颖性结论。', '',
          '## 来源与文件', '',
          '- [DeMo论文，AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/view/32878)。',
          '- [固定提交核心源码](https://github.com/924973292/DeMo/blob/b4f323a430b32e3a1637c3e7acb25868cb52e9cd/modeling/moe/AttnMOE.py)，分类头及初始化对照modeling/make_model.py和modeling/meta_arch.py。',
          '- bimodal_demo.py：独立双模态头；ei_feature_tap.py：可移除特征hook；protocol.json：计算前约定。',
          '- cpu_interface_checks.json / independent_verification.json：原始检查及独立容量公式、源函数对照。',
          '- completion_review.json：信源、逻辑、未证实信息三级串行自审；不含任何正式训练启动动作。', '']
(P/'DeMo双模态_接口参数初始化检查.md').write_text('\n'.join(lines), encoding='utf8')
print(json.dumps({'state': verification['state'], 'ATMoE_source_function_equivalence': source_check,
                  'parameters': count['total'], 'trainable': count['trainable'],
                  'report': str(P/'DeMo双模态_接口参数初始化检查.md')}, ensure_ascii=False))
