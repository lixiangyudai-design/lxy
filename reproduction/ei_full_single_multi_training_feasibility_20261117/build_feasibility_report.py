"""Read existing evidence and write a new feasibility package. Never runs a model."""
from pathlib import Path
import collections
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM = ROOT / 'reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified'
READS = []


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    READS.append(path)
    return path.read_text(encoding='utf-8-sig')


def write_json(name, obj):
    (HERE / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def write_csv(name, rows):
    with (HERE / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if (HERE / '训练可行性与最低成本方案.md').exists():
    raise SystemExit('Existing deliverables: refuse overwrite')

init = json.loads(read(UPSTREAM / 'verified_download/stages/EI/initialization.json'))
complete = json.loads(read(UPSTREAM / 'verified_download/stages/EI/completed.json'))
receipt_dir = ROOT / 'reproduction/ei_upstream_excluded_single_chain_20261116/request_receipts'
receipts = sorted(receipt_dir.glob('*_response.json'), key=lambda p: p.stat().st_mtime, reverse=True)[:8]
resource_receipt = checkpoint_receipt = None
for path in receipts:
    obj = json.loads(read(path))
    stdout = obj.get('stdout', '')
    if 'STATE_KEYS' in stdout and 'file_sizes' in stdout and resource_receipt is None:
        resource_receipt = (path, obj)
    if '93a863c3b4d59ebaa6beb396b95f4581d36cda57a53fe1c4301139139a6c18f5' in stdout and 'stage' in stdout and checkpoint_receipt is None:
        checkpoint_receipt = (path, obj)
if not resource_receipt or not checkpoint_receipt:
    raise SystemExit('Missing current remote metadata/hash receipts')
resource = json.loads(resource_receipt[1]['stdout'].splitlines()[-1])
checkpoints = json.loads(checkpoint_receipt[1]['stdout'])
assert resource['total'] == init['trainable_count'] == 7099026
assert resource['missing_count'] == 0
assert checkpoints[2]['SHA256'] == complete['checkpoint_SHA256']
for cp in checkpoints[:2]:
    assert cp['SHA256'] == init['upstream'][cp['stage']]['SHA256']
for label, pair in [('server_resources', resource_receipt), ('checkpoint_hashes', checkpoint_receipt)]:
    response_path, _ = pair
    shutil.copyfile(response_path, HERE / f'{label}_response.json')
    request_path = response_path.with_name(response_path.name.replace('_response.json', '_request.json'))
    READS.append(request_path)
    shutil.copyfile(request_path, HERE / f'{label}_request.json')

annotations = {}
for name in ['fit_unique', 'fit_balance', 'heldout122']:
    rows = [line.split('\t') for line in read(UPSTREAM / 'collections' / name / 'anno.txt').splitlines() if line.strip()]
    ids = [r[0] for r in rows]
    counts = [len(r[0].split(',')[1].split()) for r in rows]
    annotations[name] = dict(rows=len(rows), unique_records=len(set(ids)),
                             labels=dict(collections.Counter(r[-1] for r in rows)),
                             OCT_counts=dict(collections.Counter(counts)),
                             mean_OCT_candidates=sum(counts)/len(counts))
assert annotations['fit_unique']['rows'] == 488
assert annotations['heldout122']['rows'] == 122
fit = {r.split('\t')[0] for r in (UPSTREAM/'collections/fit_unique/anno.txt').read_text(encoding='utf-8-sig').splitlines() if r.strip()}
held = {r.split('\t')[0] for r in (UPSTREAM/'collections/heldout122/anno.txt').read_text(encoding='utf-8-sig').splitlines() if r.strip()}
assert not fit & held
write_json('data_and_resources.json', dict(annotations=annotations, record_overlap=0,
           patient_independence='UNKNOWN', remote_resources=resource, checkpoints=checkpoints))

sources = ['nets/ei_fusion.py', 'nets/base_net.py', 'nets/models.py', 'nets/processor.py',
           'nets/peft/mor.py', 'nets/backbones/backbones.py',
           'nets/dinov2/models/vision_transformer.py', 'data/dataset.py',
           'reproduction/ei_module2_bag_consistent_revision_20261116/bag_forward.py',
           'reproduction/ei_module2_bag_consistent_revision_20261116/bag_data.py',
           'reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified/run_locked_chain.py']
before = {}
for name in sources:
    p = ROOT / name
    before[p] = sha(p)
    read(p)
rows = []
for group, count in resource['groups'].items():
    rows.append(dict(group=group, parameter_count=count,
                     trainable_tensor_count=sum(n.startswith(group + '.') for n in init['trainable_names']) if group != 'route' else 2,
                     purpose='MoR与本阶段模态分类头' if 'backbones' in group else '跨模态投影' if 'projs_cls' in group else '最终模态路由'))
write_csv('原EI可训练参数清单.csv', rows)
write_json('original_trainable_names.json', init['trainable_names'])

seconds = complete['seconds']
free_bytes = int(resource['disk'].splitlines()[-1].split()[3])
two_checkpoints = 2 * resource['file_sizes']['EI']
write_csv('历史耗时与当前资源.csv', [
    dict(item='历史单图EI1911步耗时', value=seconds, unit='seconds', status='MEASURED_HISTORICAL', source='stages/EI/completed.json'),
    dict(item='两组均按历史单图速度运行的参考合计', value=2*seconds, unit='seconds', status='REFERENCE_NOT_MULTIBAG_ESTIMATE', source='2*历史单图耗时；非保证下限'),
    dict(item='历史单图峰值已分配显存', value=complete['peak_allocated_bytes'], unit='bytes', status='MEASURED_HISTORICAL', source='stages/EI/completed.json'),
    dict(item='当前可用磁盘', value=free_bytes, unit='bytes', status='MEASURED_CURRENT', source='server_resources_response.json'),
    dict(item='两个现格式完整EI检查点', value=two_checkpoints, unit='bytes', status='CALCULATED', source='2*当前EI文件尺寸'),
    dict(item='仅两检查点磁盘缺口', value=max(0,two_checkpoints-free_bytes), unit='bytes', status='CALCULATED', source='未计日志缓存等额外占用'),
    dict(item='单份可训练张量FP32原始载荷', value=4*init['trainable_count'], unit='bytes', status='CALCULATED_NOT_FILE_SIZE', source='不含序列化、优化器及缓冲区'),
    dict(item='多图完整训练耗时和显存', value='UNKNOWN', unit='UNKNOWN', status='NOT_MEASURED', source='本轮未执行前向、反向或训练'),
    dict(item='租用单价及总费用', value='UNKNOWN', unit='UNKNOWN', status='NOT_AVAILABLE', source='无服务器计费信息'),
])
write_json('paired_training_protocol_DRAFT.json', dict(
    status='PREPARATION_ONLY_NOT_TRAINING_READY', no_training_started=True,
    question='多OCT参与原EI可训练链路训练是否优于匹配的单OCT训练',
    arms=dict(S='原EI单OCT：训练随机选一张，评估排序首张',
              M='原EI多OCT：第二阶段逐图CLS取均值，第一阶段仍选同一个单图锚点'),
    common=dict(seed=0, optimizer='SGD', lr=0.001, momentum=0.95, weight_decay=0.0001,
                updates=1911, effective_record_batch=8, precision='CUDA BF16',
                scheduler=dict(name='CosineWithWarmup', warmup_steps=118, total_steps=5900, eta_min=1e-7),
                first_aux_weight=0.3, second_aux_weight=1, fusion_weight=1,
                route_supervision_weight=0.1, route_prior_gaps=[1,0.001],
                class_order=['no_amd','dry_amd','pcv','wet_amd'],
                fit_unique=488, balance_rows=936, trainable_parameters=7099026,
                initial_state_expected_SHA256=init['initial_state_SHA256'],
                original_detach_boundaries='UNCHANGED', pretrained_sources=init['upstream']),
    evaluation=dict(dataset='heldout122：反复使用的开发数据', formal_evaluation_steps=[0,1911],
                    no_test=True, no_79=True, patient_independence='UNKNOWN',
                    metrics=['Macro F1','mAP','Macro Recall','mAUC','mS2','Macro Precision','Accuracy','per_class','confusion_matrix','corrected_and_harmed']),
    unresolved=['训练模式兼容的高效变长多OCT前向接口',
                '等价性与零更新梯度核验未执行',
                '当前显存下两组统一微批量策略尚未确定；不得单独更改M批量',
                '如用激活重计算，两组需匹配且先核验数值与随机状态',
                '完整检查点空间不足；增量保存与严格重建方案尚未实现',
                '多图真实耗时和显存UNKNOWN'],
    safeguards=['不增加模块、不更改损失、不删除detach、不使用旧EI训练终点初始化',
                '同初始化、同记录顺序、同CFP和第一阶段锚点、同增强协议、同更新预算',
                '记录级损失等权；多图记录不能因K较大而得到更高总样本权重',
                '失败即停，不自动缩减预算或放宽数值标准',
                '若训练策略改变，两组均重新训练，不将历史单图终点充当匹配对照']
))

report = f'''# 原EI单OCT与多OCT完整训练对照：可行性和最低成本方案

结论：值得先完成训练接口准备；目前尚未达到启动两组训练的条件。本轮未进行模型前向、反向传播、优化器更新、GPU训练或Test访问。

## 1. 此前对照回答了什么

此前三种子200步实验只优化9,226个读出参数，不能据此否定多OCT参与原EI参数学习的价值，也不能据此认定完整训练一定有效。本轮拟解决的是这一证据缺口，不再追加新的注意力或聚合模块。

## 2. 实际必须训练哪些参数

历史初始化清单列出790个参数张量，共7,099,026个标量；本轮从服务器实际EI检查点按这些名称逐项核算，缺失0项，数量一致。

|参数组|标量数|
|---|---:|
|第一阶段CFP：MoR与分类头|1,477,732|
|第一阶段OCT：MoR与分类头|1,477,732|
|INT投影0_1|592,512|
|INT投影1_0|592,512|
|第二阶段CFP：MoR与分类头|1,477,732|
|第二阶段OCT：MoR与分类头|1,477,732|
|最终路由|3,074|
|合计|7,099,026|

这不是解冻整个DINO骨干。`nets/base_net.py:72-87`保留MoR专家及其路由的梯度，其余骨干参数冻结；分类头仍训练。`nets/models.py:170-204`分别建立第一阶段、第二阶段网络。构建时的`training=False`不能解读为这些参数均已冻结。

原始融合输出对分支分数和路由输入的detach仍保留（`nets/ei_fusion.py:123-130`）。因此分支通过原辅助损失训练，融合损失训练最终路由；本轮不引入新的可微融合链路。原损失见`nets/processor.py:188-213`。

## 3. 可以复用什么，不能复用什么

可以复用现有fit488训练的CFP和OCT单模态检查点；无需再执行两项单模态预训练。本轮重新计算了CFP、OCT、EI三个文件的SHA256，均与既有阶段回执一致。外部DINO权重可继续复用。

两组必须从同一个EI训练初始状态开始，重建后核对历史初始状态哈希。不能加载已经完成1911步的EI终点，再把它称为从相同预训练起点开始的完整对照。原初始状态能否重新逐值重建，本轮尚未实例化验证。

## 4. 多图路径为什么还需工程准备

原EI第二阶段已有先逐图处理再均值聚合的形式（`nets/ei_fusion.py:95-112`），但第一阶段CLS和INT上下文仍以每记录单张锚点为前提（69-90行）。不能将所有OCT直接送入原第一阶段来规避接口工作。

现有`bag_forward.py:60-61`明确要求全模型eval；79-107行通过多次完整EI前向捕获逐图特征。它适合此前冻结编码器的缓存提取与读出适配，尚未通过原EI训练模式验证。eval不等于禁止自动微分，但该接口不能直接冒充原训练入口。

建议独立实现一次计算第一阶段与INT、一次计算CFP第二阶段、按记录处理OCT第二阶段，再按记录均值的前向适配。直接复用原预处理、Transformer、后归一化、分类头与路由函数，不改变原源码。变长候选必须用实际分组或有效mask，不能把补齐图像计入均值；辅助损失必须按记录平均，而非按图像数额外加权。

## 5. 真实资源证据

历史单图1911步耗时{seconds:.6f}秒，即{seconds/60:.2f}分钟；RTX3090上峰值已分配显存{complete['peak_allocated_bytes']/2**30:.3f} GiB。只将该速度乘二得到约{2*seconds/60:.2f}分钟参考值，**这不是多图两组的耗时预测，也不是保证下限**。新多图耗时和显存均为UNKNOWN，不能按平均候选数线性外推。

本轮服务器GPU元数据：`{resource['gpu'].strip()}`。当前磁盘剩余{free_bytes:,}字节（{free_bytes/2**30:.3f} GiB）。单份现格式EI检查点{resource['file_sizes']['EI']:,}字节；两份需要{two_checkpoints:,}字节，仅检查点已缺{two_checkpoints-free_bytes:,}字节，未计其他输出。不删除任何历史文件。

可考虑只保存可训练张量与严格依赖清单；每份FP32张量原始载荷为{4*init['trainable_count']:,}字节，不含序列化、缓冲区和优化器。增量重建尚未实现或验证，不能把这个载荷数当作实际文件尺寸。若无法完整重建并验证整个模型状态，必须改用足够存储的完整保存。

当前单图已接近显存容量，朴素保留所有候选反向图有超额风险；本轮没有实际发生或测量OOM。优先先设计高效路径，再评估两组一致的微批量累积或激活重计算。任何策略变化必须同时应用于两组，不能只降低多图组的有效记录批量。

## 6. 数据与评价边界

fit488包含no_amd124、dry15、PCV115、wet234条唯一记录；平衡后936行，各234行。平衡行不是独立新增病例。488条中201条多OCT，候选数1至5；平衡行平均候选数{annotations['fit_balance']['mean_OCT_candidates']:.6f}。

留出122条为no_amd31、dry4、PCV29、wet58；55条多OCT。记录ID与fit488不重叠，但患者映射UNKNOWN。这122条已用于多轮开发，不能称为新的独立最终验证。不得根据其结果宣称已修复历史Test下降，本轮也不重新访问Test。

## 7. 下一步和停止条件

下一项仅做高效训练前向接口与零更新预检：单图路径复现、K=1恒等、全候选均值一致、原损失各梯度覆盖、冻结项不变、记录级批量与随机输入匹配、保存重建可复核。显存需在实际训练梯度路径测量；只做冻结前向无法证明训练时能放入显存。

以上未通过，不启动长程训练。通过后再评审一组固定配对：S单图对M多图，各1911次更新，保持原SGD、学习率、先验和损失；不加入MSRA或第三模块，使问题限定在多图参与原EI学习的作用。现有EI+MSRA结果与权重全部保留，不把此基础对照当作已完成的三模块重训。

完整总体、逐类指标、排序改善与纠错/新增错误需分别报告。若仅正确数上升而mAP下降，应如实报告取舍，不能称为全面提高；不得凭留出集中个别病例追加规则。即使该基础对照通过，也仍须另行证明论文模块的技术差异与泛化。

固定配置草案见`paired_training_protocol_DRAFT.json`。微批量、激活重计算及增量保存尚未确定，所以状态为PREPARATION_ONLY_NOT_TRAINING_READY；不是可直接执行的训练配置。
'''
(HERE / '训练可行性与最低成本方案.md').write_text(report, encoding='utf-8')
write_csv('输入来源与SHA256.csv', [dict(path=str(p), SHA256=sha(p), bytes=p.stat().st_size) for p in sorted(set(READS))])
assert all(sha(p) == h for p, h in before.items())
write_json('execution_log.json', dict(completed_at_UTC=datetime.now(timezone.utc).isoformat(),
           status='FEASIBILITY_COMPLETE_TRAINING_NOT_STARTED', model_forward=False, backward=False,
           optimizer_created=False, parameter_update=False, test_access=False,
           actual_remote_operations=['CPU加载已有EI状态字典统计命名张量', 'nvidia-smi元信息',
                                     'df磁盘元信息', 'CPU文件SHA256'],
           original_local_sources_unchanged=True, checkpoint_hashes_match_history=True,
           unresolved= ['训练接口、等价性、梯度、显存和保存重建尚待预检'],
           inputs=[str(p) for p in sorted(set(READS))]))
lines = [f'{sha(p)}  {p.name}' for p in sorted(HERE.iterdir()) if p.is_file() and p.name != 'SHA256SUMS.txt']
(HERE / 'SHA256SUMS.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
print(json.dumps(dict(status='COMPLETE', output_directory=str(HERE), trainable_count=resource['total'],
                     new_training=False, report=str(HERE/'训练可行性与最低成本方案.md')), ensure_ascii=False))
