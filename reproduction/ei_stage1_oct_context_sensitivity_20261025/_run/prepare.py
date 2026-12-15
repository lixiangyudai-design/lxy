"""Pin the one declared counterfactual; no data extraction or model execution."""
from pathlib import Path
import hashlib,json,numpy as np
TASK=Path(__file__).resolve().parents[1];ROOT=TASK.parents[1]
Z=ROOT/'reproduction/ei_oct_multi_instance_zero_train_20261025';S=Z/'layout_consistent_run'
P=ROOT/'reproduction/ei_oct_redundancy_complementarity_audit_20261025'
D=ROOT/'reproduction/ei_oct_deep_evidence_audit_20261025'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
source=read(S/'source_checks.json');pins=dict(source['source_SHA256'])
for rel,h in pins.items():assert sha(ROOT/rel)==h,rel
extra=['datasplit/mmc-amd_val/anno.txt','datasplit/mapping_mmc-amd.json',
       'reproduction/shared_gate_control_20261019.py','reproduce.py',
       'reproduction/ei_oct_multi_instance_zero_train_20261025/authorized_records.json',
       'reproduction/ei_oct_multi_instance_zero_train_20261025/frozen_mean_probe_v3.py',
       'reproduction/ei_oct_abmil_single_screen_20261025/screen.py',
       'reproduction/ei_oct_abmil_single_screen_20261025/abmil_pool.py']
for rel in extra:pins[rel]=sha(ROOT/rel)
for n in ['val_per_OCT_CLS.npz','full_metrics.json','source_checks.json','interface_checks.json','completed.json']:
 assert sha(S/n)==read(S/'server_result_SHA256.json')[n],n
 pins[(S/n).relative_to(ROOT).as_posix()]=sha(S/n)
cache=np.load(S/'val_per_OCT_CLS.npz',allow_pickle=False);author=[r for r in read(Z/'authorized_records.json') if r['split']=='val']
anno=[s.split('\t') for s in (ROOT/'datasplit/mmc-amd_val/anno.txt').read_text(encoding='utf-8-sig').splitlines()]
classes=['no_amd','dry_amd','pcv','wet_amd']
assert cache['ids'].tolist()==[a[0] for a in anno]==[a['record_id'] for a in author]
assert cache['labels'].tolist()==[classes.index(a[1]) for a in anno]
assert np.array_equal(np.diff(cache['offsets']),cache['candidate_counts']) and cache['features'].shape==(134,768)
assert sum(cache['candidate_counts']>1)==37 and sum(cache['candidate_counts']==1)==42
for row,n in zip(author,cache['candidate_counts']):assert row['OCT_candidates']==len(row['OCT_paths'])==n
# The runtime snapshot is server-specific; do not substitute the Windows config.
pins['runtime_configs/mmc_dinov2_b_ei_modal01_all_sgd_ft_448.json']=sha(P/'remote_inputs/runtime_config.json')
pins['reproduction/fusion_gradient_repair_20261021/baseline_msra_reference.json']=sha(P/'remote_inputs/baseline_msra_reference.json')
ei=(ROOT/'nets/ei_fusion.py').read_text();dataset=(ROOT/'data/dataset.py').read_text()
assert "first_features[_m]['cls']" in ei and "self.projs_cls['{}_{}'.format(modality, _m)]" in ei
assert 'if _m == modality:' in ei and 'torch.mean(x, dim=1)' in ei and 'p = sorted(paths)[0]' in dataset
protocol=dict(task='EI_stage1_OCT_context_sensitivity',source_gate_passed=True,training_updates=0,backward=0,no_optimizer=True,no_Test=True,
 class_order=classes,records=79,multi_records=37,single_records=42,
 A=dict(stage1_OCT='sorted OCT path index0',stage2_OCT='all original candidates, post-norm CLS arithmetic mean',must_equal_authoritative_logits_bitwise=True),
 B=dict(stage1_OCT='sorted OCT path index1 only if K>1; otherwise identical to A',stage2_OCT='all original candidates, each naturally recomputed in B; mean computed only from B outputs',no_A_cached_CLS_in_B=True),
 unchanged=['CFP input','checkpoint','MSRA','INT parameters','heads','router','record order','batch8','448 preprocessing','BF16 SDPA'],
 labels_usage='posthoc metrics only; selection rule depends only on sorted paths and K',
 source_expected='changed stage1 OCT may alter OCT-to-CFP INT, CFP stage2 CLS and route; no direct dependency to OCT stage2 because that prompt comes from stage1 CFP',
 original_code_not_modified=True,implementation='independent script; first OCT module input pre-hook; existing post-norm mean interface; original full downstream forward',
 checkpoint_SHA256=source['checkpoint_SHA256'],state_SHA256=source['state_SHA256'],input_SHA256=pins,
 runtime='one GPU, seed0 for reproducibility, no optimizer; original fixed batch8,eval,448,BF16,EI_USE_SDPA1',
 skips='42 K1 records unmodified; all-K1 batches need no B computation; K1 padding in mixed original batches verified exact',
 reextraction_scope='A uses authoritative cached mean, no full A/ABMIL feature reextraction; B only necessary multi-record candidate forwards, with fixed-size original batches; no train features/images read',
 stops=['any source or ID/label/offset mismatch','A logits not exactly equal authoritative mean','model/source/checkpoint changed','failure of original downstream interface or fixed-input controls'],
 no_extra_conditions=True,no_threshold_for_sensitivity=True,no_auto_followup=True)
with (TASK/'counterfactual_protocol.json').open('x',encoding='utf-8') as f:json.dump(protocol,f,ensure_ascii=False,indent=2)
doc='''# 第一阶段OCT上下文：真实源码数据流审查

结论：源码支持这条待检验依赖，允许进入一次冻结对照；尚未证明它是性能瓶颈。

| 阶段 | 真实输入/规则 | 输出 | 依赖与A/B预期 |
|---|---|---|---|
| 数据加载 | `data/dataset.py`190–215：train随机1张，eval `sorted(paths)[0]`，每模态I=1 | 固定CFP与排序首张OCT，batch8 | B仅将第一阶段OCT输入换为排序第二张；不改数据文件 |
| 第一阶段CFP | `BaseNetWithFC.forward`21–48，I=1 | CFP CLS和分数 | 不依赖OCT，A/B应相同 |
| 第一阶段OCT | 同一原OCT第一阶段网络，I=1 | OCT CLS和分数 | A用第0张，B对K>1用第1张；变化需实测 |
| OCT→CFP INT | `ei_fusion.py`83–90，target0/source1，`projs_cls['0_1']` | CFP第二阶段提示 | 输入来自第一阶段OCT，因此可随B变化 |
| CFP→OCT INT | 同段target1/source0，`projs_cls['1_0']` | OCT第二阶段提示 | 来自固定CFP，不直接受第一阶段OCT影响 |
| 第二阶段CFP | 固定CFP图＋OCT→CFP提示，原MSRA/Transformer/norm | CFP CLS、原Linear分数 | 可受B上下文影响；必须自然重算 |
| 第二阶段OCT | 每张原候选OCT＋固定CFP→OCT提示，原MSRA/Transformer/norm | 每图768维post-norm CLS | 图中无第一阶段OCT→此分支的直接边；B仍自然重算必要候选并测量，不能拿A缓存混入B |
| 实例聚合 | `ei_fusion.py`99–112本有实例均值；当前诊断入口为`frozen_mean_probe_v3.py`的norm CLS接口 | 全部OCT CLS算术均值 | 原加载只给I=1；权威多图实现逐图计算、固定第一阶段，再在相同post-norm接口取均值 |
| 原分类与路由 | 两路`Linear(768,4)`；拼接CLS经原`Linear(1536,2)`与Softmax，模态分数加权 | 最终四类logits | 受CFP CLS/分数和OCT均值影响；B不能手工替换或冻结路由输出 |

源码依据：`nets/ei_fusion.py`64–130、`nets/base_net.py`21–64、`reproduction/smsa_patch_adapter.py`60–89。MSRA仍在各第二阶段最后block前作用于patch；本任务不改变它。INT投影MLP、原头、路由全保留。

真实均值入口为`reproduction/ei_oct_multi_instance_zero_train_20261025/frozen_mean_probe_v3.py`，其权威产物仅在`layout_consistent_run/`。已知ABMIL的`screen.py`在`reproduction/ei_oct_abmil_single_screen_20261025/`；只读核查其接入，不运行或重做ABMIL。此前深层审计已说明：改变第一阶段可能经CFP路径影响最终结果，但当时未做此干预。

独立脚本不修改原forward：用第一阶段OCT模块的输入pre-hook实现固定选图；用既有post-norm CLS接口实现既定多图均值。A只复用权威A缓存；B的全部聚合输入来自B自身的自然前向，CFP和INT在B中重新计算，原头及路由照常执行。比较A缓存与B特征仅用于测量，不作为B输入。

所有路径关联使用完整正式record ID及原OCT路径组；不推断患者/眼别/就诊。输入哈希及预固定规则见`counterfactual_protocol.json`。未经A的79例bitwise核验不得开始B。没有敏感性阈值，没有按标签选图，没有追加条件。
'''
with (TASK/'source_dataflow_audit.md').open('x',encoding='utf-8') as f:f.write(doc)
with (TASK/'_run/input_preparation.json').open('x',encoding='utf-8') as f:json.dump(dict(state='passed',local_key_input_SHA256={str(ROOT/p):h for p,h in pins.items() if not p.startswith(('runtime_configs/','reproduction/fusion_gradient_repair_'))},prior_report=dict(path=str(D/'EI多OCT均值池化深层瓶颈审计报告.md'),SHA256=sha(D/'EI多OCT均值池化深层瓶颈审计报告.md')),all79_aligned=True,counts=dict(multi=37,single=42),image_hash_recalculation=False,ABMIL_repeated=False),f,ensure_ascii=False,indent=2)
print('Source gate passed, all79 cache IDs/labels/offsets pinned; fixed A/B only')
