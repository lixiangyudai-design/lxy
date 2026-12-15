"""Restricted source/log/annotation audit. No image decoding/model inference/optimizer."""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import csv, hashlib, importlib.util, json, random, subprocess, urllib.request
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
HIST=ROOT/'reproduction/fusion_gradient_preparation_20261021'
SMALL=HIST/'verified_small'
SOURCES={}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def text(path):
    path=Path(path);data=path.read_bytes();SOURCES[str(path)]=hashlib.sha256(data).hexdigest()
    return data.decode('utf-8-sig')

def read(path):return json.loads(text(path))
def csvwrite(name,rows):
    with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def jswrite(name,data):
    with (OUT/name).open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2)
def mdwrite(name,body):
    with (OUT/name).open('x',encoding='utf-8') as f:f.write(body)

stamp=datetime.now(timezone(timedelta(hours=8))).isoformat()
settings=read(ROOT/'reproduction/settings.json')
cfg=read(Path(settings['configs']['fusion']))
tp=cfg['training_params']
uni=[read(Path(settings['configs'][m])) for m in ('cfp','oct')]
graph=read(OUT/'CPU计算图连通性核验.json')
pre=read(SMALL/'preflight/passed.json')
receipt=read(SMALL/'independent_CPU_verification.json')
ref=read(HIST/'baseline_msra_reference.json')
history_cfg=read(SMALL/'repair/fusion_seed0_gradient_repair.json')
history_init=read(SMALL/'repair/initialization.json')
history_report=text(HIST/'融合梯度闭环_441步补救结果.md')
read(HIST/'protocol.json')
read(ROOT/'reproduction/smsa_root_cause_preparation_20261019/frozen_preflight_passed.json')
read(ROOT/'reproduction/official_splitAP_identity_metadata_audit_20261023/mapping_coverage_summary.json')
source_rel=['nets/ei_fusion.py','nets/processor.py','nets/base_net.py','nets/models.py',
    'nets/optimizer.py','nets/peft/mor.py','data/dataset.py','data/dataloader.py','data/augmentation.py',
    'trainer.py','predictor.py','reproduction/smsa_patch_adapter.py','reproduction/smsa_frozen_repair.py',
    'reproduction/smsa_frozen_seed0_20261019.py','reproduction/ccf_residual_20261021.py',
    'reproduction/fusion_gradient_repair_20261021.py','reproduction/fusion_gradient_screen_20261021.py']
src={rel:text(ROOT/rel) for rel in source_rel}
source_rows=[]
for rel in source_rel:
    expected=pre['source_input_sha256'].get('/root/autodl-tmp/ei_reproduction_20261017/code/'+rel,'UNKNOWN_NOT_IN_THIS_RECEIPT')
    actual=SOURCES[str(ROOT/rel)]
    source_rows.append(dict(path=str(ROOT/rel),kind='local_actual_source',SHA256=actual,
        historical_expected_SHA256=expected,comparison='MATCH' if actual==expected else ('UNKNOWN' if expected.startswith('UNKNOWN') else 'MISMATCH'),
        verification='CURRENT_BYTES_HASHED',note='No comparison with current GitHub main assumed'))
assert all(r['comparison']=='MATCH' for r in source_rows if Path(r['path']).name in ['ei_fusion.py','processor.py','dataset.py','dataloader.py','smsa_patch_adapter.py'])

# Checkpoint hashes are claims from immutable run receipts unless actual bytes exist here.
checkpoints=[('external_DINO',Path(settings['base_checkpoint']),pre['source_input_sha256']['/root/autodl-tmp/ei_reproduction_20261017/code/weights/dinov2_vitb14_reg4_pretrain.pth'])]
for modality in (0,1):
    q=ROOT/f'out/mmc-amd_train_balance/Models/mmc-amd_val/mmc_dinov2_b_modal{modality}_sgd_mor3_448.json/runs_0/best_model.pkl'
    k=f'/root/autodl-tmp/ei_reproduction_20261017/out/mmc-amd_train_balance/Models/mmc-amd_val/mmc_dinov2_b_modal{modality}_sgd_mor3_448.json/runs_0/best_model.pkl'
    checkpoints.append((f'unimodal_{modality}',q,pre['source_input_sha256'][k]))
base_local=ROOT/'reproduction/innovation_seed0_smsa_frozen_repair_20261019/outputs/mmc-amd_train_balance/Models/mmc-amd_val/fusion_seed0_smsa_patch.json/runs_0/best_model.pkl'
checkpoints.append(('selected_EI_MSRA_iteration147',base_local,ref['checkpoint_sha256']))
for role,path,expected in checkpoints:
    exists=path.is_file();actual=sha(path) if exists else 'UNKNOWN_LOCAL_CHECKPOINT_ABSENT'
    if exists:assert actual==expected;SOURCES[str(path)]=actual
    source_rows.append(dict(path=str(path),kind=role,SHA256=actual,historical_expected_SHA256=expected,
        comparison='MATCH' if exists else 'NOT_REVERIFIED',verification='CURRENT_BYTES_HASHED' if exists else 'HISTORICAL_RECEIPT_ONLY',
        note='No large checkpoint download; no remote access in this audit'))

# Only formal train/val annotations. Path existence/size checks do not decode images.
spec=importlib.util.spec_from_file_location('audit_actual_dataset',ROOT/'data/dataset.py')
dsmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(dsmod)
record_rows=[];summaries={};rng_state=random.getstate()
root=Path(settings['image_root'])
try:
    for split,collection in [('train','mmc-amd_train_balance'),('val','mmc-amd_val')]:
        annotation=ROOT/'datasplit'/collection/'anno.txt'
        lines=[x for x in text(annotation).splitlines() if x.strip()]
        unique={}
        for line_no,line in enumerate(lines,1):
            key,label=line.rsplit('\t',1)
            if key not in unique:unique[key]=dict(label=label,occurrences=0,line=line_no)
            assert unique[key]['label']==label
            unique[key]['occurrences']+=1
        hist=Counter();byclass=defaultdict(Counter);cfphist=Counter()
        weighted_oct=0;missing_total=0;repeated_inside_record=0
        for idx,(key,value) in enumerate(unique.items(),1):
            cfp,octs=[x.split(' ') for x in key.split(',')]
            assert all(cfp) and all(octs)
            n=len(octs);hist[n]+=1;cfphist[len(cfp)]+=1;byclass[value['label']][n]+=1
            weighted_oct+=n*value['occurrences']
            paths=cfp+octs
            invalid=[p for p in paths if not (root/p).is_file() or (root/p).stat().st_size==0]
            missing_total+=len(invalid)
            repeated_inside_record+=int(len(set(octs))!=n)
            obj=object.__new__(dsmod.mmc_amdDataset)
            obj.img_root=str(root);obj.modality_idx=[0,1];obj.train=False
            chosen=obj.get_img_paths(key)
            assert len(chosen[0])==len(chosen[1])==1
            assert Path(chosen[1][0])==root/sorted(octs)[0]
            obj.train=True
            selections=[]
            for seed in (0,1,2,3):
                random.seed(seed);picked=obj.get_img_paths(key)
                assert len(picked[0])==len(picked[1])==1
                assert Path(picked[1][0]).relative_to(root).as_posix() in [Path(x).as_posix() for x in octs]
                selections.append(Path(picked[1][0]).relative_to(root).as_posix())
            record_rows.append(dict(split=split,audit_record_index=idx,annotation_line=value['line'],label=value['label'],
                original_CFP_paths=' '.join(cfp),original_OCT_paths=' '.join(octs),
                CFP_candidates=len(cfp),OCT_candidates=n,unique_OCT_candidates=len(set(octs)),balanced_occurrences=value['occurrences'],
                invalid_or_zero_byte_paths='|'.join(invalid),validation_first_OCT=sorted(octs)[0],
                train_sampled_OCT_seed0_to3='|'.join(selections),actual_selected_I_each_modality=1,
                training_batch_contract='[B,1,3,448,448]',contract_evidence='actual get_img_paths call; get_imgs array construction and augmentation config; no image decoded',
                simultaneous_multi_OCT=False,clinical_same_exam_identity='UNKNOWN_NO_OFFICIAL_EXAM_MAPPING'))
        summaries[split]=dict(annotation_rows=len(lines),unique_records=len(unique),OCT_candidate_histogram=dict(hist),
            CFP_candidate_histogram=dict(cfphist),multi_OCT_records=sum(v for k,v in hist.items() if k>1),
            OCT_candidate_references=sum(k*v for k,v in hist.items()),balanced_OCT_references=weighted_oct,
            by_class_OCT_histogram={k:dict(v) for k,v in byclass.items()},
            missing_or_zero_byte_path_references=missing_total,records_with_repeated_OCT_path_inside= repeated_inside_record)
finally:random.setstate(rng_state)
assert summaries['train']['unique_records']==610 and summaries['val']['unique_records']==79
assert summaries['train']['multi_OCT_records']==256 and summaries['val']['multi_OCT_records']==37
csvwrite('OCT候选图像使用情况.csv',record_rows)
jswrite('OCT候选统计摘要.json',summaries)

# Real medical-model gradient measurements reused from existing, hash-verified logs.
gradient_rows=[];trace_summary={};history_metrics=[]
def verify_old_file(path):
    rel=path.relative_to(SMALL).as_posix()
    assert receipt['files'].get(rel)==sha(path),rel
for arm in ('control','repair'):
    path=SMALL/arm/'training_components.jsonl';verify_old_file(path)
    trace=[json.loads(x) for x in text(path).splitlines()]
    assert len(trace)==441
    trace_summary[arm]=dict(steps=441,first147_fusion_CE=float(np.mean([x['fused_CE'] for x in trace[:147]])),
        last147_fusion_CE=float(np.mean([x['fused_CE'] for x in trace[-147:]])))
    for row in trace:
        if row.get('gradient_probes'):
            for modality,g in enumerate(row['gradient_probes']):
                gradient_rows.append(dict(evidence='HISTORICAL_REAL_TRAIN_BATCH',arm=arm,step=row['iteration'],
                    parameter_scope=f'smsa_adapters.{modality}.up.weight',modality=('CFP','OCT')[modality],
                    branch_aux_gradient_norm=g['branch_norm'],hypothetical_live_fusion_gradient_norm=g['fusion_norm'],
                    actual_total_gradient_norm=g['actual_total_norm'],fusion_to_branch_norm=g['fusion_to_branch_norm'],
                    cosine_live_fusion_vs_branch=g['cosine'],fusion_connected_in_actual_arm=row['fused_CE_connected'],
                    fusion_CE=row['fused_CE'],second_branch_CE=row['second_branch_CE'],
                    first_aux_gradient_norm='FROZEN_NO_TRAINABLE_PATH',route_aux_gradient_norm='FROZEN_NO_TRAINABLE_PATH',
                    caveat='Probe of up.weight only; full adapter/all-parameter cosine UNKNOWN; BF16 numeric differences allowed; historical not new real-batch run'))
    for step in (0,147,294,441):
        path=SMALL/arm/f'validation_step{step:04d}.npz';verify_old_file(path)
        SOURCES[str(path)]=sha(path)
        with np.load(path,allow_pickle=False) as z:
            y=z['labels'];pred=z['scores'].argmax(1)
            cm=np.zeros((4,4),dtype=int);np.add.at(cm,(y,pred),1)
            tpdiag=cm.diagonal();recall=tpdiag/cm.sum(1)
            tn=cm.sum()-cm.sum(0)-cm.sum(1)+tpdiag;specificity=tn/(cm.sum()-cm.sum(1))
            s2=np.divide(2*recall*specificity,recall+specificity,out=np.zeros(4),where=(recall+specificity)>0)
            history_metrics.append(dict(arm=arm,step=step,correct=int(tpdiag.sum()),accuracy=float(tpdiag.sum()/79),mS2=float(s2.mean()),
                recalls=recall.tolist(),confusion_matrix=cm.tolist(),selection_note='Historic best selected by raw-score mAP; no new checkpoint selection or ranking claim'))
for arm,data in pre['arms'].items():
    for modality,g in enumerate(data['first_gradient_components']['gradient_probes']):
        gradient_rows.append(dict(evidence='HISTORICAL_REAL_4_CASE_PREFLIGHT_FIRST_STEP',arm=arm,step=1,
            parameter_scope=f'smsa_adapters.{modality}.up.weight',modality=('CFP','OCT')[modality],
            branch_aux_gradient_norm=g['branch_norm'],hypothetical_live_fusion_gradient_norm=g['fusion_norm'],
            actual_total_gradient_norm=g['actual_total_norm'],fusion_to_branch_norm=g['fusion_to_branch_norm'],cosine_live_fusion_vs_branch=g['cosine'],
            fusion_connected_in_actual_arm=data['first_gradient_components']['fused_CE_connected'],fusion_CE=data['first_gradient_components']['fused_CE'],
            second_branch_CE=data['first_gradient_components']['second_branch_CE'],first_aux_gradient_norm='FROZEN_NO_TRAINABLE_PATH',
            route_aux_gradient_norm='FROZEN_NO_TRAINABLE_PATH',caveat='First step only; later 8 preflight updates are historical, not rerun'))
csvwrite('损失梯度统计.csv',gradient_rows)
csvwrite('CPU结构连通性_非临床梯度.csv',graph['source_graph_rows'])

groups=[
    ('route.*',True,'YES','YES','NO','NO','NO','YES_ROUTE_CE_VS_NLL_IN_ORIGINAL_EI_REAL_COSINE_UNKNOWN','two detached inputs isolate encoder; CE and NLL optimize route'),
    ('second_backbones.{m}.fc.*',True,'NO','NO','NO','YES_OWN','NO','NO','final score detach stops fused CE'),
    ('second_backbones.{m}.backbone.MoR',True,'NO','NO','NO','YES_OWN','NO','NO','underlying dense VFM frozen, MoR trainable'),
    ('projs_cls.{target}_{source}.*',True,'NO','NO','NO','YES_TARGET','NO','NO','cross-modal projection optimized through target branch aux'),
    ('first_backbones.{m}.fc.*',True,'NO','NO','YES_OWN','NO','NO','NO','head not involved in INT generation'),
    ('first_backbones.{m}.backbone.MoR',True,'NO','NO','YES_OWN','YES_OTHER_VIA_INT','NO','NO','source encoder also receives opposite branch aux through projs'),
    ('all_dense_VFM_original_weights',False,'NO','NO','NO','NO','NO','NO','BaseNetWithFC.set_grad(mor) freezes non-MoR backbone weights'),
    ('smsa_adapters.{m}.* in selected EI+MSRA',True,'NO_FROZEN_ROUTE','NO_FROZEN_ROUTE','NO','YES_OWN','YES_OWN','NO','198016 parameters; only second-stage aux contributes under original detach'),
    ('all original EI parameters in frozen MSRA refinement',False,'NO','NO','NO','NO','NO','NO','frozen by smsa_frozen_repair; checkpoint alone does not persist requires_grad')]
trainability=[]
for name,trainable,fused,route,first,second,msra,conflict,note in groups:
    trainability.append(dict(parameter_group=name,phase='frozen_EI_MSRA' if 'smsa' in name or 'frozen MSRA' in name else 'original_EI_MoR',
        trainable_in_named_phase=trainable,final_fusion_CE=fused,route_NLL=route,first_aux_CE=first,second_aux_CE=second,
        gradients_in_frozen_MSRA_phase=msra,active_fusion_aux_conflict_measurable=conflict,
        evidence='actual source plus CPU graph connectivity; real-model norms only where log explicitly records',note=note))
csvwrite('梯度路径与参数可训练性.csv',trainability)

# Save only reference implementation source, never run it or fetch datasets.
url='https://raw.githubusercontent.com/AMLab-Amsterdam/AttentionDeepMIL/master/model.py'
payload=urllib.request.urlopen(url,timeout=20).read()
with (OUT/'reference_AttentionDeepMIL_model.py.txt').open('xb') as f:f.write(payload)
jswrite('候选文献来源.json',dict(paper='Ilse et al., Attention-based Deep Multiple Instance Learning, ICML 2018',
    paper_url='https://proceedings.mlr.press/v80/ilse18a.html',code_url=url,
    retrieved_at=stamp,code_SHA256=hashlib.sha256(payload).hexdigest(),executed=False))

for path,h in list(SOURCES.items()):
    if not any(r['path']==path for r in source_rows):
        source_rows.append(dict(path=path,kind='configuration_or_evidence',SHA256=h,historical_expected_SHA256='NOT_APPLICABLE',comparison='READ_AND_HASHED',verification='CURRENT_BYTES_HASHED',note='Only explicitly selected files; no Test dataset read'))
csvwrite('源码版本及SHA256.csv',source_rows)

g0=[x for x in gradient_rows if x['arm']=='repair' and x['evidence']=='HISTORICAL_REAL_TRAIN_BATCH' and x['modality']=='CFP']
g1=[x for x in gradient_rows if x['arm']=='repair' and x['evidence']=='HISTORICAL_REAL_TRAIN_BATCH' and x['modality']=='OCT']
summary=dict(time=stamp,decision='ONLY_PRIORITY_CANDIDATE_A_ABMIL_OCT_INSTANCE_POOLING',
    evidence_scope='structural bottleneck established; predictive benefit untested',
    checkpoints_fresh_reverified='external DINO only; task checkpoints absent locally, hashes inherited from source-matched receipts',
    OCT=summaries,gradient_probe_summary=dict(CFP_negative_probes=sum(x['cosine_live_fusion_vs_branch']<0 for x in g0),CFP_total_probes=len(g0),
        OCT_cosine_min=min(x['cosine_live_fusion_vs_branch'] for x in g1),OCT_cosine_max=max(x['cosine_live_fusion_vs_branch'] for x in g1)),
    history_metrics=history_metrics,history_train_CE=trace_summary,
    candidate=dict(name='ABMIL non-gated attention pooling, second-stage OCT CLS only',D=768,H=64,
        trainable_parameters=768*64+64+64,formula='a_i=masked_softmax(w^T tanh(V h_i+b)); h=sum_i a_i h_i',
        all_original_parameters_frozen=True,EI_INT_retained=True,only_existing_second_OCT_aux_CE_trains_pool=True,
        detach_changes=0,PCGrad=False,initial_mean_not_first_slice_equivalent=True,
        immediate_new_training=0,proposed_conditional_screen_updates=147,training_arms=1,
        uniform_mean_control_train_updates=0,candidate_not_implemented=True),
    run_boundaries=dict(real_model_inference=0,real_image_decoding=0,new_training=0,optimizer_step=0,
        synthetic_CPU_source_graph_only=True,historical_real_batch_gradients_reused=True,Test_access=False,server_access=False))
jswrite('审计结论与证据摘要.json',summary)

cost_train=summaries['train']['OCT_candidate_references'];cost_val=summaries['val']['OCT_candidate_references']
cached_bytes=(cost_train+cost_val)*768*4
all_factor=(3*(610+79)+cost_train+cost_val)/(4*(610+79))
weighted_factor=(3*1168+1887)/(4*1168)
src_table='\n'.join(f'| `{r}` | `{SOURCES[str(ROOT/r)]}` |' for r in ['nets/ei_fusion.py','nets/processor.py','nets/base_net.py','data/dataset.py'])
oct_table='\n'.join(f"| {s} | {v['unique_records']} | {v['multi_OCT_records']} | {v['OCT_candidate_references']} | {v['missing_or_zero_byte_path_references']} |" for s,v in summaries.items())
metric_table='\n'.join(f"| {r['arm']} | {r['step']} | {r['correct']}/79 | {100*r['mS2']:.4f}% | {' / '.join(f'{100*x:.2f}' for x in r['recalls'])} |" for r in history_metrics if r['step'] in (0,294,441))

mdwrite('EI源代码瓶颈审计报告.md',f'''# EI 源代码瓶颈审计报告

## Material Passport

模式：代码证据审计／validate。时间：{stamp}。执行者：当前主智能体串行。实际源码计算图连通性 VERIFIED；真实训练批次梯度采用历史日志、当前重核哈希；多图对分类收益 UNTESTED。没有新临床模型推理或训练。

## 唯一决策

**优先保留候选 A：只对第二阶段 OCT 的多实例 CLS 做 Attention-based MIL（ABMIL）池化。先做 0 更新步的输入敏感性/接口核验，再决定是否值得一次仅 147 更新、49280 参数的固定短筛选。当前不实现候选，不启动训练。**

直接证据是多张候选在当前前向中没有同时进入，而不是已经证明多图一定涨点。候选 B 已有一次接通分数梯度的失败短对照，且原活动损失之间没有已核实的普遍冲突，故本轮不选 PCGrad 或继续解除 detach。

## 一、源码与实际运行版本

`settings.json` 记录源 commit `eff23d0a599e345fbdbfe85eca5595863b2d1192`，这里只视为来源元信息，不声称其等于当前 GitHub main。当前源码逐字节哈希如下：

| 文件 | SHA256 |
|---|---|
{src_table}

ei_fusion、processor、dataset、dataloader、smsa_patch_adapter 与 2026-10-21 实际运行 preflight 回执的哈希一致。原 EI 工厂加载两路单模态 MoR，再创建第二阶段新线性分类头、INT 投影与 route；实际已选 EI+MSRA 则由完整融合 checkpoint 加载，原 EI 冻结，仅适配器曾训练。

选中 EI+MSRA 来源：第147步，checkpoint SHA256 `{ref['checkpoint_sha256']}`。原 EI+MSRA 整体状态哈希 `277f569862b5e079fd1a30dd8a56e43e0881f03149339fd3ce5fadc780e6f8dc`，1494 个原 EI 状态张量冻结。**大任务权重不在本机，未连接服务器，本轮不能重新读取它们核验**；本轮可核对来源回执、运行代码哈希、局部 delta 和验证数组。外部 DINO 文件本地存在且重新哈希匹配。`requires_grad` 由构建/冻结代码决定，不由 state_dict 本身证明。

正式配置：mm CE=1、每路 first CE=0.3、每路 second CE=1、route NLL=0.1；`score_sup=true`，`prior_gaps=[1,0.001]`，batch8、448。runtime 原学习率0.001；历史441步梯度实验另用0.0001及3个调度 epoch，不能混作同一训练协议。route 标签是按加权分支 CE 的 argmin 产生并 detach；不是患者元数据，也不是类别专属融合参数。

## 二、A：融合损失梯度路径

本地 `EIFusion.forward` 先生成第一阶段 CLS，经 `projs_cls` 形成对侧 INT；第二阶段 CLS 产生分支 logits；route 输入 CLS 拼接后 detach，route softmax 后对 **detach 的分支 logits** 加权。`ProcessorEI.fit` 再累加融合 CE、两阶段辅助 CE 与 NLL。

| 参数组 | 原 EI 可训练阶段收到的监督 |
|---|---|
| route | 融合 CE + route NLL；两个输入 detach 不阻断对 route 自身的梯度 |
| 第二阶段分类头、MoR | 本模态第二阶段辅助 CE；最终融合 CE 到不了 |
| 跨模态 projs_cls | 对应目标模态的第二阶段辅助 CE |
| 第一阶段分类头 | 本模态第一阶段辅助 CE |
| 第一阶段 MoR | 本模态第一阶段辅助 CE，以及经 INT 传来的对侧第二阶段辅助 CE |
| 原 dense VFM 权重 | MoR 模式下冻结 |
| 已选冻结 EI+MSRA 路线中的适配器 | 仅本模态第二阶段辅助 CE；第一阶段、route、融合 CE 没有到它的活动路径 |

### 实际计算图核验与边界

新 CPU 探针执行的是本地 **实际 EIFusion.forward、BaseNetWithFC.forward 和 ProcessorEI.fit 的损失计算**，在 `_backward` 入口截获，确保未触及任何 optimizer/scheduler。随后仅 autograd/backward 测连通性，清空梯度并逐字节核对探针状态不变。为避免自动下载/构建大骨干，编码器替换为 D=8 的 toy token mixer；输入是合成数据。它证明上述 detach/损失连接关系，**不代表真实 DINO 医学模型的梯度量级**。详见 `CPU计算图连通性核验.json`、`CPU结构连通性_非临床梯度.csv`。

保留 `route_feature.detach()`、只在同一批分支分数算术中去掉 `out_scores.detach()`，预测数值逐值不变，但融合 CE 能到达第二阶段头/编码器、投影、第一阶段源编码器，仍到不了第一阶段分类头。不是同时删除两个 detach；历史源码未修改。

### 历史真实训练梯度：没有重复诊断训练

读取现成 441 步对照/修复的原始 `training_components.jsonl`、preflight、CPU 回执，哈希吻合。探针只覆盖两路 `smsa_adapters.*.up.weight`，不覆盖所有参数，不声称本轮新跑真实训练 batch。分支梯度和“假设接通后的融合梯度”的范数、比例、余弦逐项导出至 `损失梯度统计.csv`。

修复组4个真实 batch 探针（1/147/294/441）：CFP 余弦约 0.5720、0.7142、0.5707、-0.5720，只有末次为负；OCT 余弦范围 {summary['gradient_probe_summary']['OCT_cosine_min']:.6f}—{summary['gradient_probe_summary']['OCT_cosine_max']:.6f}。4例预检首步 CFP 余弦 -0.4507、OCT 0.99998。只说明局部冲突和明显模态不对称，不证明全程冲突。原 detach 方案中这些融合梯度是**假设接通的探针**，不是实际优化器使用的梯度；融合与辅助在原冻结路线没有共同活动梯度，余弦应记为未定义，不能填0或据此直接用 PCGrad。

全参数、不同单模态辅助项之间以及原 EI route 上的真实梯度范数/余弦 **UNKNOWN**；没有将 toy 数值或某一个 up.weight 伪装成这些统计。范数小不能自动定为有害，低 CE、BF16、route 权重、batch 都会影响尺度。

### 已有接通实验的反证

| arm | 更新步 | 正确数 | mS2 | no/dry/PCV/wet Recall(%) |
|---|---:|---:|---:|---|
{metric_table}

上述正确数/混淆矩阵/mS2 从已存 NPZ 重新计算，不执行模型；两组0步逐值一致。历史 best=294 是**当时 raw-score mAP 选点**，本轮不重新选点，也不把旧 raw mAP 与当前 Softmax mAP 混用。接通后的 best 为64/79，低于起点67/79；441终点66/79且mS2仍低于起点。改善 wet 同时损失 dry/PCV。因而已有证据不支持“解除这一 detach 就能补救”；也不能扩展成所有优化策略均无效。

## 三、B：OCT 实际使用方式

| 集合 | 唯一记录 | 多 OCT 记录 | OCT 路径引用 | 缺失/空文件路径引用 |
|---|---:|---:|---:|---:|
{oct_table}

训练 OCT 候选数分布：1张354、2张181、3张67、4张5、5张3；验证：1张42、2张24、3张10、4张2、6张1。训练256/610={256/610:.2%}、验证37/79={37/79:.2%}受多候选选择影响。训练路径引用952、验证134，现有候选路径均存在、非空且记录内无重复 OCT 路径；**这只是路径可用性，未解码核查图像质量，也未获得同次检查临床身份元数据**。dry 19条唯一训练记录中12条有多 OCT；重复平衡到292行并不增加独立病例。

当前实际 `get_img_paths`：训练 `random.sample(paths,1)[0]`，验证 `sorted(paths)[0]`；对689记录分别调用实际方法核验 I=1，训练固定四种 seed 的抽样也每次仅1张。`get_imgs` 对选中列表构造数组，增强尺寸448，因此单样本 `[1,3,448,448]`，batch `[B,1,3,448,448]`。本轮没有解码图像获取新医学模型输出，此形状由实际路径选择和数组构造确认。

单模态 `BaseNetWithFC` 理论上对 I 做 **max 分数/特征池化**，EI 第一阶段调用同一包装器；EI 第二阶段理论上对 I 做 **mean token 池化**。两者数学上不同，但当前 I=1 时 max=mean=本图，差异不生效。模型具有 I 维接口，不代表当前实验已经同时用过多 OCT。SMSA 处理每张图的 patch，不会自行读取被加载器丢弃的 OCT。

训练在候选集合上随机取样、验证总是第一张，**输入选择策略不同是已确认事实**；不能称它们是不同疾病总体分布，也未证明该差异造成了多少错分。更不能仅凭多候选就认定后续候选都更有判别力。

## 四、唯一候选与最小验证

具体方法为 Ilse 等 ICML2018 的非门控 ABMIL 实例注意力池化，[论文](https://proceedings.mlr.press/v80/ilse18a.html)、[作者代码](https://github.com/AMLab-Amsterdam/AttentionDeepMIL)。原方法用于 bag-level MIL；这里仅借用 pooling 算子接入四类 EI，不复制其二分类 CNN 和 Sigmoid 分类器。

接入点：第二阶段 OCT 每张图经原 INT+Transformer+MSRA+norm 后的 CLS，**在原 I 维 mean 聚合处替换为加权 CLS**，后接原 OCT 分类头与原自适应融合。第一阶段 OCT 仍保持原单图选择，第一阶段 CFP、第二阶段 CFP、INT 生成/插入位置均不改；同一个 CFP INT 给该记录所有 OCT 实例，保留 EI 跨模态提示。这是有意限定的最小版本，不声称已解决第一阶段单图提示问题。

令 h_i∈R768，a_i=masked_softmax(wᵀ tanh(Vh_i+b))，h=Σa_i h_i。选非门控版本、隐藏64：V=64×768、b=64、w=64，共 **49280参数**；末标量层不加常数偏置，因为其在实例 softmax 中抵消。不是空间 patch 注意力，也不是残差输出分支；实例数维的权重不能由单张图内部的 Transformer attention 代替。I=1 时 a=1，池化等于原结果且注意力参数收不到该样本的有效梯度。

完整候选、成本、保护规则与停止条件详见 `模块候选比较与停止条件.md`。当前结论只支持进入接口/输入信息诊断；**尚不支持把 A 称为已经有效的第二创新模块**。

## 五、未证实事项与审计

尚未测量逐 OCT 特征/分数差异、错分是否与被选 OCT 有关、ABMIL收益/真实时长/峰值显存；没有患者级独立性的新证据。权重不在本机，后续需要恢复已记录且哈希匹配的原 checkpoint，不能偷偷换起点。本轮没有服务器核验声明。

信源：主要运行源码hash一致、历史原始探针和NPZ重核；逻辑：零梯度路径与冻结、假设梯度与实际梯度、I接口与实际I值分别记录；未证实：不声称归零是唯一根因、MIL必涨点、患者独立、统计显著或 Test 改善。统计风险检查：因果过度推断、局部探针外推、多次开发筛选、指标口径混用、小样本、类别失衡、伪重复、缺失数据、训练/验证混用、选择偏差、创新性过度声称，共11项均作范围限制。

本轮保护：未训练、optimizer.step=0、未新建临床模型推理、未读取 Test 数据/标签/特征/预测、未修改历史文件；CPU 探针状态不变且梯度清空。完成后停止。
''')

mdwrite('模块候选比较与停止条件.md',f'''# 单模块候选比较与停止条件

## Material Passport
模式：审计后建议；不是训练授权或已完成实验。时间：{stamp}。

| 方向 | 已有证据 | 关键缺口 | 本轮决策 |
|---|---|---|---|
| A：第二阶段 OCT ABMIL 池化 | 256/610训练、37/79验证多候选；实际I=1，路径存在；实例信息未同时利用 | 未测多实例信息互补/质量、收益和真实资源 | 唯一优先候选，先0更新诊断 |
| B：只解除最终分数detach | 源图证实能恢复融合梯度；已有441步对照 | 已做短筛选未通过；不能归因唯一优化瓶颈 | 不重复优先开展 |
| B扩展：PCGrad | 少数批次CFP假设融合梯度负余弦，OCT大多高度同向 | 原活动目标不共享融合梯度；未有全参数普遍冲突和优化收益证据 | 不加入 |

## 下一步最小、分门槛的验证（本轮不执行）

1. **0新增训练更新**：先恢复并核对 EI+MSRA 原 checkpoint `{ref['checkpoint_sha256']}`。只对既定 train/val 记录提取冻结多 OCT 第二阶段 CLS；不碰Test。先核对所有实例属于同标注记录、padding mask、I=1退化、原单图路径逐值复现、参数与缓冲不变，检查多实例特征是否几乎一致、非首张是否带来分数变化。不能把图像质量、同次检查身份当作已知。
2. 同一冻结特征上算原首张对照、**无参数全实例均值对照**。这一步区分“增加可用图像”与“学习注意力”的作用。均值对照不训练。新的完整验证只作预先固定开发检查，不搜索视图组合、不按标签选最优OCT。
3. 若前两项确认有可用实例差异且无数据/形状问题，才考虑**1个学习池化训练组，最多147次更新（batch8，约1个1168行平衡列表周期）**，只训练49280个pool参数，原EI/MSRA/头/route全部冻结，不解除任何detach。使用现成第二阶段OCT辅助CE系数1；融合CE本来不会给pool梯度，不能假称已融合感知训练。其它损失/先验保持原样且不新增损失。与固定均值对照共享完全相同的冻结实例特征；不重训单模态、EI或MSRA，不接DeMo。
4. 冻结特征缓存采用固定、非增强的输入时，应对三个比较对象统一，并披露与原随机视图/增强训练的区别。第一阶段仍单图，固定其缓存选择，不把缓存训练说成原端到端训练的等价重复。优化器和学习率须在之后的正式配置中预先固定，本轮不搜索或启动。0步和147步固定评估，不据中途结果续训；这147步只是低成本可行性筛选，阴性不证明所有预算无效。

## 成本（算术，不是实测计时）

- 所有实例只在第二阶段OCT扩展，四路编码pass中其它三路保持1张。610唯一训练+79验证共需原3×689个pass，加 {cost_train}+{cost_val} 个第二阶段OCT pass。等分支成本近似下，总编码计算约 **{all_factor:.4f}倍**单图（增加{100*(all_factor-1):.2f}%）；只扩展第二阶段OCT自身约{(cost_train+cost_val)/689:.4f}倍。实际骨干、缓存、MSRA、内存与I/O不同，不能换算为已测GPU分钟。
- 若按1168平衡行逐行重复提取而不去重，OCT候选引用1887，四路pass近似{weighted_factor:.4f}倍；应先对610唯一记录去重缓存，保持采样次数仅在轻量训练使用。
- 仅第二阶段OCT CLS 的 FP32 数据量：({cost_train}+{cost_val})×768×4={cached_bytes} bytes（{cached_bytes/1024**2:.3f} MiB），不含索引、其它分支及缓存容器。pool权重FP32为197120 bytes（0.188 MiB），SGD动量等另计。
- 串行/分块提取冻结实例可以避免I=6图像同时入GPU；多实例同时编码会提高峰值，不能以原batch8单图显存断言能直接容纳。绝不自动减分辨率、改变batch或加预算。
- **新增骨干训练=0；候选训练最多147更新；真实GPU耗时与显存UNKNOWN**。本轮无GPU动作，后续缓存提取是新增推理开销，须单独记录。

## 初始化、评价和停止

最后w置零使初始实例权重均匀；这等价**全实例均值**，不等价原验证第一张。I=1须逐值等价，I>1不能伪造原输出一致。首步V的梯度可为0，w更新后应检查内层非零（后续训练前单独预检，本轮不运行）。

若多候选缺失/重复、实例特征无差异、缓存无法保留原INT语义、冻结/单图等价失败，停在0步，不训练。若统一均值已解释全部收益、注意力147步不能稳定优于均值和原首张，则不接受“学习实例权重”的模块收益。

如后续正式授权筛选，建议固定保护门槛：至少68/79且严格高于两个固定对照的正确数，mS2≥89.2649%、Macro F1≥84.6982%，四类召回不低于100/80/85/73.6842%；Softmax mAP/mAUC全报，仅排序提升不能当纠错。门槛应在正式配置签定，不在失败后放宽。不扫描多种hidden/层位/温度，不追加种子或训练预算，不自动改成门控版ABMIL。

不满足即保留原EI+MSRA并停止；当前79例反复用于开发，过门槛也不等于独立泛化/显著性或原创模块成立。患者映射缺失单独披露，不因此伪造患者级结论。

## 现有方法来源

Ilse M., Tomczak J., Welling M. Attention-based Deep Multiple Instance Learning. ICML2018, PMLR80:2127–2136。
论文：https://proceedings.mlr.press/v80/ilse18a.html
官方代码：https://github.com/AMLab-Amsterdam/AttentionDeepMIL （只借非门控实例pool，原CNN与二分类读出不移植）。

结论：值得的是**验证当前确实没有用到的多实例信息**，而不是已经有证据保证注意力胜过均值。先0新增训练，证据支持后至多1组147更新。本轮结束，等待指令。
''')

# All historical inputs must still have identical bytes; add full artifact manifest.
assert all(sha(Path(path))==h for path,h in SOURCES.items())
jswrite('execution_receipt.json',dict(time=stamp,command='D:/python/python.exe -X utf8 collect_and_report.py',
    input_files=list(SOURCES),source_files_unchanged=True,new_training=0,optimizer_step=0,
    new_real_model_inference=0,new_image_decoding=0,clinical_gradient_evidence='historical logs only',
    CPU_graph_only=graph['state'],CPU_model_state_unchanged=graph['state_unchanged'],CPU_gradients_cleared=graph['gradients_cleared'],
    no_Test=True,no_server_access=True,decision=summary['decision']))
lines=[f'{sha(p)}  {p.name}' for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='SHA256SUMS.txt']
with (OUT/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
print(json.dumps(dict(output=str(OUT),record_rows=len(record_rows),historical_gradient_rows=len(gradient_rows),
    train_multi=summaries['train']['multi_OCT_records'],val_multi=summaries['val']['multi_OCT_records'],decision=summary['decision'],state='COMPLETED_NO_TRAINING'),ensure_ascii=False))
