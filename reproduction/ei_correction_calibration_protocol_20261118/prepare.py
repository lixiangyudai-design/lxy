"""Prepare one record-level calibration protocol. No training/model imports."""
from pathlib import Path,PurePosixPath
from collections import Counter
import random,json,csv,hashlib,math
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
OLD=ROOT/'reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified'
REMOTE=PurePosixPath('/root/autodl-tmp/ei_reproduction_20261017/code/reproduction')/HERE.name
CLASSES=['no_amd','dry_amd','pcv','wet_amd']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8',newline='') as f:
        if isinstance(obj,str):f.write(obj)
        else:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def rows(p):return [line.rsplit('\t',1) for line in p.read_text(encoding='utf-8-sig').splitlines() if line.strip()]

def main():
    inputs=[OLD/'collections/fit_unique/anno.txt',OLD/'collections/heldout122/anno.txt',OLD/'split_locked.json',
            OLD/'protocol_locked.json',OLD/'计算完成回执.json',OLD/'completion_verified.json']
    inputs += [OLD/'configs'/f'{s}.json' for s in ['CFP','OCT','EI']]
    hashes={str(p.relative_to(ROOT)):sha(p) for p in inputs}
    fit=rows(inputs[0]);dev=rows(inputs[1]);old=read(inputs[2]);chain=read(inputs[3]);times=read(inputs[4])
    assert len(fit)==488 and len(dev)==122
    assert [r for r,c in fit]==old['fit_ids'] and [r for r,c in dev]==old['holdout_ids']
    lookup=dict(fit+dev);assert len(lookup)==610
    assert not set(r for r,c in fit)&set(r for r,c in dev)
    assert Counter(c for r,c in fit)==dict(zip(CLASSES,[124,15,115,234]))
    # Single stratified draw, based only on official labels and seed; no predictions.
    rng=random.Random(2026);cal_set=set();sizes={}
    for c in CLASSES:
        candidates=[r for r,label in fit if label==c]
        n=math.floor(len(candidates)*.20+.5);sizes[c]=n
        cal_set.update(rng.sample(candidates,n))
    upstream=[(r,c) for r,c in fit if r not in cal_set]
    calibration=[(r,c) for r,c in fit if r in cal_set]
    assert len(upstream)==390 and len(calibration)==98
    assert Counter(c for r,c in upstream)==dict(zip(CLASSES,[99,12,92,187]))
    assert Counter(c for r,c in calibration)==dict(zip(CLASSES,[25,3,23,47]))
    role_sets=[set(r for r,c in group) for group in [upstream,calibration,dev]]
    assert all(not role_sets[i]&role_sets[j] for i in range(3) for j in range(i+1,3))
    assert set.union(*role_sets)==set(lookup)
    balanced=[];balance_rng=random.Random(0)
    for c in CLASSES:
        group=[r for r,label in upstream if label==c]
        balanced+=group+balance_rng.choices(group,k=187-len(group))
    balance_rng.shuffle(balanced)
    assert len(balanced)==748 and Counter(lookup[r] for r in balanced)==dict.fromkeys(CLASSES,187)
    for name,group in [('upstream_unique',upstream),('calibration98',calibration),('development122',dev)]:
        write(HERE/'collections'/name/'anno.txt',''.join(r+'\t'+c+'\n' for r,c in group))
    write(HERE/'collections/upstream_balance/anno.txt',''.join(r+'\t'+lookup[r]+'\n' for r in balanced))
    write(HERE/'mapping.json',{c:i for i,c in enumerate(CLASSES)})
    record_roles=[]
    for name,group in [('upstream390',upstream),('calibration98',calibration),('development122',dev)]:
        for r,c in group:record_roles.append(dict(record_id=r,true_class=c,role=name,patient_id='UNKNOWN',eye_id='UNKNOWN',visit_id='UNKNOWN'))
    with (HERE/'record_roles.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(record_roles[0]));w.writeheader();w.writerows(record_roles)
    counts=[]
    for c in CLASSES:counts.append(dict(class_name=c,original_fit488=sum(label==c for r,label in fit),upstream_unique=sum(label==c for r,label in upstream),calibration=sum(label==c for r,label in calibration),development=sum(label==c for r,label in dev),balanced_upstream_rows=187))
    with (HERE/'class_counts.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(counts[0]));w.writeheader();w.writerows(counts)
    split=dict(status='ONE_RECORD_SPLIT_FIXED_NOT_PATIENT_GROUPED',membership_seed=2026,calibration_fraction_of_previous_fit=.20,
               count_rounding='floor(class_n*0.20+0.5)',no_prediction_inputs=True,
               upstream_ids=[r for r,c in upstream],calibration_ids=[r for r,c in calibration],development_ids=[r for r,c in dev],
               original_fit_source_SHA256=hashes[str(inputs[0].relative_to(ROOT))],patient_independence='UNKNOWN')
    write(HERE/'split_locked.json',split)
    for stage in ['CFP','OCT','EI']:
        cfg=read(OLD/'configs'/f'{stage}.json')
        cfg['paths'].update(image_root='BIND_FROM_VERIFIED_SERVER_SETTINGS',collection_root=str(REMOTE/'collections'),mapping_path=str(REMOTE/'mapping.json'),output_root=str(REMOTE/'checkpoints'))
        tp=cfg['training_params'];tp.update(custom_pretrained=None,num_workers=8,inter_val=94)
        if stage=='EI':
            tp['model_params']['pretrained_configs']=[str(REMOTE/'configs'/f'{s}.json') for s in ['CFP','OCT']]
            tp['model_params']['pretrained_ckpts']=[str(REMOTE/'checkpoints'/s) for s in ['CFP','OCT']]
        write(HERE/'configs'/f'{stage}.json',cfg)
    total=sum(times['stage_seconds'][s] for s in ['CFP','OCT','EI'])
    p=dict(status='PREPARED_FIXED_PROTOCOL_NOT_LAUNCHED',objective='obtain honest calibration errors before choosing a correction mechanism',
        source_counts={'upstream390':390,'calibration98':98,'development122':122},split_seed=2026,training_seed=0,
        stage_order=['CFP','OCT','EI','frozen_calibration_export'],updates={'CFP':2940,'OCT':3234,'EI':1911},
        fixed_cap_rationale='reuse the most recent prospectively fixed single-chain update caps; not picked from new calibration or development results',
        optimizer={'name':'SGD','lr':.001,'momentum':.95,'weight_decay':.0001},
        batch_size=8,balanced_rows=748,inter_val=94,
        scheduler={'formula':'existing epoch-based CosineWithWarmup','warmup_steps':94,'total_steps':4700,'eta_min':1e-7},
        schedule_limit='same update caps, different epoch-equivalent progress versus old936-row chain; not a matched new-method effectiveness comparison',
        precision={'CFP':'FP32','OCT':'FP32','EI':'CUDA_BF16'},
        foundation_SHA256=chain['foundation_SHA256'],task_checkpoint_reuse=False,
        forbidden_old_task_sources=['all old610 checkpoints','current488 CFP/OCT/EI checkpoints','all MSRA/DeMo/old correction heads'],
        initialization='same external DINO pretrained weights only; new CFP/OCT stages train on upstream390; EI loads only those new stages',
        checkpoint_selection='fixed terminal; no calibration/development/Test-based selection',
        upstream_parameter_update_records='upstream390 only; every stage enforces the same allow list',
        upstream_statistics_fit_records='upstream390 only; no calibration-derived normalization or selection',
        frozen_export='calibration98 only, single and mean/instance scores from same new upstream; original heads and route unchanged',
        exported_fields=['full record ID','true class','sorted OCT paths','offsets/counts','per-image CLS','per-image scores','CFP scores','OCT mean scores','router weights','single/mean final logits'],
        diagnostic_only=True,train_new_module=False,MSRA=False,DeMo=False,
        development_use='unchanged membership, not used for this preparation or chain fitting/selection; no new forward planned in this stage',
        Test=False,patient_independence='UNKNOWN; record-level exploration only',
        dry_warning='12 upstream unique dry and3 calibration dry; no claim of stable dry-specific conclusions',
        future_gate='describe both beneficial and harmful branch disagreements; mere nonzero counts do not certify sufficient statistical support; no rule fitting in this run',
        zero_error_calibration_rule='if no relevant fusion errors or no required benefit/risk examples, stop correction-head development rather than manufacture errors',
        comparison_rule='if later adapting any mechanism, compare against the same newly trained upstream; no attribution using old101/122 as a different-model baseline',
        original_EI_detach_and_losses='unchanged',reference_GPU_hours=total/3600,new_GPU_hours='UNKNOWN',
        no_ratio_search=True,no_extra_seed=True,no_automatic_retry=True,no_automatic_followup=True,
        prelaunch_required=['independent runner must enforce390/98/122 roles','server checkpoint and code hashes','current GPU and disk availability','frozen-stage parameter/buffer hashes','same-source feature provenance'],
        training_runner_status='NOT_IMPLEMENTED_IN_THIS_PREPARATION',training_started=False)
    write(HERE/'protocol_locked.json',p)
    metadata={str(q.relative_to(HERE)):sha(q) for q in (HERE/'collections').rglob('anno.txt')}
    write(HERE/'preparation_audit.json',dict(input_SHA256=hashes,new_annotation_SHA256=metadata,role_intersections_zero=True,
        union_exact610=True,development122_members_and_annotations_unchanged=sha(HERE/'collections/development122/anno.txt')==sha(inputs[1]),
        calibration_not_selected_by_predictions=True,all_source_hashes_unchanged=all(sha(ROOT/rel)==h for rel,h in hashes.items()),
        models_constructed=0,optimizer_instances=0,parameter_updates=0,Test_access=False))
    report=f'''# 纠错校准用途与重建预算：准备完成

日期：2026-11-18。状态：成员、用途、配置与预算已固定；**未创建GPU任务，未开始重训**。

## 为什么准备这条链路

当前训练内均值缓存488/488正确，只有2条CFP优势、2条OCT优势，且原融合均处理正确；反复使用的开发集却有22条融合错误。新的目标是获得上游没有训练过的真实错误与分歧，先检查纠错监督是否存在，不直接增加模块。

## 一次性划分

沿用20%分层留出比例，在旧488拟合记录内部，用种子2026按真实类别作一次随机抽取；没有读取预测数组或按错误挑选成员。每类校准数按floor(0.20*n+0.5)确定，其余用于上游拟合。

|类别|上游唯一记录|校准记录|原开发记录|
|---|---:|---:|---:|
|no_amd|99|25|31|
|dry|12|3|4|
|PCV|92|23|29|
|wet|187|47|58|
|合计|390|98|122|

三组记录ID交集为0，合起来仍是原正式610条训练记录。原122开发成员与标注字节均保持一致；没有修改任何原始划分文件。新文件只在本独立目录。

身份映射仍UNKNOWN，这不是患者级划分。98条此前可能被旧模型训练或历史分析接触；这里只保证未来这条新上游不接触它们，不能称为研究者从未见过的独立评价集。

20%沿用既有留出习惯，不来自预测指标寻优，也不是样本量充分性证明。校准dry仅3条，只能作覆盖描述，不能据此确认疾病级稳定规律。若病例不足，不以平衡重复行冒充新增病例。

## 必须重建的部分

CFP任务适配、OCT任务适配、EI三个阶段都只使用390条记录，从同一外部DINO起点重建。不能继承任何在旧488/610记录上拟合的任务权重，然后把其中98条称为未见。原EI的INT、MoR、头、损失和detach设计均不改，不加入MSRA、DeMo或第三模块。

390条平衡为748行，每类187；种子0。保留已核实SGD配置：学习率0.001、momentum0.95、weight_decay0.0001，batch8。固定更新上限CFP2940、OCT3234、EI1911，共8085次；只保留固定终点，不根据校准或开发结果选点。不是训练一个新的纠错模块。

保持原按训练集长度定义调度的公式，新inter_val=94，warmup94步、余弦总4700步。与旧936行调度进度不同，因此此链用于监督来源构建，不冒称单因素性能消融。

上游完成后仅冻结导出98条校准记录的逐图特征、两路分数、原路由、单图与均值结果；不在本阶段拟合选择头，也不运行122或Test。先报告是否有有利/有害分歧及共同错误；没有覆盖就停止，不人为构造错误。

## 成本与执行门槛

最近同类三阶段实测合计{total/3600:.2f} GPU小时，RTX3090；这是参考，不是新390条训练的保证。新耗时、显存峰值、磁盘需求及租费UNKNOWN。

本轮只生成元数据、配置与审查协议。实际训练入口尚未实现/启动，须先落实390允许、98及122禁止列表，核对服务器资源和源码/权重哈希，以及各阶段冻结状态。不能直接用不带新用途隔离检查的旧Trainer。

未来若比较纠错方法，必须与同一新上游的原EI及固定参照比较，不能把新训练后的结果直接减去旧101/122归因模块收益。122仍为开发数据，Test不反馈调参；最终独立评价条件尚未解决。
'''
    write(HERE/'校准用途与固定预算说明.md',report)
    manifest=[q for q in HERE.rglob('*') if q.is_file() and '__pycache__' not in q.parts]
    with (HERE/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
        for q in manifest:f.write(sha(q)+'  '+str(q.relative_to(HERE))+'\n')
    print(json.dumps(dict(status='PREPARED_NOT_LAUNCHED',upstream=390,calibration=98,development=122,updates=8085,MSRA=False,training=False),ensure_ascii=False))

if __name__=='__main__':main()
