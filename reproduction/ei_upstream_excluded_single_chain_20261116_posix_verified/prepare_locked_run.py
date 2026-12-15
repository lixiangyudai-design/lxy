"""Prepare one fixed-budget upstream-excluded diagnostic. No model invocation."""
from pathlib import Path, PurePosixPath
import hashlib, json, csv, random, ast
from collections import Counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REMOTE_ROOT=PurePosixPath('/root/autodl-tmp/ei_reproduction_20261017/code')
REMOTE=REMOTE_ROOT/'reproduction'/HERE.name

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:
        if isinstance(x,(dict,list)):json.dump(x,f,ensure_ascii=False,indent=2)
        else:f.write(x)
def annotations(p):
    rows=[]
    for line in p.read_text(encoding='utf-8-sig').splitlines():
        sep='\t' if '\t' in line else '\\t'
        rows.append(line.rsplit(sep,1))
    return rows

def main():
    split_path=ROOT/'reproduction/trust4conflict_prior_anchor_repair_20261114/split_locked.json'
    split=json.loads(split_path.read_text(encoding='utf-8'))
    official=annotations(ROOT/'datasplit/mmc-amd_train/anno.txt'); lookup=dict(official)
    fit=split['fit_ids'];hold=split['holdout_ids'];classes=['no_amd','dry_amd','pcv','wet_amd']
    assert len(official)==len(lookup)==610 and len(fit)==488 and len(hold)==122
    assert len(set(fit))==488 and len(set(hold))==122 and not(set(fit)&set(hold))
    assert set(fit+hold)==set(lookup)
    counts=Counter(lookup[i] for i in fit);groups=[[i for i in fit if lookup[i]==c] for c in classes]
    rng=random.Random(0); balanced=[]
    for group in groups:
        # Every unique fit record appears before deterministic replacement sampling.
        balanced+=group+rng.choices(group,k=234-len(group))
    rng.shuffle(balanced)
    assert Counter(lookup[i] for i in balanced)==dict.fromkeys(classes,234)
    collections={'fit_unique':fit,'fit_balance':balanced,'heldout122':hold}
    for name,ids in collections.items():
        write(HERE/'collections'/name/'anno.txt',''.join(i+'\t'+lookup[i]+'\n' for i in ids))
    mapping={c:i for i,c in enumerate(classes)}
    write(HERE/'mapping.json',mapping)
    write(HERE/'split_locked.json',split)
    templates={}
    for stage,name in [('CFP','mmc_dinov2_b_modal0_sgd_mor3_448.json'),('OCT','mmc_dinov2_b_modal1_sgd_mor3_448.json'),('EI','mmc_dinov2_b_ei_modal01_all_sgd_ft_448.json')]:
        src=ROOT/'runtime_configs'/name
        templates[stage]=dict(source=str(src),SHA256=digest(src))
        cfg=json.loads(src.read_text(encoding='utf-8-sig'))
        # image_root is bound by runtime server metadata before construction.
        cfg['paths'].update(image_root='BIND_FROM_VERIFIED_SERVER_SETTINGS',collection_root=str(REMOTE/'collections'),
            mapping_path=str(REMOTE/'mapping.json'),output_root=str(REMOTE/'checkpoints'))
        tp=cfg['training_params'];tp['dinov2_b_ckpt']=str(REMOTE_ROOT/'weights/dinov2_vitb14_reg4_pretrain.pth')
        tp['custom_pretrained']=None;tp['num_workers']=8;tp['inter_val']=118
        if stage=='EI':
            tp['model_params']['pretrained_configs']=[str(REMOTE/'configs'/f'{s}.json') for s in ['CFP','OCT']]
            tp['model_params']['pretrained_ckpts']=[str(REMOTE/'checkpoints'/s) for s in ['CFP','OCT']]
        write(HERE/'configs'/f'{stage}.json',cfg)
    # Only bounded code packages and directly used helper files are hashed.
    code_paths=list((ROOT/'nets').rglob('*.py'))+list((ROOT/'data').glob('*.py'))
    code_paths += [ROOT/'reproduction/smsa_patch_adapter.py',ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py',
        ROOT/'reproduction/ei_dsmil_patch_interface_20261108/integration_helpers.py',
        ROOT/'reproduction/ei_dsmil_patch_interface_20261108/median_readout.py']
    pins={str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in sorted(set(code_paths))}
    foundation=ROOT/'weights/dinov2_vitb14_reg4_pretrain.pth'
    foundation_hash=digest(foundation)
    assert foundation_hash=='73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71'
    protocol=dict(status='LOCKED_BEFORE_NEW_TRAINING',seed=0,stage_order=['CFP','OCT','EI','MSRA','export'],
        updates={'CFP':2940,'OCT':3234,'EI':1911,'MSRA':147},precision={'CFP':'fp32','OCT':'fp32','EI':'bf16','MSRA':'bf16'},
        stage_budget_rationale='Historical terminal update counts adopted prospectively as single fixed caps; no early stopping or extension',
        checkpoint_selection='Fixed terminal only; best_model.pkl is a builder-required compatibility filename, never validation-selected',
        scheduler=dict(policy='Original epoch-based formula on936 rows',inter_val=118,warmup_steps=118,total_steps=5900,
            total_epochs=50,warmup_epochs=1,eta_min=1e-7),
        optimizer=dict(name='SGD',lr=.001,momentum=.95,weight_decay=.0001),
        batch_size=8,balanced_fit_rows=936,unique_fit=488,upstream_excluded=122,
        fit_counts=[counts[c] for c in classes],heldout_counts=[sum(lookup[i]==c for i in hold) for c in classes],
        class_order=classes,split_SHA256=digest(split_path),class_balance_seed=0,
        balancing='Retain every fit unique record; append seeded replacement draws to234 per class, then seeded shuffle',
        foundation_SHA256=foundation_hash,code_SHA256=pins,config_templates=templates,
        forbidden_old_task_initialization=True,development79_not_read_or_selected=True,Test_not_read=True,
        no_M3_training=True,no_new_split=True,no_search=True,no_automatic_retry=True,
        train_input='Original random single CFP/OCT per training record, original augmentations and losses',
        diagnostic_input='Sorted first stage1 OCT; all stage2 OCT CLS mean; fixed centered-median diagnostic only',
        diagnostic_conditions=['new_EI_single','new_EI_MSRA_single','new_EI_MSRA_mean','new_EI_MSRA_median'],
        primary_diagnostic='new_EI_MSRA_mean',
        old_M3_not_loaded='Old CLS-dependent fitted heads are incompatible with new upstream provenance; no pretend reuse',
        evaluation_scope='Historically reused record-level development diagnostic; not patient-independent or fresh final evaluation',
        stop_rules=['source/hash/ID mismatch','nonfinite loss/gradient','frozen parameter or buffer mutation','unexpected missing MSRA gradients',
            'after fixed budgets and one heldout export:stop; no M3 fitting or Test execution'],
        dry_coverage_warning='Only4 heldout dry records; do not infer absence of learning opportunity from a tiny cohort or fabricate preference pairs',
        hardware_gate='Verified idle RTX3090/24GiB-class device; new training peak UNKNOWN; no other compute process',
        historical_GPU_hour_reference=1.5786914969842298)
    payload={str(p.relative_to(HERE)).replace('\\','/'):digest(p) for p in sorted(HERE.rglob('*')) if p.is_file() and (p.parent.name in ['configs','fit_unique','fit_balance','heldout122'] or p.name in ['mapping.json','split_locked.json'])}
    protocol['payload_SHA256']=payload
    write(HERE/'protocol_locked.json',protocol)
    write(HERE/'训练协议与执行边界.md',f'''# 固定预算训练外诊断协议

这是一次记录级补救诊断，不是新模型或独立验证。沿用488/122成员，从原始外部DINO起点重建任务链；不复用任何全610任务权重、旧CLS缓存或旧第三模块。

## 已固定
CFP2940、OCT3234、EI1911、MSRA147次更新，随机种子0，batch8，SGD lr0.001、momentum0.95、weight_decay0.0001。前三个预算由历史完整运行的结束步数转换为本轮预先固定上限，不代表已证明最优。只用终点，不早停，不额外选点或延长。

488条唯一记录按既有类别平衡原则重建936行，234行每类，包含所有唯一记录。原调度公式得到inter_val118、warmup118步、cosine总5900步；没有声称与旧1168行的每步学习率完全相同。MSRA沿用同一调度定义，预算147次。CFP/OCT FP32，EI/MSRA BF16，原损失与detach保留。

## 数据职责
488参与参数学习；122不参与任何训练和选模。79例开发集本轮也不读、不选点。正式Test本轮禁止访问。122在所有上游完成后仅冻结前向一次导出，各条件统一评价；它已用于过去开发，因此不叫新的独立泛化。若将来在122上拟合M3，必须另设该头的评价安排。

## 本轮终点
固定比较新EI单图、新EI+MSRA单图、新MSRA均值及固定中位数修正；重点统计两分支正确性、分歧、可纠错空间和新增错误。旧M3在旧特征坐标上拟合，不能冒称在新上游上已经合法适配，本轮不加载、不训练它。最多一条链路，无新折、搜索或自动续训。

## 来源与保护
原始外部权重SHA256={foundation_hash}。新模型只写本独立目录。原源码、标注和历史权重不覆盖。原EI中冻结部分和MSRA阶段全部非适配器参数及缓冲区前后哈希核对；所有训练ID须属于488。任何异常保留日志并停止。

本协议与配置已固定；服务器资源与源码哈希仍须通过运行前门槛。历史约1.58 GPU小时仅作参考，不是新耗时保证。患者映射仍UNKNOWN，留出只有4条dry，不能把单次成功或失败写成稳定泛化结论。
''')
    print(json.dumps(dict(state='PROTOCOL_LOCKED',fit=488,holdout=122,rows=936,code_files=len(pins),foundation_SHA256=foundation_hash),ensure_ascii=False))

if __name__=='__main__':main()
