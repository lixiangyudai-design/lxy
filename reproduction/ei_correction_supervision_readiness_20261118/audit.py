"""Bounded source/coverage audit, no estimator fitting or model execution."""
from pathlib import Path
import json,hashlib,csv
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,value):
    with (H/name).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(name,rows):
    with (H/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
paths=[
 'reproduction/ei_module2_no_msra_precheck_20261118/verified_download/fit488_per_image_cache.npz',
 'reproduction/ei_no_msra_frozen_aggregation_20261116/heldout122_no_msra_ABC.npz',
 'reproduction/ei_module2_no_msra_precheck_20261118/verified_download/precheck.json',
 'reproduction/ei_no_msra_frozen_aggregation_20261116/completed.json',
 'reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified/protocol_locked.json',
 'reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified/split_locked.json',
 'reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified/run_disk_bounded_chain.py',
 'reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified/计算完成回执.json',
 'reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified/completion_verified.json',
 'reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified/resource_receipt.json',
 'reproduction/demo_classwise_fusion_feasibility_audit_20261023/prediction_source_audit.md',
 'reproduction/ei_training_excluded_recovery_plan_20261116/训练外留出最小方案.md']
hashes={rel:sha(R/rel) for rel in paths}
assert hashes[paths[0]]=='66ba978421f80015292059cf64eac0ea9e35fa10f109483fbacf3cd33d68dbee'
assert hashes[paths[1]]=='6f3d00f82684ba180bd16fe968cb7c75471ea575fe53e4d08e0c72489d91bfc0'
train=dict(np.load(R/paths[0],allow_pickle=False));dev=dict(np.load(R/paths[1],allow_pickle=False))
receipt=read(R/paths[2]);devreceipt=read(R/paths[3]);protocol=read(R/paths[4]);split=read(R/paths[5])
assert receipt['checkpoint_SHA256']==devreceipt['source_checkpoint_SHA256']=='93a863c3b4d59ebaa6beb396b95f4581d36cda57a53fe1c4301139139a6c18f5'
assert train['ids'].tolist()==split['fit_ids'] and dev['ids'].tolist()==split['holdout_ids']
assert not set(train['ids'])&set(dev['ids'])
assert protocol['unique_fit']==488 and protocol['upstream_excluded']==122
assert protocol['forbidden_old_task_initialization'] and protocol['checkpoint_selection'].startswith('Fixed terminal only')
names=['no_amd','dry_amd','pcv','wet_amd'];coverage=[];classes=[]
for name,z,cfp,octkey,fusion in [('fit488',train,'CFP','OCT','mean_fused'),('dev122',dev,'B_CFP','B_OCT','B_mean')]:
    y=z['labels'];fc=z[cfp].argmax(1)==y;oc=z[octkey].argmax(1)==y;correct=z[fusion].argmax(1)==y
    masks={'CFP_only_correct':fc&~oc,'OCT_only_correct':~fc&oc,'both_correct':fc&oc,'both_wrong':~fc&~oc}
    coverage.append(dict(split=name,N=len(y),CFP_correct=int(fc.sum()),OCT_correct=int(oc.sum()),fusion_correct=int(correct.sum()),fusion_wrong=int((~correct).sum()),**{k:int(v.sum()) for k,v in masks.items()},CFP_only_unrecovered=int((masks['CFP_only_correct']&~correct).sum()),prediction_provenance='TRAIN_IN_SAMPLE' if name=='fit488' else 'UPSTREAM_EXCLUDED_REUSED_DEVELOPMENT'))
    for c,label in enumerate(names):classes.append(dict(split=name,class_name=label,records=int((y==c).sum()),fusion_wrong=int(((y==c)&~correct).sum()),**{k:int((v&(y==c)).sum()) for k,v in masks.items()}))
table('训练与开发监督覆盖.csv',coverage);table('逐类监督覆盖.csv',classes)
runtime=read(R/paths[7]);end=read(R/paths[8]);time_rows=[]
for stage in ['CFP','OCT','EI']:
    seconds=runtime['stage_seconds'][stage]
    time_rows.append(dict(stage=stage,actual_seconds=seconds,actual_GPU_hours=seconds/3600,actual_updates=end['fixed_stage_updates'][stage],device='RTX3090',evidence=paths[7],new_run_estimate='UNKNOWN'))
table('已完成链路实测耗时.csv',time_rows)
total=sum(row['actual_seconds'] for row in time_rows)
save('audit_result.json',dict(status='BLOCKED_BY_SEPARATE_TRAINING_OUTSIDE_SUPERVISION',train_coverage=coverage[0],development_coverage=coverage[1],usable_in_sample_training_features=True,eligible_training_outside_correction_fit_cache='NOT_FOUND_IN_REVIEWED_LINEAGE',dev122_excluded_from_new_upstream_training=True,dev122_already_repeatedly_used=True,dev122_rule_fitting_allowed=False,whole_pipeline_OOF_available='NOT_ESTABLISHED',patient_independence='UNKNOWN',reference_GPU_hours_without_MSRA=total/3600,new_split_ratio='UNFIXED',new_training_time='UNKNOWN',automatic_training=False))
save('source_manifest.json',dict(input_SHA256=hashes,scope='known lineage and existing source audits; no recursive project/image scan',source_checkpoints='prior verified run receipts, no new server hash claimed'))
save('execution_log.json',dict(source_files_read=list(hashes),all_input_hashes_unchanged=all(sha(R/rel)==digest for rel,digest in hashes.items()),model_forward=0,optimizer_instances=0,parameter_updates=0,new_estimator_fits=0,Test_access=False,metadata_note='split_locked.scope describes the original historical small-head split; current new upstream exclusion is supported by the newer protocol, training-loader restrictions and execution receipts, not that stale prose field'))
report=f'''# 纠错机制监督资源与最低成本路径

日期：2026-11-18。只读核查完成，没有训练或新模型前向，没有访问Test。

## 当前结果

|同一无MSRA链路|训练内488条|上游排除的122条开发记录|
|---|---:|---:|
|CFP独自正确|{coverage[0]['CFP_only_correct']}|{coverage[1]['CFP_only_correct']}|
|OCT独自正确|{coverage[0]['OCT_only_correct']}|{coverage[1]['OCT_only_correct']}|
|两路均错|{coverage[0]['both_wrong']}|{coverage[1]['both_wrong']}|
|最终融合错误|{coverage[0]['fusion_wrong']}|{coverage[1]['fusion_wrong']}|
|CFP正确但融合未纠正|{coverage[0]['CFP_only_unrecovered']}|{coverage[1]['CFP_only_unrecovered']}|

训练内虽有2条CFP优势和2条OCT优势，原融合已将488条全部判对。不能把“没有最终融合错误”误写成“分支完全没有分歧”或“交叉熵没有梯度”。当前新聚合只能在这些上游见过、已正确的输入上优化置信度，其纠错监督覆盖与开发错误明显不同；这一点不能由换一个模块自动解决。

## 可用性判断

1. 当前488缓存同源且可训练普通聚合头，但不是OOF，也不能当作训练外可靠性证据。
2. 当前122条确实未进入这一条新上游的参数拟合，配套分支/逐图输出齐全；它是反复使用的开发集，不能同时用于拟合纠错规则与评价该规则。本轮没有改变它的用途。
3. 历史610上游预测不符合排除要求。两种后续S/M终点也都训练过488，给它们换名称或只重训小头不能使488成为全链路OOF。
4. 在已核查的已知来源链中，没有发现可以单独训练纠错选择机制、同时保留当前122作开发评价的合格训练外缓存。这个结论不声称扫描并证明所有磁盘资源都不存在。
5. split_locked.json的scope保留了原先“上游见过122”的历史文字；最新上游是沿用成员重新从外部预训练拟合。新排除证据来自后续protocol_locked、实际fit_balance读取、allowed/forbidden记录限制及完成回执。没有改写这份历史元数据，也没有只靠文件名认定排除。

## 最低成本可行安排，尚未执行

若仍要验证分支纠错机制，可从正式训练池内预留一个明确的**校准用途子集**，上游CFP、OCT和EI都不接触它：

- 先固定上游拟合集、校准集和开发评价的用途，再拟合任何参数。当前122继续只作开发评价，不用于学规则；新校准成员不能根据122的已知错误挑选。
- 只用上游拟合集，从同一个外部DINO预训练起点重建任务CFP、OCT和EI。已有任务适配/MoR/分类头/INT权重不能从包含校准记录的检查点继承；冻结不能清除这类接触。
- 不重建MSRA、DeMo或旧第三模块。产生校准记录上的真实训练外两分支/逐图预测后，先检查有利与有害分歧是否都存在，再决定是否能拟合选择机制。不能保证重训后一定有足够案例。
- 若拟合纠错器，只用校准用途数据；原EI、固定融合和候选纠错机制必须在同一条新上游上比较。不能直接与旧101/122相减来归因新模块，因为上游训练成员已变化。

本轮没有选择比例、成员、折数或新学习率，也没有创建训练任务。当前488只有15条dry，正式610只有19条唯一dry记录；划出校准后，两侧数量和疾病覆盖需先确认，重复采样不增加独立记录。患者级映射缺失，只能称记录级探索。

## 有真实日志支持的成本

最近同类488链路实测：CFP {time_rows[0]['actual_seconds']:.2f}秒，OCT {time_rows[1]['actual_seconds']:.2f}秒，EI {time_rows[2]['actual_seconds']:.2f}秒；合计{total:.2f}秒，约**{total/3600:.2f} GPU小时**，设备RTX3090，不含MSRA与未来校准输出提取。

这是已经完成的链路实测，不是新留出安排的承诺或上下界。新划分、预算、显存、存储、人工与租费UNKNOWN。若复用相同固定更新上限和设备，1.80小时只能作参考；不能把此前6秒的缓存小头试验当成重建成本。

## 决定

目前暂停选新模块。先有覆盖真实错误、来源清楚的校准监督，再决定针对9条互补证据遗漏还是针对两路共同错误。若校准数据没有足够的互补/有害分歧，或缺少可独立评价的安排，应停止可靠性选择方向，而不是提高模型复杂度。

该方案只改善研究证据条件，不保证分类提升；反复使用的开发集和患者独立性仍限制论文结论。现有Test不用于反向选校准规则或模块。
'''
with (H/'纠错监督资源与最低成本路径.md').open('x',encoding='utf-8') as f:f.write(report)
files=[q for q in H.iterdir() if q.is_file()]
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for q in files:f.write(sha(q)+'  '+str(q)+'\n')
print(json.dumps(dict(coverage=coverage,reference_GPU_hours=total/3600,new_training=False),ensure_ascii=False))
