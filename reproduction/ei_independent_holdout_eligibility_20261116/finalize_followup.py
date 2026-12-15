"""Finalize newly authenticated provenance checks, preserving initial audit."""
from pathlib import Path
import json,csv,hashlib,time
H=Path(__file__).resolve().parent;R=H.parent;ROOT=R.parent
F=H/'verified_followup';F.mkdir(exist_ok=False);READS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rj(p):
    p=Path(p);READS[str(p)]=sha(p);return json.loads(p.read_text(encoding='utf-8-sig'))
def wj(name,d):
    with (F/name).open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
old=rj(H/'remote_receipt_metadata_verified.json');cur=rj(H/'remote_current_lineage_metadata_verified.json')
assert old['exit_code']==cur['exit_code']==0
assert [x['metadata']['run_id'] for x in old['receipts']]==[0,1,2]
assert all(x['exists'] and x['metadata']['state']=='completed' for x in old['receipts'])
remote_root='/root/autodl-tmp/ei_reproduction_20261017/code/'
comparisons=[]
for q in cur['items']:
    assert q['exists']
    rel=q['path'].removeprefix(remote_root);p=ROOT/rel
    if p.exists():
        h=sha(p);READS[str(p)]=h;assert h==q['SHA256'],rel
        comparisons.append(dict(path=str(p),local_SHA256=h,server_SHA256=q['SHA256'],exact=True))
assert len(comparisons)>=4
msra=next(x for x in cur['items'] if x['path'].endswith('A_MSRA/completed.json'))
assert msra['metadata']['checkpoint_sha256']=='6eed89ed3c8b8a1e3545c8bc075c0dedbc2c85a141620f6811e618af77ec5172'
assert msra['metadata']['iterations']==147 and msra['metadata']['no_test']
med=next(x for x in cur['items'] if x['phase']=='M2' and x['path'].endswith('/completed.json'))
assert med['metadata']['records']==79 and med['metadata']['no_Test']
history=rj(R/'remote_logs/data_integrity_remote.json')
historical_manifest_checks=[]
for split in ['train','val']:
    p=ROOT/f'datasplit/mmc-amd_{split}/anno.txt';h=sha(p);READS[str(p)]=h
    assert h==history['manifests'][split]['sha256']
    historical_manifest_checks.append(dict(split=split,path=str(p),SHA256=h,matches_historical_integrity_report=True))
agg=dict(source=str(R/'remote_logs/data_integrity_remote.json'),source_SHA256=READS[str(R/'remote_logs/data_integrity_remote.json')],
    historical_only_not_a_new_image_audit=True,
    relative_path_overlap_counts={k:v['count'] for k,v in history['relative_path_intersections'].items()},
    encoded_cross_split_duplicate_groups=len(history['encoded_sha256_cross_split_duplicates']),
    decoded_cross_split_duplicate_groups=len(history['decoded_rgb_sha256_cross_split_duplicates']),
    reliable_patient_independence=history['approximate_patient_identity']['patient_disjointness_verified'],
    current_nonTest_manifest_checks=historical_manifest_checks,current_Test_manifest_rehashed=False,Test_record_ids_or_labels_opened=False,
    no_filename_token_interpretation_as_patient_identity=True)
wj('historical_record_integrity_summary.json',agg)
with (F/'local_server_source_comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(comparisons[0]));w.writeheader();w.writerows(comparisons)
protocol=rj(H/'final_evaluation_protocol_draft.json')
protocol.update(status='FIXED_MODEL_COMPARISON_DESIGN_HISTORY_AUDITED_EXECUTION_NOT_STARTED',
    dataset_candidate='Existing formal MMC-AMD Test, previously evaluated on original EI runs0/1/2; never call never-evaluated',
    supported_claim='Potential fixed-method same-dataset record-level holdout comparison, with prior baseline exposure disclosed',
    unsupported_claims=['Never-evaluated confirmation set','Verified patient-independent evaluation','Completed generalization validation'],
    historic_source_audit='No positive evidence of current module Test-based development in the directly checked source lineage; not a proof about every historical manual decision',
    remaining_execution_gates=['Fixed frozen new-record evaluator for all8, no fit/threshold/normalization re-estimation on evaluation records',
      'Replay that evaluator on already available nonTest inputs before Test access',
      'If proceeding with this historical Test, document previous baseline exposure, check current split/record integrity and preserve all outputs',
      'Patient-overlap remains UNKNOWN unless trustworthy mapping supplied; do not silently upgrade to patient independence'],
    inference_executed=False,Test_data_access_this_audit=False,training_updates_this_audit=0)
wj('fixed_final_comparison_protocol.json',protocol)
report='''# 当前三模块最终评价准备：核查结论

## Material Passport

本地初审之后重新认证连接33346服务器，完成只读执行回执及当前源码哈希核查。本文件补充并优先于初审中“未完成在线核查”的状态；旧报告保留，不覆盖。没有运行模型、训练或新分类评价。

## 已经查清的事项

|问题|记录证据|判断|
|---|---|---|
|原EI是否测过正式Test|服务器fusion_test_run0、1、2.json均为completed；控制器在预测和评价结束后才写完成回执|确实测过，不能称从未触碰|
|当前MSRA的训练和选点依据|当前A_MSRA是147步固定终点，完成回执no_test=true；权重SHA与当前基线相同|直接运行记录未使用Test|
|第二模块使用哪些评价记录|真实接入完成回执records=79、no_Test=true；源码及协议哈希与本地一致|对应原开发验证集|
|第三模块及8组合使用哪些记录|实际输入、划分与已复核来源为训练池610中的488与122；协议和源码no_Test|没有在直接来源中发现Test选模或调参记录|
|历史数据是否完全重复跨集合|旧数据完整性报告记录train/val/Test路径交叉数全为0，编码与解码后完全重复组数均为0；当前train及val标注哈希仍匹配旧报告|支持历史图像记录级分离；本轮未重新读Test或哈希图像|
|是否患者级独立|缺少可靠图像—眼—患者映射，官方非Test分组资源仍未找到|UNKNOWN，不能用文件名代替患者身份|

## 应如何理解这些结果

**不能因为原EI曾在Test上测过，就一概认定Test无效。** 基线先前报告过测试成绩，与后续反复用测试反馈开发新模块，是两件事。在当前三模块的直接代码、协议和执行回执中，没有发现后者的正面证据；但有限的记录审查也不能证明所有历史人工决策从未受其影响。

因此，现有正式Test仍可作为进一步准备的最终固定方案比较对象，必须披露原EI的既往测试经历；不能将其描述为完全未触碰的全新确认集。没有必要仅为这一次核查立即换数据集或重训EI。患者级独立性不能因此自动通过。

**本轮查清的是评价资格和使用历史，不是已经测出三模块的独立成绩。** 当前8组内部122例表不能改名为Test结果；当前没有任何新Test指标。

## 下一步已经固定什么，还缺什么

8组模型与主方案M111保持锁定，不选更有利的组替换主方案；Macro-F1与Softmax mAP为核心，完整报告总体、逐类、纠错及新增错误。`fixed_final_comparison_protocol.json`保存检查点及源码来源，不允许利用评价标签重新拟合标准化、安全幅度、选择器或阈值。

下一执行步骤是准备**纯评价入口**：从固定权重和拟合集统计量处理新记录，并在现有非Test输入上复现当前8组输出。不能直接运行会训练小头的run_factorial.py来“测试”。该入口通过后，才能按披露过历史的固定协议执行一次正式Test比较。若未来查实测试反馈参与过新模块开发，则必须补充披露并降低确认性结论，必要时另建合格评价数据。

本轮没有新建训练任务，没有下载数据，没有读取Test标签、身份清单、图像、预测、特征或指标文件。读取的是执行完成回执和历史完整性报告的汇总字段，没有重算图像哈希。服务器保持开机。

## 结论

当前可以继续准备同一数据集上、固定方案的正式比较；**不能把它升级为已通过独立泛化验证，也不能声称已证明患者级独立**。接下来需要的是可复现的冻结评价入口，而不是新增模块、重训或继续扫描文件。
'''
with (F/'最终核查结论与下一步.md').open('x',encoding='utf-8') as f:f.write(report)
decision=dict(state='SOURCE_HISTORY_AUDIT_COMPLETE_EVALUATION_NOT_RUN',live_server_receipts_verified=True,
    original_EI_Test_runs_completed=[0,1,2],current_MSRA_endpoint_verified=147,
    direct_lineage_evidence_of_Test_based_module_selection='NOT_FOUND',absence_of_all_historical_Test_influence_proven=False,
    historical_Test_candidate='MAY_PROCEED_TO_FIXED_EVALUATOR_PREPARATION_WITH_DISCLOSURE',
    completely_never_evaluated_holdout='NOT_AVAILABLE_AS_CERTIFIED',patient_independence='UNKNOWN',
    model_forward_calls=0,training_updates=0,Test_label_image_prediction_feature_or_metric_files_read=0,
    next='Frozen label-free all8 evaluator; validate on existing nonTest sources before any final Test evaluation',
    no_automatic_training=True,server_left_on=True)
wj('final_decision.json',decision)
with (F/'source_SHA256.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['path','SHA256_before','SHA256_after','unchanged']);w.writeheader()
    for p,h in READS.items():assert sha(p)==h;w.writerow(dict(path=p,SHA256_before=h,SHA256_after=sha(p),unchanged=True))
with (F/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for p in sorted(H.rglob('*')):
        if p.is_file() and p!=F/'SHA256SUMS.txt' and 'ssh_metadata_session' not in p.parts:
            f.write(sha(p)+'  '+p.relative_to(H).as_posix()+'\n')
print(json.dumps(decision,indent=2))
