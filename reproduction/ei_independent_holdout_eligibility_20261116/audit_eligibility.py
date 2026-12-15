"""Bounded provenance/eligibility audit. Never open Test data or run models."""
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone,timedelta
import csv,json,hashlib,time,sys
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent;R=H.parent;ROOT=R.parent
START=time.perf_counter();READS={};CHECKS=[]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    p=Path(p).resolve()
    assert 'mmc-amd_test' not in p.parts and 'ImageData' not in p.parts
    assert not any(t in p.name.lower() for t in ['test_predictions','test_metrics','test_labels','test_features'])
    READS[str(p)]=sha(p);return p.read_text(encoding='utf-8-sig')
def rj(p):return json.loads(read(p))
def wj(name,x):
    with (H/name).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(name,rr):
    assert rr
    with (H/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def wm(name,s):
    with (H/name).open('x',encoding='utf-8') as f:f.write(s)
def anno(p):
    records={};counts=Counter();lines=read(p).splitlines()
    for line in lines:
        if not line.strip():continue
        if '\t' in line:rid,y=line.rsplit('\t',1)
        else:rid,y=line.rsplit('\\t',1)
        if rid in records:assert records[rid]==y
        records[rid]=y;counts[y]+=1
    return records,counts,len(lines)

train,balanced,nrows=anno(ROOT/'datasplit/mmc-amd_train_balance/anno.txt')
val,vc,vrows=anno(ROOT/'datasplit/mmc-amd_val/anno.txt')
assert len(train)==610 and len(val)==79 and not (train.keys()&val.keys())
assert Counter(train.values())==Counter(no_amd=155,dry_amd=19,pcv=144,wet_amd=292)
split=rj(R/'trust4conflict_prior_anchor_repair_20261114/split_locked.json')
fit=set(split['fit_ids']);internal=set(split['holdout_ids'])
assert len(fit)==488 and len(internal)==122 and not fit&internal and fit|internal==train.keys()
past=rj(R/'official_splitAP_identity_metadata_audit_20261023/mapping_coverage_summary.json')
review=rj(R/'ei_current_three_module_factorial_batchfixed_20261116/final_review/independent_review.json')
assert review['upstream_internal_records_previously_used_in_EI_and_MSRA_training'] is True
receiptpath=R/'remote_logs/fusion_test_run0.json'
receipt=rj(receiptpath)
assert set(receipt)<=set(['state','run_id','config','official_probability_and_rounding_protocol'])
assert receipt['state']=='completed' and receipt['run_id']==0
repro=read(ROOT/'reproduce.py');script=read(R/'run_server_seeds12.sh');trainer=read(ROOT/'trainer.py')
assert 'evaluate_main(train,val,cfg,test,args.run_id)' in repro
assert "save_json(marker,{'state':'completed'" in repro
oldusage=dict(local_saved_completion_receipt=dict(path=str(receiptpath),SHA256=READS[str(receiptpath.resolve())],metadata=receipt),
    interpretation='Historical original-EI run0 Test evaluation completed according to the preserved receipt and controller write-after-evaluate logic.',
    source_code_only_seeds12='run_server_seeds12.sh invokes Test after each seed; script text alone is not direct per-run completion evidence.',
    run1_run2_direct_receipts='NOT_VERIFIED_LIVE_THIS_TURN',
    whether_Test_results_used_for_module_selection='UNKNOWN; user requested record-based verification, did not attest non-use',
    accessing_Test_results_once_is_not_itself_proof_of_training_leakage=True,
    old_Test_cannot_be_called_never_evaluated=True)
wj('historical_Test_usage_evidence.json',oldusage)

lineage=[
 ('EI','reproduce.py','model training uses TRAIN, model selection uses VAL; early Test execution exists separately'),
 ('EI','trainer.py','training loader and validation loader are separate; validation selects checkpoint'),
 ('M1','reproduction/msra_scale_condition_control_20261031/protocol.json','fixed147 training and single/mean validation'),
 ('M1','reproduction/msra_scale_condition_control_20261031/run_trial.py','TRAIN balanced loader, VAL79 evaluation, no_test completion field'),
 ('M1','reproduction/msra_scale_condition_control_20261031/final_completion_status.json','historical completion record, not a new execution'),
 ('M2','reproduction/ei_oct_centered_median_live_verify_20261104/protocol.json','79-record frozen-forward integration; no_Test true'),
 ('M2','reproduction/ei_oct_centered_median_live_verify_20261104/probe.py','actual integration entry, no new execution'),
 ('M3-anchor','reproduction/route_decision_protected_control_stable_run_20261114/route_residual.py','score/route-only isolated residual'),
 ('M3-anchor','reproduction/route_guard_evidence_audit_20261114/train_only_scale_receipt.json','fixed fit-only safe amplitude'),
 ('M3-candidate','reproduction/route_score_cls_matched_preparation_20261115/protocol.json','fixed TRAIN-source score and CLS preparation'),
 ('M3-candidate','reproduction/route_score_cls_matched_preparation_20261115/audit_and_prepare.py','preparation code with fit-only statistics'),
 ('M3-selector','reproduction/route_l2d_candidate_conditioned_preparation_20261115/matched_protocol.json','matched preference construction'),
 ('M3-selector','reproduction/route_l2d_candidate_conditioned_screen_20261115/execution_protocol.json','fit488, internal122; no_DEV79 and no_Test'),
 ('M3-selector','reproduction/route_l2d_candidate_conditioned_screen_20261115/run_fixed_two_v2.py','actual frozen-candidate small-head fitting'),
 ('eight-arm','reproduction/ei_current_three_module_factorial_batchfixed_20261116/protocol.json','current8 fixed protocol, not new fitting'),
 ('eight-arm','reproduction/ei_current_three_module_factorial_batchfixed_20261116/run_factorial.py','fit-only optimization followed by fit/internal evaluation'),
 ('eight-arm','reproduction/ei_current_three_module_factorial_batchfixed_20261116/completed.json','671 historical new updates, this audit does not update anything'),
]
lineage_rows=[];snippets=[]
needles=['mmc-amd_train','mmc-amd_val','fit_indices','holdout_indices','fit488','internal122','no_Test','no_test','no_DEV79',
         'val_collection','train_collection','evaluate_main(train,val,cfg,test','save_json(marker',"metric > self.metric",'COLLECTIONS=']
for phase,rel,meaning in lineage:
    p=ROOT/rel
    if not p.is_file():
        lineage_rows.append(dict(phase=phase,path=str(p),exists=False,SHA256='UNKNOWN',role=meaning));continue
    txt=read(p);lineage_rows.append(dict(phase=phase,path=str(p),exists=True,SHA256=READS[str(p.resolve())],role=meaning))
    for i,line in enumerate(txt.splitlines(),1):
        if any(n in line for n in needles):snippets.append(dict(phase=phase,path=str(p),line=i,source_excerpt=line.strip()))
wc('current_pipeline_source_lineage.csv',lineage_rows);wc('source_line_evidence.csv',snippets)

# One-level metadata names only, bounded to these exact current-lineage directories.
presence=[]
for phase,rel,meaning in lineage:
    p=(ROOT/rel).parent
    if p==ROOT or p.name=='reproduction' or not p.is_dir():continue
    if any(x['directory']==str(p) for x in presence):continue
    names=[q.name for q in p.iterdir() if q.is_file() and 'test' in q.name.lower()]
    presence.append(dict(directory=str(p),Test_named_metadata_files=json.dumps(names),scope='direct file names only, no recursion or file-content access'))
wc('bounded_Test_named_file_presence.csv',presence)

locations=[]
for row in csv.DictReader(read(R/'official_splitAP_identity_metadata_audit_20261023/checked_locations.csv').splitlines()):
    if row['kind'].startswith('official_expected_'):
        p=Path(row['path']);locations.append(dict(path=str(p),exists=p.is_dir(),action='directory stat only; contents not opened'))
wj('official_nonTest_resource_presence.json',locations)
snapshot=rj(R/'ei_current_three_module_factorial_batchfixed_20261116/canonical_M111/copy_manifest.json')
modelpins={}
for name,q in snapshot.items():
    if name.endswith('.pt'):
        assert sha(q['source'])==q['SHA256'];READS[q['source']]=q['SHA256'];modelpins[name]=q
all8=rj(R/'ei_current_three_module_factorial_batchfixed_20261116/protocol.json')
for arm in ['M001','M101','M011']:
    for stage in ['anchor','RAW','selector']:
        p=R/f'ei_current_three_module_factorial_batchfixed_20261116/readouts/{arm}/{stage}/terminal.pt'
        modelpins[f'{arm}/{stage}']=dict(path=str(p),SHA256=sha(p));READS[str(p)]=sha(p)

inventory=[
 dict(resource='formal TRAIN unique records',records=610,parameter_training='EI, task MoR, MSRA; subset also M3',development_use='YES',eligible_as_new_independent_set='NO',patient_independence='UNKNOWN'),
 dict(resource='M3 fit488',records=488,parameter_training='YES upstream and M3',development_use='YES',eligible_as_new_independent_set='NO',patient_independence='UNKNOWN'),
 dict(resource='M3 internal122',records=122,parameter_training='YES upstream; NO this M3 fit',development_use='YES repeatedly',eligible_as_new_independent_set='NO complete-chain independence',patient_independence='UNKNOWN'),
 dict(resource='formal VAL79',records=79,parameter_training='No gradient training documented',development_use='YES selection and repeated error-driven development',eligible_as_new_independent_set='NO fresh confirmation; development evaluation only',patient_independence='UNKNOWN'),
 dict(resource='historical formal Test',records='NOT_READ',parameter_training='Not included by documented training calls; actual record overlap not rechecked',development_use='Original EI test completed; later selection use UNKNOWN',eligible_as_new_independent_set='NO never-evaluated claim; existing-test comparison eligibility CONDITIONAL',patient_independence='UNKNOWN'),
]
wc('evaluation_data_eligibility.csv',inventory)
protocol=dict(status='CANDIDATE_AND_METRICS_LOCKED_DATA_GATE_PENDING_NOT_RUN',created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
 purpose='Same-task frozen-final-method held-out comparison, only if prior-use and data-eligibility gates resolved',
 candidates={f'M{a}{b}{c}':dict(M1=bool(a),M2=bool(b),M3=bool(c)) for a in [0,1] for b in [0,1] for c in [0,1]},
 candidate_definition=all8['M3_recipe'],model_pins=modelpins,base_and_MSRA_pins=all8['source_SHA256'],
 principal_contrasts=['M111 versus M110','M111 versus M000'],all_ablation_results_must_be_reported=True,
 primary_metrics=['Macro-F1','mAP using Softmax probabilities'],auxiliary_metrics=['mAUC','mS2','Macro Precision','Macro Recall','Accuracy','correct count','four-class AP/AUC/P/R/F1','confusion matrix'],
 paired_outputs=['corrections','new errors','dry_to_wet','PCV_to_wet'],class_order=['no_amd','dry_amd','pcv','wet_amd'],
 normalization='Apply Softmax once to fused logits; no fitting/calibration/threshold selection on evaluation labels',
 no_new_model_selection=True,no_new_seeds=True,no_refitting_heads_on_evaluation=True,no_resuming_run_factorial_as_an_evaluator=True,
 dataset='UNRESOLVED',evaluation_record_count='UNKNOWN',patient_mapping='UNKNOWN',
 missing_gates=['resolve previous formal-Test selection/development use from evidence; baseline-only Test exposure does not by itself imply invalid evaluation',
 'if using historical Test, transparently label it previously evaluated on original EI; never claim completely untouched',
 'fix any final statistical analysis and record-exclusion rules before opening evaluation labels',
 'confirm all8 frozen readouts have label-free new-record interfaces and retain fit-only transforms; validate on existing train/val only',
 'perform record-overlap check only after an evaluation dataset is explicitly settled; patient-overlap requires trustworthy mapping'],
 Test_data_access_this_audit=False,forward_calls_this_audit=0,training_updates_this_audit=0,
 independent_generalization_verified=False,no_auto_experiment=True)
wj('final_evaluation_protocol_draft.json',protocol)
report='''# 同一数据集独立留出资格核查

## Material Passport

类型：数据来源与评价资格审计。状态：本地来源核查完成；全新独立留出资格未通过；未运行最终评价。范围：已知正式train/val标注、当前三模块直接源码及协议、旧执行完成回执、指定官方非Test资源的路径存在性。不读取Test标注、图像、身份清单、预测、特征或指标文件；不运行模型或训练。

## 结论

已核实：610条唯一训练记录和79条验证记录的完整路径组不重叠。488与122为610的分割，不是另收集的独立病例。上游EI与MSRA已使用全部610，内部122不能当作完整链路训练外评价。原79例是反复用于选模和开发的验证集。

**历史正式Test并非从未评价。** 本地保存的远端`remote_logs/fusion_test_run0.json`明确为completed、run_id=0，指向原EI融合配置。`reproduce.py::test_once`先执行predict_main及evaluate_main，完成后才写该回执。它证明历史原EI测试阶段曾完成，不需要打开任何Test预测或指标来确认。

`run_server_seeds12.sh`含每个seed训练后调用Test的代码，但单有脚本不等于已实际执行。当前会话的只读远端元数据查询返回SSH session not active，因此run1/2本轮不作在线完成核验，也不声称当前服务器端核查通过。

**“测过原EI”不等于“以Test开发新模块”，也不自动等于训练泄漏或该测试集彻底不可用。** 当前M1的run_trial使用正式train_balance训练、val进行单图与均值评价；M2真实接入协议为79条且no_Test；M3当前来源协议为fit488/internal122并明确no_Test；此次8组合也只评价fit/internal。在本次所查的直接来源和执行记录中，没有发现新增模块依据正式Test成绩训练、选模或调整的正面证据。但这不是对所有历史人工决策的完整证明，用户也未作未使用Test的确认。

因此分开结论：

1. 将旧Test称为“从未评价、完全未触碰的全新确认集”：不成立。
2. 将旧Test用于当前已锁定模型的透明最终比较：仍需补齐后续用途记录；不能仅因原EI曾测过就直接否决。
3. 当前能否声称已经完成独立评价：不能，本轮没有打开Test数据、生成预测或计算新指标。
4. 当前能否证明患者级独立：不能。官方train/val身份资源的已知位置仍未找到，可靠患者映射仍缺失；这不证明存在泄漏，也不证明不存在。

## 目前可以固定的内容

8组模型与当前M111检查点不更换；M2关闭同时关闭多图均值和中位数修正；M3关闭去除完整锚点、候选和动作选择路径。主要指标固定Macro-F1与Softmax mAP，其余总体、逐类和逐样本收益损害全部报告。不能根据最终数据更换检查点、重新拟合标准化或安全缩放、修改阈值、追加种子，或在低分后另选一个组作为主方案。

已生成`final_evaluation_protocol_draft.json`，状态是数据资格待解决，**不是可直接运行的Test评价任务**。原`run_factorial.py`会拟合小头，不能直接把其数据改为Test当作评价脚本。新记录入口尚需在已有非Test样本上核实使用已冻结的变换及端点，不能拿测试标签调接口或选规则。

## 最小后续路径

- 如果来源记录能支持后续开发只使用79和122，没有以正式Test反馈选择新模块，则可以考虑锁定协议后统一比较8组，并披露原EI曾在该Test上报告过结果；不再称其为完全未触碰。
- 如果查实Test也参与反复开发，则不能把同一批Test改名当新独立证据，应另有合格同任务留出数据。现有610重新切分后继续用旧权重不合格；若重建留出模型，所有见过该留出记录的任务拟合上游组件需排除它们重训，且这属于回顾性重新设计，不能抹去既往开发史。
- 如果历史用途无法确定，结果必须标注来源限制。可继续做开发集分析，但不能将不确定性写成已通过独立泛化验证。

不需要现在就下载新数据集或重训八套模型，也不需要为了消融改变目前的固定模型。先解决已有Test后续使用记录和最终入口两项问题。本轮未发现新的、可立即认证为完全封存的同任务评价资源；此结论限于指定位置与直接来源，不是对整台电脑的全盘搜索结论。

## 文件与状态

逐项来源见`current_pipeline_source_lineage.csv`、真实代码行见`source_line_evidence.csv`、数据资格见`evaluation_data_eligibility.csv`、历史执行证据见`historical_Test_usage_evidence.json`。模型文件仅哈希，不反序列化；图像未读取；旧文件未改；新统计结果为NOT_RUN，不生成空指标表。
'''
wm('独立留出资格核查报告.md',report)
wj('execution_log.json',dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(),mode='bounded local provenance audit',
    files_read=list(READS),server_attempt=dict(command='0033_independent_holdout_receipt_audit.json',state='FAILED_SSH_SESSION_NOT_ACTIVE',new_authentication_not_requested=True),
    user_history_confirmation='UNCERTAIN_REQUESTED_RECORD_VERIFICATION',
    not_run=['Test labels/images/identity/predictions/features/metric files','new model forward','optimizer/backward/training','new classification metrics','full-project or image scans','new download'],
    stop_reason='Fresh never-evaluated data not certified; later Test-based selection use remains unresolved in bounded records; final new-record evaluator not yet verified',
    elapsed_seconds=time.perf_counter()-START))
for p,h in READS.items():assert sha(p)==h,p
wc('source_SHA256.csv',[dict(path=p,SHA256_before=h,SHA256_after=sha(p),unchanged=True) for p,h in READS.items()])
wj('completion_status.json',dict(state='LOCAL_PROVENANCE_AUDIT_COMPLETE_FINAL_EVALUATION_NOT_RUN',
    historical_original_EI_Test_completed=True,new_modules_Test_based_development='NO_POSITIVE_EVIDENCE_IN_BOUNDED_LINEAGE; NOT_PROVEN_ABSENT',
    never_evaluated_holdout_available='NOT_CERTIFIED',historical_Test_final_comparison_eligibility='CONDITIONAL_NOT_AUTOMATICALLY_REJECTED',
    patient_independence='UNKNOWN',Test_data_reads=0,model_forward_calls=0,training_updates=0,new_metrics='NOT_RUN',server_live_verification='FAILED_SESSION_INACTIVE'))
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for p in sorted(H.iterdir()):
        if p.is_file() and p.name!='SHA256SUMS.txt':f.write(sha(p)+'  '+p.name+'\n')
print(json.dumps(dict(state='COMPLETE_BOUNDED_AUDIT',train_unique=len(train),validation_unique=len(val),historical_Test_run0='COMPLETED_RECEIPT',later_selection_use='UNKNOWN',Test_data_read=False,new_metrics=False,files_read=len(READS)),indent=2))
