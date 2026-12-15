"""Read-only source inventory and fixed validation design, no torch/array import."""
from pathlib import Path
import json,csv,hashlib,datetime
H=Path(__file__).resolve().parent;R=H.parent;ROOT=R.parent;READS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p):p=Path(p);READS[str(p)]=sha(p);return p
def read(p):return json.loads(track(p).read_text(encoding='utf-8-sig'))
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
def text(n,x):
 with (H/n).open('x',encoding='utf-8') as f:f.write(x)
def table(n,rows):
 assert rows
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
server=read(H/'server_inventory.json');receipts=read(H/'training_source_receipts.json')
identity=read(R/'official_splitAP_identity_metadata_audit_20261023/mapping_coverage_summary.json')
current=read(R/'ei_oct_centered_median_live_verify_20261104/input_manifest.json')
live=read(R/'ei_oct_centered_median_live_verify_20261104/verified_download/completed.json')
oldprotocol=read(R/'msra_scale_condition_control_20261031/verified_download/protocol.json')
cost=read(R/'msra_scale_condition_control_20261031/verified_download/completion_status.json')
methods=read(R/'ei_median_method_difference_audit_20261105/fixed_protocol.json')
oldcheck=read(R/'ei_median_method_difference_audit_20261105/独立复核与三级串行自审.json')
metadata=read(R/'demo_patient_independence_followup_20261023/final_conclusion.json')
for p in [ROOT/'reproduce.py',ROOT/'nets/models.py',R/'run_server_seeds12.sh',R/'demo_classwise_fusion_minimum_cost_20261023/full_pipeline_dependency_audit.md',R/'ei_median_method_difference_audit_20261105/文献差异核查.md',ROOT/'configs_mul/mmc_dinov2_b_ei_modal01_all_sgd_ft_448.json',R/'ei_oct_centered_median_live_verify_20261104/integration_helpers.py']:track(p)
assert oldcheck['status']=='PASS' and server['state']=='completed'
assert oldprotocol['seed']==0 and oldprotocol['updates_per_arm']==147 and oldprotocol['no_checkpoint_selection_for_primary']
ei=[x for x in server['checkpoints'] if x['model']=='EI'];assert len(ei)==3 and all(x['exists'] for x in ei)
assert len(set(x['sha256'] for x in ei))==3
assert ei[0]['sha256']=='0db171833280a5241d9c808f9bc950975d52034e9914e500312d4c0aa7ee4b63'
assert all(x['exists'] and x['metadata']['state']=='completed' and x['metadata']['seed'] in [0,1,2] for x in receipts)
receiptmap={(x['metadata']['stage'],x['metadata']['seed']):x for x in receipts}
for x in ei:assert receiptmap['fusion',x['run_label']]['metadata']['checkpoint']==x['path']
for rel in ['datasplit/mmc-amd_train_balance/anno.txt','datasplit/mmc-amd_val/anno.txt']:
 local=track(ROOT/rel);remote='/root/autodl-tmp/ei_reproduction_20261017/code/'+rel
 assert READS[str(local)]==current[remote]
ckrows=[]
for x in server['checkpoints']:
 seed=x['run_label'];kind=x['model'];base=kind=='EI';full=kind in ['current_MSRA_adapter','historical_full_MSRA_seed0']
 ckrows.append(dict(model=kind,seed=seed,path=x['path'],exists=x['exists'],bytes=x.get('bytes',''),sha256=x.get('sha256','NOT_HASHED_STAT_ONLY'),source='training completion receipt + invocation source' if base else 'training protocol/source receipt' if full else 'training completion receipt; only stat checked here',integrity_status='VERIFIED_FILE_SHA256' if 'sha256' in x else 'PRESENT_STAT_ONLY',eligible_for='frozen original-EI readout arithmetic study; no MSRA included' if base else 'current seed0 full-method reference' if full else 'upstream task checkpoint only',full_EI_MSRA_repeat_available=bool(full)))
assert not any('seed1_smsa' in x or 'seed2_smsa' in x for x in server['MSRA_SMSA_directory_names'])
for seed in [1,2]:ckrows.append(dict(model='EI_MSRA_complete_repeat',seed=seed,path='NOT_AVAILABLE_IN_CHECKED_SOURCE_CHAIN',exists=False,bytes='',sha256='NOT_AVAILABLE',source='Known MSRA/SMSA one-level directories + fixed A_MSRA seed0 protocol',integrity_status='NOT_AVAILABLE',eligible_for='Cannot use seed0 adapter as a seed-specific trained repeat',full_EI_MSRA_repeat_available=False))
table('checkpoint_inventory.csv',ckrows)
# Inspect only explicitly known metadata locations. Do not read label CSVs or any images.
data_root=Path('D:/桌面文件/复现实验/数据集');topcon=data_root/'topconmm_data';rd=topcon/'README.md'
topcon_text=track(rd).read_text(encoding='utf-8-sig') if rd.is_file() else ''
topcon_has_pcv='pcv' in topcon_text.lower() or 'polypoidal' in topcon_text.lower()
locations=[data_root/'mmc-amd-images/mmc-amd/mmc-amd-splitAP-train',data_root/'mmc-amd-images/mmc-amd/mmc-amd-splitAP-val',data_root/'mmc-amd-images/mmc-amd-splitAP-train',data_root/'mmc-amd-images/mmc-amd-splitAP-val',ROOT/'datasplit/mmc-amd-splitAP-train',ROOT/'datasplit/mmc-amd-splitAP-val']
presence=[dict(path=str(p),exists=p.exists(),action='exact path existence only; no contents') for p in locations]
save('official_nonTest_identity_resource_presence.json',presence)
resources=[dict(resource='MMC-AMD current train',location=str(ROOT/'datasplit/mmc-amd_train_balance/anno.txt'),evidence='Pinned annotation SHA matches active baseline; prior audit610 unique records,19 dry',task='same4class',use_status='MODEL_TRAINING_RECORDS',patient_independence='UNKNOWN',eligibility='NOT_INDEPENDENT_HOLDOUT',missing='An upstream model that did not train on reserved records; trustworthy identities'),
 dict(resource='MMC-AMD current validation',location=str(ROOT/'datasplit/mmc-amd_val/anno.txt'),evidence='Pinned SHA matches;79 repeatedly used development records',task='same4class',use_status='REPEATED_DEVELOPMENT',patient_independence='UNKNOWN',eligibility='EXPLORATORY_STABILITY_ONLY',missing='New independent evaluation records and reliable identity/source mapping'),
 dict(resource='Historical MMC-AMD Test',location='CONTENT_NOT_OPENED',evidence='Prior conversation records historical Test use; run_server_seeds12.sh also contains explicit historical Test invocation, not executed now',task='same4class',use_status='NOT_CERTIFIED_UNTOUCHED',patient_independence='UNKNOWN',eligibility='NOT_A_NEW_UNTOUCHED_CONFIRMATION_SET',missing='Transparent prior-use accounting; current task forbids opening Test'),
 dict(resource='TOPCON-MM local',location=str(topcon),evidence='README only: paired fundus/OCT,11 categories,203 patients369eyes asserted by README, not independently verified; PCV not listed',task='11class label setting, single/multilabel protocol UNKNOWN',use_status='Prior use and split history UNKNOWN; labels/images not opened',patient_independence='UNKNOWN_UNVERIFIED_MAPPING',eligibility='NOT_DIRECTLY_COMPATIBLE_WITH_FROZEN4CLASS_TASK',missing='Verified provider provenance, labels/task definition, patient grouping, record pairing, evaluation-use history. Do not force remap disease labels'),
 dict(resource='Official splitAP train/val identity lists',location='; '.join(str(p) for p in locations),evidence='Exact known path existence refreshed, no catalogue/Test reads',task='identity evidence',use_status='FOUND_UNINSPECTED' if any(p.exists() for p in locations) else 'NOT_FOUND_AT_KNOWN_LOCATIONS',patient_independence='UNKNOWN',eligibility='NOT_YET_ESTABLISHED',missing='Trusted record-eye-patient crosswalk; official partition definition'),
 dict(resource='Other local project tasks',location=str(ROOT/'datasplit'),evidence='Top-level non-Test directory names only: derm7pt and MRNet present',task='non-ophthalmic tasks',use_status='Not examined',patient_independence='UNKNOWN',eligibility='NOT_A_SAME_TASK_FUNDUS_OCT_EVALUATION',missing='Outside this bounded resource audit; no further scan')]
table('evaluation_resource_inventory.csv',resources)
sec=float(cost['times']['A_MSRA']['seconds']); assert abs(sec-155.08177616202738)<1e-9
costrows=[dict(path='T1_original_EI_operator_transfer',purpose='Does robust OCT readout depend on one specific original EI checkpoint?',reusable='Original EI seeds0,1,2 already complete with matching single-modality upstream',additional_training_runs=0,additional_updates=0,additional_forward='Necessary frozen all-OCT feature/score extraction; not run',runtime='UNKNOWN; prior seed0 MSRA live integration36.52sec is reference only, not same procedure/hardware guarantee',independence='Same79 reused development, no independent generalization',status='LOWEST_TRAINING_COST_PROPOSAL_ONLY'),
 dict(path='T2_full_EI_MSRA_seed_repeats',purpose='Repeat full current EI+MSRA readout comparison across fixed seeds0,1,2',reusable='Original EI0,1,2 and current fixed147 A_MSRA seed0',additional_training_runs=2,additional_updates=294,additional_forward='Generate seed1/2 all-OCT caches; identical frozen readout conditions',runtime=f'Historical A_MSRA147 run {sec:.6f}s; two-copy arithmetic {2*sec:.6f}s ({2*sec/60:.2f}min), excludes new extraction/QA and is not a live benchmark',independence='Training-seed robustness only; same79 remains development',status='NEEDS_SEPARATE_TRAINING_AUTHORIZATION_AND_FIXED_CONFIG'),
 dict(path='T3_new_same_task_evaluation',purpose='Assess unseen-record/source transfer with frozen selected method',reusable='Current frozen EI+MSRA seed0 and exact operator',additional_training_runs=0,additional_updates=0,additional_forward='Once on eligible new data; unavailable and not run',runtime='UNKNOWN; records/views/task eligibility unknown',independence='Requires trustworthy source/identity and prior-use history',status='DATA_GATE_BLOCKED')]
table('minimum_cost_paths.csv',costrows)
protocol=dict(status='METHOD_AND_REPORTING_FIXED_RESOURCE_AUDIT_COMPLETE_NO_EXPERIMENT_LAUNCHED',created=datetime.datetime.now().astimezone().isoformat(),
 primary_question='Is current parameter-free robust readout benefit reproducible across pretrained task checkpoints and then unseen eligible data?',
 methods={'EI_single':'original frozen EI sorted-first OCT; no MSRA','EI_MSRA_single':'same-base MSRA fixed147 endpoint, sorted-first OCT','EI_MSRA_MEAN':'all second-stage OCT CLS arithmetic mean, sorted-first stage1','EI_MSRA_RAW_SCORE_MEDIAN':methods['conditions']['RAW_SCORE_MEDIAN'],'EI_MSRA_CENTERED_SCORE_MEDIAN':methods['conditions']['CENTERED_SCORE_MEDIAN']},
 principal_contrast='CENTERED_SCORE_MEDIAN versus same-source MEAN',component_contrast='CENTERED_SCORE_MEDIAN versus RAW_SCORE_MEDIAN; do not attribute shared corrections to centering',
 numeric_and_interface_contract=methods,
 seed_resources={'original_EI_available':[0,1,2],'complete_current_MSRA_verified':[0],'missing_MSRA_repeats':[1,2],'no_seed0_adapter_transfer_as_seed_specific_repeat':True},
 current_full_method_gate='BLOCKED_FOR3SEED_FULL_METHOD; only seed0 currently has verified MSRA',
 optional_T1={'status':'DESIGN_ONLY_NOT_AUTHORIZED_TO_EXECUTE_THIS_TURN','checkpoints':[{'seed':x['run_label'],'path':x['path'],'sha256':x['sha256']} for x in ei],'methods':['original_EI_single','original_EI_allOCT_MEAN','original_EI_RAW_SCORE_MEDIAN','original_EI_CENTERED_SCORE_MEDIAN'],'no_MSRA':True,'purpose':'operator robustness across original trained checkpoints, not full EI+MSRA replication','training_updates':0,'all_seeds_reported':True},
 optional_T2={'status':'DESIGN_ONLY_NO_TRAINING','seeds':[0,1,2],'reuse_MSRA0':True,'additional_runs':[1,2],'endpoint_updates_each':147,'additional_update_total':294,'trainable':'existing MSRA parameters only; same verified A_MSRA structure, source and train protocol','base_EI_each_seed':'own corresponding already trained EI checkpoint; own upstream CFP/OCT by modulo3 source','no_training_of_original_EI':True,'future_config_requirement':'Fork independent run namespace and replace explicit seed/base checkpoint bindings; before any training verify strict load, exact step0 output and optimizer/freeze coverage. No blind script launch or seed0 hardcoded paths.','checkpoint_selection':'fixed147 endpoint only; no choosing intermediate best on79','current0_budget_note':'Uses existing fixed147 A_MSRA reference, not retroactively claiming earlier1470/best147 was a prespecified147 experiment.'},
 optional_T3={'status':'DATA_GATE_BLOCKED','record_count':'UNKNOWN','patient_count':'UNKNOWN','eligibility':['Compatible fundus+OCT record/bag definition and fixed four disease labels','No use in current model training, method selection, threshold fitting or error-driven design','Trusted identity/group mapping sufficient to audit patient and repeated-exam independence','No relabeling to force absent PCV category; unknown stays unknown','Freeze model/source/preprocessing before labels/results accessed; no tuning after evaluation'], 'historical_Test':'not automatically eligible as new untouched confirmation; no access this turn'},
 reporting={'core':['Macro-F1','mAP from Softmax'],'paired_classification_ledger':['Accuracy/correct count','corrections and new errors versus same-state mean','per-class precision/recall/F1','dry_to_wet','PCV_to_wet'],'auxiliary':['mAUC','mS2','Macro precision/recall','confusion matrices'],'fixed_strata':['K1','K2','K>=3'],'no_new_stratum_thresholds':True,'all_results_reported':True,'all_seed_results_separately':True,'no_select_best_seed':True,'sorting_vs_correction':'mAP/AUC-only change with unchanged labels is ranking improvement, not classification correction','discordant_core_or_class_results':'Report benefit/harm separately; no overall-superiority claim ignoring recall losses','no_power_or_significance_promise':'No sample-size or statistical-power number invented; do not treat views, seeds or92 interventions as independent patients'},
 stop=['Source/hash/ID/class or native baseline replay mismatch','Missing matching MSRA weight for claimed full-method seed','No eligible unseen data: stop independent-validation track','Any required training or forward has not been separately authorized','No extension, hyperparameter/seed/threshold search or automatic next run'],
 source_audit_passed=True,candidate_selection_passed='NOT_RETESTED',independent_generalization_passed=False,training_authorized_this_turn=False,inference_authorized_this_turn=False,Test_access=False,server_kept_on=True)
save('minimal_validation_protocol.json',protocol)
text('最低成本验证方案.md',f'''# 最低成本验证方案

## Material Passport
日期：{datetime.datetime.now().astimezone().isoformat()}。阶段：只读资源审计与设计准备；不是已执行新实验。方法及报告规则已保存minimal_validation_protocol.json。

最省新增训练的路径T1：原EI seed0、1、2已经存在，三份SHA不同，训练来源回执与实际文件路径一致。后续可以冻结这三份原EI，仅比较单图、全OCT均值、原始分数中位数、中心化分数中位数。新增训练0次，需要必要的冻结前向，当前未执行。它回答算子是否过度依赖某一份EI权重；**没有MSRA，不能写成完整EI＋MSRA三种子结果。**

完整当前框架的路径T2：保留已有A_MSRA seed0固定147步，分别在原EI seed1、2上按同一结构和配置训练各自MSRA147步，合计新增2组、294次更新。原EI与两个单模态模型均可复用，不需要重新训练。不能给seed1、2直接装上seed0已训练MSRA并称为独立重复；也不能不改硬编码seed0来源就启动旧脚本。

历史A_MSRA147全流程记录{sec:.3f}秒，两份等时算术参考{2*sec:.3f}秒，即约{2*sec/60:.2f}分钟；这是旧设备和旧流程记录，不是当前两组的实测或全任务完成承诺。新缓存提取、检查点装载、前后哈希与完整审计另需时间，当前总耗时和租用费用UNKNOWN。本轮没有为测耗时运行GPU。

若研究目标就是完整EI＋MSRA方案稳定性，T2比不含MSRA的T1更直接；T1仅是可选的零新增训练筛查，不要求先运行T1再运行T2。无论走哪条都不能将同79例变为独立验证。

独立泛化路径T3：当前尚未核验到合格的新同任务数据。已有610训练记录被上游任务模型使用，不能重新切一部分配合旧checkpoint冒充诚实留出。79例被反复开发；历史Test也不能自动认定为全新未触碰评价集。本轮未访问Test。需补同任务来源清楚、未参与开发且患者分组可核实的数据；没有这类数据就停止此轨道。

所有轨道固定中心化对均值为主比较，原始分数中位数用于区分中心化是否增加纠错；报告所有种子和所有类别取舍，不选最佳种子，不用新结果调公式。多图数K1、K2、K≥3为现有数学适用边界，不额外搜索切点。

当前决策：资源清点完成；T1和T2可进入后续实施评审，T3因数据证据阻断。此文件不构成训练或推理已获执行批准的回执。停止，不启动任务。
''')
text('资源核验报告.md',f'''# 稳健OCT读出后续验证资源核验

## Material Passport
完成日期：{datetime.datetime.now().astimezone().isoformat()}。执行范围：本地已知源码、训练与验证专用回执、元数据说明；服务器确切检查点路径的stat/SHA256及训练来源回执。没有加载模型或预测数组，没有读取Test内容，没有训练、推理或GPU任务。

## 1. 检查点
服务器已核验原EI seed0、1、2完整文件，分别约1.414GB，并匹配训练完成回执的seed、路径与状态。SHA256已记checkpoint_inventory.csv。其上游CFP/OCT各三份也存在，本轮仅stat并检查对应训练回执，没有反序列化或读取参数。

当前MSRA使用A_MSRA固定147步适配器，SHA与既有权威清单相同；历史完整MSRA seed0也存在且SHA匹配。已知MSRA/SMSA任务目录及配置中，没有确认到seed1、2的同协议适配器。故**可用原EI为3个种子，可用完整当前EI＋MSRA方法目前仍只有1个种子。** 这是限定目录和来源链内的结论，不声称遍历了任意磁盘或归档。

种子证明来自训练源代码调用和完成回执，不仅是runs_1/runs_2文件名。文件SHA证明完整性，不单独证明患者独立性、训练正确性或重复性能；新模型加载/数值对齐仍须在未来运行前核验。

## 2. 数据与使用边界
当前train/val标注SHA与最近权威接入清单一致，故可复用已有610/79记录统计和19条唯一dry训练记录的审计结论，没有重读图像或重计平衡行。它们不能提供未参与开发的独立评价。

本轮刷新了已知splitAP-train和splitAP-val确切位置的存在性：{sum(p.exists() for p in locations)}/{len(locations)}个存在。未扫描图像，未读取全局身份表或Test清单。先前可信图像—眼—患者映射覆盖为0，实际患者数和跨集交叉UNKNOWN；0覆盖不是0患者或已证明无泄漏。

本地数据目录另有TOPCON-MM。仅读取其README：自述配对fundus/OCT，11类，包括normal、dryAMD、wetAMD等，但未列PCV；README的203患者、369眼只是说明中的自述，本轮没有核验其患者映射、标签类型或划分。标签CSV和图像均未打开，既往使用状态UNKNOWN。因此它不是可直接用于当前冻结四分类模型的合格确认集；不能将不同疾病重标为PCV，也不能仅凭文件名猜身份。是否值得跨任务扩展需另行数据来源审计和任务设计，当前不展开。

同项目derm7pt/MRNet仅看非Test顶层目录名，不属于当前眼底四分类同任务评价。未扩大搜索或下载新数据集。

## 3. 最小验证与成本
详见最低成本验证方案.md及minimal_validation_protocol.json。无需重训原EI即可做原EI算子跨种子检查；若需完整EI＋MSRA三种子，最低新增2组同协议MSRA各147步，共294更新，其他原参数冻结。历史单组参考{sec:.3f}秒，不把它当新任务耗时保证。独立评价仍缺合格数据，不能用更多种子替代患者或数据来源独立性。

## 4. 当前可以和不可以声称什么
已确认：3份原EI检查点存在且来源回执一致；当前有效MSRA来源是seed0；固定无参数读出可以设计跨权重检查；现有数据资格不足以宣布独立泛化。

未确认：seed1、2下读出收益，完整方法三种子结果，TOPCON-MM可用性，未参与开发的同任务独立患者集，以及当前公式足以构成独立原创模块。这些都没有在本轮被运行或验证。

决策：`RESOURCE_AUDIT_COMPLETE`，`FULL_METHOD3SEED_NEEDS2_MSRA_RUNS`，`INDEPENDENT_EVALUATION_DATA_GATE_BLOCKED`。当前不自动训练或推理。服务器保持开启，等待下一步明确指令。
''')
save('source_SHA256.json',READS)
table('source_SHA256.csv',[dict(path=p,sha256=v) for p,v in READS.items()])
save('completion_and_review.json',dict(state='RESOURCE_AUDIT_AND_PROTOCOL_COMPLETE',original_EI_seeds=[0,1,2],verified_full_MSRA_seeds=[0],new_forward=0,new_training=0,Test_contents_read=0,source_audit=True,independent_evaluation_eligible=False,review=[dict(stage='信源',result='PASS',evidence='Live server stat/hash + specific training completion receipts; source seed_all invocation; local pinned annotation SHA; TOPCON README only'),dict(stage='逻辑',result='PASS',evidence='Original EI repeats separated from full EI+MSRA repeats. Additional294 updates is future budget, not performed. Same79 remains development; held-out-from-old-training cannot be recreated from previously trained records.'),dict(stage='未证实信息',result='PASS',evidence='No inference/metrics/novelty/generalization claims invented. Missing additional MSRA and clean data disclosed. TOPCON patient numbers and filenames not treated as verified mapping. Historical155s reference is not future runtime guarantee.')],next='STOP_NO_GPU_OR_TRAINING',server_kept_on=True))
save('execution_log.json',dict(time=datetime.datetime.now().astimezone().isoformat(),scope='Bounded local source/metadata and remote file provenance audit',actual_steps=['Read workflow and existing authoritative protocol/audit files','List reproduction root task names and direct children of specified prior audit directories; no global recursive search','List known dataset parent and TOPCON root names only; read TOPCON README, not labels or images','Run server_inventory.py (standard library, no torch) with exact checkpoint paths, streaming hashes and selected training metadata','Export nine specifically named non-Test training completion receipts with only provenance fields','Create inventory, fixed-method design, costs, reviews and SHA256 records locally'],commands=['Get-Content/Get-ChildItem/rg on listed source and metadata paths','venv/bin/python server_inventory.py','venv/bin/python -c standard-library training receipt field export','D:/python/python.exe audit_and_plan.py'],read_files_with_hashes=READS,remote_source_receipts='training_source_receipts.json',server_details='server_inventory.json',not_run=['Any model load/forward','Any GPU command','Training/backward/optimizer','Test contents','Image traversal','New data download','Threshold/weight/seed search','TOPCON label/patient parsing'],runtime_evidence_source=str(R/'msra_scale_condition_control_20261031/verified_download/completion_status.json'),stop_reason='Read-only resource audit and protocol complete; execution outside this turn scope'))
assert all(sha(p)==s for p,s in READS.items())
products=[p for p in H.iterdir() if p.is_file() and p.name!='SHA256SUMS.txt']
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
 for p in sorted(products):f.write(sha(p)+'  '+p.name+'\n')
 for p,s in READS.items():f.write(s+'  INPUT:'+p+'\n')
print(json.dumps(dict(state='completed',EI_seeds=[0,1,2],full_MSRA_seeds=[0],possible_additional_MSRA_runs=2,possible_updates=294,new_training=0,new_inference=0,independent_data_gate='BLOCKED',local_TOPCON='README_ONLY_NOT_SAME4CLASS',outputs=len(products)),ensure_ascii=False))
