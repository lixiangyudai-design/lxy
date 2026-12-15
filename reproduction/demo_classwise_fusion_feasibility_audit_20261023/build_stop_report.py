"""Deliver stage-1 stop evidence; later-stage metric tables explicitly NOT RUN."""
from pathlib import Path
from datetime import datetime
import json,csv,hashlib
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
def js(n):return json.loads((P/n).read_text(encoding='utf8'))
def write(n,s):
    with (P/n).open('x',encoding='utf8') as f:f.write(s)
def save(n,x):write(n,json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def csvsave(n,rows,fields=None):
    with (P/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
r=js('source_audit_result.json');inputs=js('input_sha256.json')
assert r['state']=='STOP_STAGE1_NO_ELIGIBLE_PAIRED_OOF' and r['D2_unique_records_used_by735']==610
for path,expected in inputs.items():assert sha(path)==expected,path
C=['no_amd','dry_amd','pcv','wet_amd']
missing=[
 dict(required_resource='Paired EI+MSRA and D2 out-of-fold train predictions',current_status='NOT_VERIFIED',why='No matching pair of held-out predictions with checkpoint provenance; existing train scores are D0_441',minimum_evidence='Same record_id/label/class order and two [N,4] outputs with per-branch checkpoint SHA and output semantics'),
 dict(required_resource='Fold train/holdout manifests for both entire branches',current_status='MISSING',why='No fold or excluded-training record manifests associated with current caches',minimum_evidence='Per fold fitted-record IDs and held-out IDs; every upstream fitted stage excludes held-out records'),
 dict(required_resource='Out-of-fold feature extractor and representation provenance',current_status='NOT_QUALIFIED',why='Existing token/groups/expert caches originate from models fitted on these formal train records',minimum_evidence='Fold-specific base/MSRA/HDM/expert/gate/readout/BN provenance, not only fold-specific final head'),
 dict(required_resource='Source-model selection provenance',current_status='NOT_ELIGIBLE_AS_NEW_OOF',why='D2_735 and previous heads selected on repeatedly used development validation set',minimum_evidence='Model fitting/selection/fusion fitting boundaries fixed; do not substitute current79 labels for OOF fitting'),
 dict(required_resource='Verified patient/eye/visit mapping',current_status='UNRESOLVED',why='Latest metadata audit lacks reliable per-record patient linkage',minimum_evidence='Provider-confirmed record-to-patient/eye/visit mapping; otherwise record-level exploratory only'),
 dict(required_resource='Training-internal parameter/regularization selection split',current_status='NOT_DEFINED',why='No eligible OOF fitting dataset; no alpha/weights/selector has been picked',minimum_evidence='Prespecified nested or honest held-out fusion calibration/selection plan using training-side data only')]
csvsave('missing_resources.csv',missing)
csvsave('stage_status.csv',[
 dict(stage='1_source_qualification',status='FAILED_DATA_GATE',reason='No eligible paired OOF predictions'),
 dict(stage='2_classwise_hypothesis',status='NOT_RUN',reason='Stage1 failed; no reliable evidence for classwise versus samplewise explanation'),
 dict(stage='3_weight_fitting',status='NOT_RUN',reason='No G0/C1 weights or regularization fitted'),
 dict(stage='4_validation_screen',status='NOT_RUN',reason='No new 79-case screening or metrics recomputation'),
 dict(stage='5_delivery_review',status='COMPLETED',reason='Sources audited; stop evidence and missing resources delivered')])

# Required downstream tables remain explicit placeholders, never fabricated zeros or historical scores called new experiments.
csvsave('classwise_reliability_analysis.csv',[dict(class_name=c,status='NOT_RUN_STAGE1_FAILED',EI_accuracy='',D2_accuracy='',EI_true_probability='',D2_true_probability='',beneficial_contribution_count='',harmful_contribution_count='',reason='No qualified paired OOF dataset') for c in C])
csvsave('comparison_metrics.csv',[dict(model=m,status='NOT_RUN_STAGE4_BLOCKED',mAP='',mAUC='',mS2='',Macro_Precision='',Macro_Recall='',Macro_F1='',Accuracy='',correct='',EI_errors_corrected='',new_errors_vs_EI='',dry_to_wet='',PCV_to_wet='') for m in ['A_EI_MSRA','B_D2_735','G0','C1']])
csvsave('per_class_metrics.csv',[dict(model=m,class_name=c,status='NOT_RUN_STAGE4_BLOCKED',Precision='',Recall='',F1='',support='') for m in ['A_EI_MSRA','B_D2_735','G0','C1'] for c in C])
csvsave('per_sample_changes.csv',[],fields=['model','record_id','true_class','prediction','corrects_EI_error','new_error_vs_EI','status'])
save('fusion_protocol.json',dict(time=datetime.now().astimezone().isoformat(),state='BLOCKED_AT_STAGE1_NOT_AN_EXECUTED_FUSION_PROTOCOL',
    fitting_data_gate='Both complete branches require aligned traceable predictions excluding each held-out fitting record from all upstream fitting',
    record_patient_independence='not_verified; record-level OOF cannot be presented as patient-level independence',
    class_order=C,
    user_requested_formulas=dict(s='s[i,c]=(1-lambda[c])*p_EI[i,c]+lambda[c]*p_D2[i,c]',p='p_fuse[i,c]=s[i,c]/sum_j(s[i,j])',
        valid_denominator='must be positive and finite if later executed; no fallback epsilon selected',
        probability_input='Softmax original logits once only; do not Softmax fused probabilities',
        global_G0='single shared lambda, data fitting NOT RUN',classwise_C1='four weights in[0,1], shrinking toward G0; fitting NOT RUN'),
    weight_parameters=None,regularization_strength=None,regularization_selection_method=None,objective=None,optimizer=None,
    no_parameter_fit=True,no_manual_weights=True,no_new_lambda_scan=True,
    conditional_stage4_acceptance=dict(min_correct=68,denominator=79,min_mS2=0.892649,min_Macro_F1=0.846982,
        min_class_recall=dict(no_amd=1.0,dry_amd=0.8,pcv=0.85,wet_amd=0.736842)),
    conditional_reporting='A/B/G0/C1; seven metrics, four-class P/R/F1, confusion and per-record corrections; only if stages1-3 pass',
    historical_79_policy='No weight fitting, no regularization or rule search using these labels; later single evaluation would remain development only',
    no_training=True,no_inference=True,no_Test=True,stop=True))

source_report=f'''# prediction_source_audit — 两分支预测来源及训练内偏差审计

审计时间：{datetime.now().astimezone().isoformat()}。

## 1. 结论

**第一阶段数据资格未通过：没有核验到来源可追溯、样本对齐且两个完整分支均对相应记录训练外的配套预测。立即停止，不拟合G0/C1，不用79例验证标签替代训练数据。**

本轮完成的是来源审计，不是类别专属融合有效性实验。不能把“没有合格数据”写成“C1被验证无效”。

## 2. 实际范围与核验方式

项目：`{ROOT}`。核对了用户指定的三个实验目录，正式train_balance/val标注，已保存来源清单、训练代码、检查点元数据、缓存IDs/标签/schema、D2训练更新日志。项目文件名检索候选共{r['filename_candidates']}项，见prediction_resource_name_inventory.csv；没有发现实际fold/oof命名候选。名称只是检索线索，结论依据下述真实内容和训练路径，未把含train字样视为OOF。

递归检索在进入目录前排除Test、图像目录、虚拟环境、依赖及本新目录；未扫描原始图像、未打开任何Test图像/标签/特征/预测、未展开历史归档。来源只限本地实际文件及已保存服务器来源清单，未连接服务器，不能宣称当前远端所有目录均已检索或大权重已在服务器重新核验。

## 3. 已有缓存逐份判定

| 资源 | 内容/来源 | 样本与类别顺序 | 为什么不合格 |
| --- | --- | --- | --- |
| demo_gate_readout_adaptation.../verified_download/prepare/train_intermediates.npz | 610条，scores=[610,4] float32 logits；另有groups/experts/gates/fused | 与正式唯一train及metadata.pt逐项一致；no_amd/dry_amd/pcv/wet_amd | scores由原DeMo441头生成，不是D2第735步；模型曾使用此训练集合，不是OOF |
| demo_paired_screen.../verified_download/cache/metadata.pt | ids/labels/row_sha256及1168平衡索引 | 610条train、79条val，标签一致 | 是缓存元数据，不是两分支分类输出，无fold排除证明 |
| EI原训练特征缓存及screen.py:prepare | 冻结EI＋MSRA生成token，train base_all暂存得分 | 正式610条；去重后按已存metadata对齐 | 源码只在split=val时保存baseline_validation.npz；未发现对应持久化EI训练四类输出。token不是概率；相同全训练模型补推理也不变成OOF |
| D2/run/training.jsonl | 更新步、indices、labels、lr、CE | 0—609索引和每条标签均与train缓存一致 | 日志无逐记录四类预测；第735步模型已使用全部610条记录 |
| EI baseline_validation.npz | [79,4] float32 logits | 与D2的ID/标签顺序完全一致 | 开发验证输出，不是训练内部OOF拟合数据；本任务禁止用其标签拟合 |
| D2 validation_step0735.npz | [79,4] float32 logits | 与EI的ID/标签顺序完全一致 | 在同79例上选735步，不能冒充训练侧OOF资源 |

详细每份来源、检查点SHA和拒绝原因见prediction_cache_eligibility.csv；字段维度见source_audit_result.json。

## 4. 训练集score究竟来自哪个模型

真实experiment.py的prepare从`demo_paired_screen.../run/demo/best_head.pt`加载原DeMo，第441步。它对train/val保存groups、experts、gates、fused、scores，train_intermediates中的scores因此是D0/原DeMo441的logits。对应val缓存逐值复现D0第0步的scores，进一步交叉确认来源。

此后run函数为D2从同一DeMo441初始化，使用这些训练groups/experts及真实标签优化原门控。字段`independent_DeMo441_initialization=true`表示不同实验臂各自从同一状态初始化，**不表示折外、独立患者或未见训练记录**。

原DeMo441文件SHA：`{r['D0_checkpoint_sha256']}`。

D2第735步文件SHA：`{r['D2_checkpoint_sha256']}`，本轮CPU读取arm/iteration确认。没有实例化模型、没有前向调用。

## 5. D2实际训练曝光证据

逐条读取D2的1470行training.jsonl，核对记录索引范围、步数连续、标签与缓存一致；仅将前735步计入所选模型的已训练曝光：

- 第一验证间隔147步已覆盖全部610条唯一记录。
- 第735步前共{r['D2_sample_uses_by735']}次记录曝光，覆盖610/610条。
- 每条记录至少使用{r['D2_exposure_min']}次、最多{r['D2_exposure_max']}次。计数是重复优化曝光，不是独立病例数。
- 全610条逐记录曝光及“非留出”标记保存在D2_step735_training_record_exposure.csv。

因此即使现在补存D2第735步对这610条的预测，它们仍然是训练内预测。只冻结模型、切eval、删除重复行、把预测改名oof，都不改变这一事实。

## 6. EI及上游表征的边界

EI＋MSRA来自正式训练集合上的已选完整融合模型，记录SHA为`{r['EI_checkpoint_sha256_recorded']}`，从paired protocol、baseline_msra_reference及来源清单对应。既有提取代码将该模型冻结后给610条训练记录生成token，缺少任何逐折训练/排除清单。冻结不会消除先前的数据拟合。

本轮没有重新读取服务器EI大权重，亦没有EI原训练逐步记录级曝光计数，不据此捏造每条记录的精确使用次数；但同一正式训练集合的已拟合模型、无留出证明，足以判定现有资源不能证明为OOF。D2的610/610实际曝光另有直接日志证据。

只给新门控/分类头做折外训练，而复用已在全610条上拟合的EI/MSRA、DeMo441专家或BN统计，也不能证明整个两分支是训练外。每个留出记录需要所有使用任务数据拟合/选择的上游阶段都符合排除协议；固定通用外部预训练的适用边界需单独披露。

## 7. 对齐、重复与患者身份

正式训练1168行含610条唯一路径组，四类唯一155/19/144/292，平衡后每类292行。train_intermediates为610行、ID唯一，平衡重复由metadata.balanced_index体现；D2日志索引和标签均无错位。val为79条、类别20/20/20/19。train/val记录ID不交叉，但不代替患者独立性。

缺少经核实record→patient→eye→visit映射的结论沿用最新数据审计；本轮未重扫原始图像，也未从文件名推患者身份。19条dry记录不能视作19位患者。若以后只能做记录级折外，必须标为记录级探索，而非患者级独立泛化。

## 8. 停止决定

当前不存在已核验合格的两支配套OOF资源，**后续阶段2/3/4均不执行**。不重算79例分组贡献、不选全局权重、不设四类别权重、不调正则化、不启动交叉验证训练。其他未同步的权威资源若存在，需要提供其模型训练排除清单后重新审计；不能仅用一个oof文件名恢复执行。
'''
write('prediction_source_audit.md',source_report)

cost='''# 生成可靠预测所需的最低成本路径（方案说明，未执行）

## 1. 优先索取已有资源：计算成本最低

先向原实验执行方核实是否已经存在完整两分支OOF预测与折清单。每条至少包含record_id、label、class_order、fold_id、EI四类logits/概率、D2四类logits/概率、两支检查点SHA、数据/配对版本。每折同时提供训练/留出记录清单，以及所有上游拟合、BN统计和检查点选择范围。覆盖不完整时明示覆盖率，不能默认未覆盖病例独立。

只有真实排除该条留出记录的完整分支预测才可通过本任务资格门槛；给旧模型预测换文件名或只在末端head排除不够。若患者映射存在，还须同患者双眼/多访问整体分组；否则只能记录级探索。

## 2. 若没有已有OOF，旧模型补推理不能修复缺口

单纯补跑EI/D2对610条旧训练记录的前向，虽比重训便宜，却仍是训练内预测，不能作为本任务的可靠OOF。既有全训练token/groups/experts也不能直接构成完整分支OOF。先不要花GPU补这些输出。

若另有经可靠映射证实从未参与两支训练、BN拟合、模型/超参选择的新患者数据，未来可另立独立融合拟合队列，只做冻结两分支推理，免去骨干重训；需另行确认这种训练外新队列是否作为当前任务OOF要求的替代，并与后续评价患者隔离。它不是把旧训练集变成OOF，也不是现在开放Test或复用已多次开发的79例。当前没有核实此队列，本轮不推理。

## 3. 若只能使用现有训练集合：必须重新建立诚实留出

在可靠患者映射与协议明确后，再决定是否需要患者级折外或一个预先固定的诚实内部留出。诚实留出比完整多折可能省计算，但只覆盖部分记录，不等同完整OOF；四类尤其dry的可用患者数需先核实，不能根据19条记录猜患者数或直接选折数。

每个留出集合的EI/MSRA和DeMo（包括原441初始化来源、专家/BN、门控/分类器）凡曾使用任务训练记录拟合的阶段，都要从不含该留出记录/患者的合规起点建立。仅复用全训练已选模型再重训D2门控，仍未排除上游偏差。每折模型选择也应使用该折训练内部安排，不能把当前79例再用于拟合融合比例或正则化。

完整两分支折外的成本明显高于“拟合4个融合参数”，当前并未获得运行授权；本轮不挑折数、训练比例、学习率、λ、正则化强度，不创建训练作业。

## 4. 得到合格数据后仍须再过两道门

先在合格训练外数据上判断类别优势是否稳定，还是同类内部收益/损害混杂；只有支持类别级方案且有足够四类样本，才预先固定G0与受约束C1的参数/正则化选择方法。最后才对既有79例做一次开发筛查，接受条件按本任务68/79及全部类别保护，不复用上轮67/79门槛。

当前建议停在“索取可追溯的配套OOF与身份映射”这一步；没有现成资源时先核算重建独立预测的成本，再决定是否值得开展实验，不为完成C1表格而绕过门槛。
'''
write('minimum_cost_prediction_plan.md',cost)

final=f'''# final_audit — 类别专属融合可行性审计

完成时间：{datetime.now().astimezone().isoformat()}。

## 结论

**来源审计已完成，第一阶段资源资格未通过，按任务要求停止。**没有拟合G0/C1，没有进入类别可靠性比较或新79例筛选，也没有训练、推理、Test访问或修改旧文件。

主要证据：已有train_intermediates的四类scores来自原DeMo441，不是D2第735步；D2实际更新日志证明第735步前已训练全部610条记录，共5880次曝光，每记录5—82次。EI训练token不是四类预测，源码只持久化baseline_validation；已有79例验证输出不能用于权重拟合。未找到与这两支配套的fold/留出排除清单。

## 后续五个问题的限定回答

1. 类别专属权重有训练外预测证据支持吗？**没有已核验合格的配套证据。**
2. 哪些类别有一致可重复的分支优势？**尚不能判断**；本轮未进入第二阶段，旧79例现象不能代替合格训练外证据。
3. 哪些类别贡献方向不稳定？**本轮不作新的类别级统计结论**；不能根据此前少数错误样本给权重。
4. 类别权重能保留PCV优势吗？**尚不能判断**，未拟合/验证C1。
5. 根因更像类别比例还是样本可靠性？**尚不能判断**。资源不足不是C1无效的实验证据，更不能证明唯一机制。

## 三种“通过”不能混淆

| 层级 | 状态 |
| --- | --- |
| 来源审计工作 | 完成，已追溯缓存并发现不合格原因 |
| 预测资源适合拟合 | 未通过；缺配套训练外预测及排除清单 |
| G0/C1候选筛选 | 未执行，不能写“候选通过”或“C1指标失败” |
| 独立泛化验证 | 未执行；患者级独立性也未核实 |

## 缺失项及最低成本安排

详见missing_resources.csv和minimum_cost_prediction_plan.md。优先索取已有两支配套OOF与全链路折清单，避免先花GPU给旧训练集补推理。新训练外队列需要单独证实独立性及另行协议；若仅能从旧训练集合做诚实留出/折外，需要整条已拟合链路排除留出记录，不能只重训末端门控。没有自动启动任何一个方案。

## 交付文件状态

- prediction_source_audit.md：实际来源、训练曝光、对齐和资格证据。
- prediction_cache_eligibility.csv、source_audit_result.json、prediction_resource_name_inventory.csv：逐资源判定、字段与检索范围。
- D2_step735_training_record_exposure.csv：610条记录的实际更新曝光。
- classwise_reliability_analysis.csv：四类别的NOT_RUN状态，数值留空。
- fusion_protocol.json：记录用户给定公式、归一化及条件接受门槛；权重、目标、优化器、正则化强度均null，**不是已执行训练协议**。
- comparison_metrics.csv、per_class_metrics.csv：A/B/G0/C1阶段4未执行，指标全部空白，不复制历史分数假装本轮比较。
- per_sample_changes.csv：仅表头；没有新融合预测/纠错，不伪造79行或把空白填0。
- stage_status.csv、执行日志.json、完成及三级串行自审.json、SHA256SUMS.txt：状态、操作和完整性记录。

本轮只依据已检查的本地文件及已存服务器清单，未连接服务器或展开历史归档；因此结论是“当前可核验资源不具备资格”，不声称外部所有位置不存在OOF。所有实际输入读取有SHA，原始图像未扫描。

**当前建议：停止融合参数拟合，先补齐可追溯的两支训练外预测和患者映射；不能用79例标签弥补。**本轮到此停止，等待进一步指令。
'''
write('final_audit.md',final)
save('执行日志.json',dict(time=datetime.now().astimezone().isoformat(),commands=[
    'D:/python/python.exe -X utf8 '+str(P/'audit_prediction_sources.py'),
    'D:/python/python.exe -X utf8 '+str(P/'build_stop_report.py')],
    preliminary_searches='rg filenames for train/cache/oof/fold, read specified source/protocol excerpts; rg no matches for oof/fold is a negative result, not training failure',
    source_audit_work_completed=True,source_eligibility_pass=False,phase2_3_4_executed=False,
    training_jobs=0,forward_calls=0,backward_calls=0,weight_fit_calls=0,Test_reads=0,raw_images_rescanned=False,
    server_connections=0,archives_unpacked=False,next_experiment_started=False))

reviews=[]
for path,expected in inputs.items():assert sha(path)==expected,path
reviews.append(dict(stage='信源',passed=True,evidence='Actual cache source and checkpoint metadata verified against historical manifests; D2 update indices resolved to original train IDs/labels; inputs unchanged.'))
with (P/'D2_step735_training_record_exposure.csv').open(encoding='utf-8-sig',newline='') as f:exposure=list(csv.DictReader(f))
assert len(exposure)==610 and all(int(x['D2_updates_using_record_by_step735'])>0 for x in exposure)
assert sum(int(x['D2_updates_using_record_by_step735']) for x in exposure)==5880
assert not r['stage2_executed'] and not r['stage3_executed'] and not r['stage4_executed']
reviews.append(dict(stage='逻辑',passed=True,evidence='610 of610 trained; train D0 outputs not D2_735; tokens not logits; validation cannot replace OOF; downstream tables intentionally blank.'))
assert '尚不能判断' in final and '资源不足不是C1无效' in final
reviews.append(dict(stage='未证实信息',passed=True,evidence='No inferred patient identity, OOF, stable class advantage, C1 effectiveness, remote verification, candidate pass, or independent generalization claimed.'))
save('完成及三级串行自审.json',dict(time=datetime.now().astimezone().isoformat(),state='completed_stopped_stage1',reviews=reviews,
    qualification_pass=False,candidate_screen='NOT_RUN',independent_validation='NOT_RUN',next_experiment_started=False))

input_manifest=dict(inputs)
input_manifest[str(P/'build_stop_report.py')]=sha(P/'build_stop_report.py')
save('all_input_SHA256.json',input_manifest)
lines=['# SHA256SUMS: SHA256  absolute_path; manifest excludes itself to avoid self-reference.','# INPUTS']
lines += [value+'  '+path for path,value in sorted(input_manifest.items())]
lines += ['# NEW ARTIFACTS']
lines += [sha(f)+'  '+str(f) for f in sorted(P.iterdir()) if f.is_file() and f.name!='SHA256SUMS.txt']
write('SHA256SUMS.txt','\n'.join(lines)+'\n')
print(json.dumps({'state':'completed_stopped_stage1','paired_OOF_eligible':False,'weights_fitted':False,'phase4_metrics':'NOT_RUN','dir':str(P)},ensure_ascii=False))
