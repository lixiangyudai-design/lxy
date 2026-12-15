"""Static source and existing predictions only. No torch/model/optimizer import."""
from pathlib import Path
import csv,datetime,hashlib,json,time,sys,zipfile
import numpy as np
from scipy.stats import spearmanr

OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[1];REP=ROOT/'reproduction'
LAY=REP/'ei_oct_multi_instance_zero_train_20261025/layout_consistent_run'
DEP=REP/'ei_oct_deep_evidence_audit_20261025'
ST=REP/'ei_stage1_oct_context_sensitivity_20261025'
AB=REP/'ei_oct_abmil_single_screen_20261025'
NAMES=['no_amd','dry_amd','pcv','wet_amd']
START=time.perf_counter();START_ISO=datetime.datetime.now().astimezone().isoformat()
INPUTS={};INV=[];DETAILS={};ERRORS=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,role='existing source/receipt',expected=None):
    p=Path(p);h=sha(p)
    if expected is not None:assert h==expected,str(p)
    INPUTS[str(p)]={'SHA256':h,'role':role};return p
def js(p,role='existing provenance',expected=None):return json.loads(read(p,role,expected).read_text(encoding='utf-8-sig'))
def writecsv(name,rows):
    assert rows
    with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def inventory(p,split,role,authority,expected=None):
    p=read(p,role,expected);schemas={}
    with zipfile.ZipFile(p) as z:
        for n in z.namelist():
            if not n.endswith('.npy'):continue
            with z.open(n) as f:
                v=np.lib.format.read_magic(f)
                shape,_,dtype=(np.lib.format.read_array_header_1_0(f) if v==(1,0) else np.lib.format.read_array_header_2_0(f))
            key=n[:-4];schemas[key]={'shape':list(shape),'dtype':str(dtype)}
            INV.append(dict(path=str(p),SHA256=INPUTS[str(p)]['SHA256'],array_key=key,shape=json.dumps(list(shape)),dtype=str(dtype),split=split,availability='AVAILABLE',prediction_kind=role,current_baseline_qualification=authority,alignment='SEE_EXECUTION_LOG',checkpoint_SHA256='7f5acc62ba2a152b600c1a0c3513d041ba98f77b0b4fe9aeb515c9586ab38dc5',source_note='metadata only unless explicitly listed as numerically decoded in execution_log'))
    DETAILS[str(p)]=schemas
    return np.load(p,allow_pickle=False)
def soft(z):
    a=z-z.max(1,keepdims=True);e=np.exp(a);return e/e.sum(1,keepdims=True)
def summary(a):return dict(N=len(a),min=float(np.min(a)),median=float(np.median(a)),mean=float(np.mean(a)),max=float(np.max(a)))
def main():
    expected_outputs=['EI类别级可靠性瓶颈审计报告.md','source_inventory.csv','classwise_reliability_diagnostics.csv','classwise_route_casebook.csv','execution_log.json']
    assert not any((OUT/n).exists() for n in expected_outputs),'Do not overwrite previous outputs'
    lm=js(LAY/'server_result_SHA256.json');dm=js(DEP/'readout_result_SHA256.json');sm=js(ST/'_run/server_payload_SHA256.json');am=js(AB/'server_result_SHA256.json')
    src=js(LAY/'source_checks.json',expected=lm['source_checks.json'])
    cfg=js(AB/'actual_runtime_config_snapshot.json')
    ref=js(DEP/'head_export_receipt.json',expected=dm['head_export_receipt.json'])
    assert ref['checkpoint_SHA256_before']==ref['checkpoint_SHA256_after']==src['checkpoint_SHA256']
    for n in ['nets/ei_fusion.py','nets/base_net.py','nets/processor.py','data/dataset.py','reproduction/smsa_patch_adapter.py']:
        read(ROOT/n,'actual EI source',src['source_SHA256'][n])
    for n in ['reproduction/smsa_frozen_repair.py','reproduction/smsa_frozen_seed0_20261019.py','reproduction/ei_oct_multi_instance_zero_train_20261025/frozen_mean_probe_v3.py','reproduction/ei_oct_abmil_single_screen_20261025/screen.py']:
        read(ROOT/n,'static baseline loading/inference/loss source')
    read(DEP/'cached_readout_probe.py','static saved native readout generation',dm['cached_readout_probe.py'])
    replay=js(DEP/'native_readout_replay.json',expected=dm['native_readout_replay.json'])
    completed=js(DEP/'native_readout_completed.json',expected=dm['native_readout_completed.json'])
    scope=js(DEP/'source_and_scope_review.json')
    for n in ['reproduction/ei_next_innovation_discovery_20261025/EI源码问题与证据.md','reproduction/ei_stage1_oct_context_sensitivity_20261025/source_dataflow_audit.md','reproduction/demo_classwise_fusion_minimum_cost_20261023/go_no_go_recommendation.md']:
        read(ROOT/n,'directly relevant previous audit, not new independent evidence')
    # Metadata inventory; ABMIL and B predictions are explicitly excluded as current baseline substitutes.
    v=inventory(LAY/'val_per_OCT_CLS.npz','val','repeated development validation','AUTHORITATIVE_CURRENT_MEAN',lm['val_per_OCT_CLS.npz'])
    t=inventory(LAY/'train_per_OCT_CLS.npz','train','training-in-sample feature/final cache','PARTIAL_TRAIN_NO_CFP_OR_ROUTE',lm['train_per_OCT_CLS.npz'])
    n=inventory(DEP/'native_val_components.npz','val','saved native original branch scores and route','MATCHED_CURRENT_MEAN_PENDING_ALIGNMENT',dm['native_val_components.npz'])
    to=inventory(DEP/'native_train_per_view_OCT.npz','train','training-in-sample per-view OCT only','NOT_RECORD_MEAN_TWO_BRANCH_CACHE',dm['native_train_per_view_OCT.npz'])
    a=inventory(ST/'_run/A_B_outputs.npz','val','A current baseline / B counterfactual; distinct keys','A_COMPONENT_CROSSCHECK_ONLY_B_EXCLUDED',sm['_run/A_B_outputs.npz'])
    inventory(AB/'validation_step0000.npz','val','ABMIL initialization equal mean','SOURCE_CROSS_REFERENCE_ONLY',am['validation_step0000.npz'])
    inventory(AB/'validation_step0147.npz','val','trained ABMIL147','EXCLUDED_DIFFERENT_AGGREGATOR',am['validation_step0147.npz'])
    read(DEP/'readout_state.npz','original six-tensor readout export; hashed only',dm['readout_state.npz'])
    assert replay['checks']['mean']['exact'] and completed['single_mean_exact']
    assert np.array_equal(n['ids'],v['ids']) and np.array_equal(n['labels'],v['labels'])
    assert np.array_equal(n['mean_final'],v['mean_logits']) and np.array_equal(n['single_final'],v['single_logits'])
    assert np.array_equal(a['ids'],v['ids']) and np.array_equal(a['labels'],v['labels'])
    assert np.array_equal(a['A_logits'],n['mean_final'])
    assert np.array_equal(a['A_second_scores_0'],n['mean_cfp']) and np.array_equal(a['A_second_scores_1'],n['mean_oct']) and np.array_equal(a['A_route'],n['mean_route'])
    annp=read(ROOT/'datasplit/mmc-amd_val/anno.txt','formal val annotation')
    trp=read(ROOT/'datasplit/mmc-amd_train_balance/anno.txt','formal balanced train annotation')
    val=[x.rsplit('\t',1) for x in annp.read_text(encoding='utf-8-sig').splitlines()]
    train=[x.rsplit('\t',1) for x in trp.read_text(encoding='utf-8-sig').splitlines()]
    assert [x[0] for x in val]==v['ids'].tolist() and [NAMES.index(x[1]) for x in val]==v['labels'].tolist()
    unique_train={x[0]:NAMES.index(x[1]) for x in train}
    assert len(unique_train)==610 and [unique_train[x] for x in t['ids']]==t['labels'].tolist()
    assert not set(t['ids'].tolist())&set(v['ids'].tolist())
    assert np.array_equal(np.diff(v['offsets']),v['candidate_counts']) and int(v['offsets'][-1])==134
    assert np.array_equal(np.diff(t['offsets']),t['candidate_counts']) and int(t['offsets'][-1])==952
    # No in-sample-to-OOF relabeling; missing fields are an outcome, not fabricated paths.
    missing=[('train_record_CFP_logits','train'),('train_record_mean_OCT_logits','train'),('train_record_route_weights','train'),('paired_full_pipeline_OOF','OOF'),('independent_unused_holdout_predictions','independent_holdout'),('verified_patient_eye_visit_mapping','metadata')]
    for field,split in missing:
        INV.append(dict(path='NOT_AVAILABLE',SHA256='NOT_AVAILABLE',array_key=field,shape='NOT_AVAILABLE',dtype='NOT_AVAILABLE',split=split,availability='NOT_AVAILABLE',prediction_kind='NOT_AVAILABLE',current_baseline_qualification='MISSING_IN_AUDITED_CURRENT_BASELINE_RESOURCES',alignment='NOT_AVAILABLE',checkpoint_SHA256=src['checkpoint_SHA256'],source_note='No guessed path or replacement; no new inference allowed'))
    ids=n['ids'];y=n['labels'];cf=n['mean_cfp'].astype(float);oc=n['mean_oct'].astype(float);g=n['mean_route'].astype(float);f=n['mean_final'].astype(float)
    assert cf.shape==oc.shape==f.shape==(79,4) and g.shape==(79,2)
    assert all(np.isfinite(x).all() for x in [cf,oc,g,f]) and (g>=0).all() and np.allclose(g.sum(1),1,rtol=0,atol=2e-7)
    cp=cf.argmax(1);op=oc.argmax(1);fp=f.argmax(1);cc=cp==y;oo=op==y;ff=fp==y
    pc=soft(cf);po=soft(oc);pf=soft(f)
    cf_conf=pc.max(1);oc_conf=po.max(1);cf_gap=np.diff(np.sort(pc,axis=1)[:,-2:],axis=1)[:,0];oc_gap=np.diff(np.sort(po,axis=1)[:,-2:],axis=1)[:,0]
    diagnostics=[];casebook=[]
    for k,name in enumerate(NAMES):
        m=y==k;N=int(m.sum())
        diagnostics.append(dict(split='val_repeated_development_only',inferential_status='EXPLORATORY_NOT_BOTTLENECK_VALIDATION',class_name=name,N=N,CFP_correct=int((cc&m).sum()),CFP_recall=float(cc[m].mean()),OCT_correct=int((oo&m).sum()),OCT_recall=float(oo[m].mean()),delta_recall_OCT_minus_CFP=float(oo[m].mean()-cc[m].mean()),both_correct=int((cc&oo&m).sum()),CFP_only_correct=int((cc&~oo&m).sum()),OCT_only_correct=int((~cc&oo&m).sum()),both_wrong=int((~cc&~oo&m).sum()),fusion_correct=int((ff&m).sum()),fusion_recall=float(ff[m].mean()),corrected_vs_CFP=int((~cc&ff&m).sum()),new_errors_vs_CFP=int((cc&~ff&m).sum()),corrected_vs_OCT=int((~oo&ff&m).sum()),new_errors_vs_OCT=int((oo&~ff&m).sum()),A_one_correct_but_fusion_wrong=int(((cc^oo)&~ff&m).sum()),B_both_wrong_fusion_wrong=int((~cc&~oo&~ff&m).sum()),C_fusion_already_correct=int((ff&m).sum()),favored_OCT=int(((g[:,1]>g[:,0])&m).sum()),OCT_weight_mean=float(g[m,1].mean()),OCT_weight_median=float(np.median(g[m,1])),OCT_weight_min=float(g[m,1].min()),OCT_weight_max=float(g[m,1].max())))
    for i,rid in enumerate(ids):
        competitor=int(np.where(np.arange(4)==y[i],-np.inf,f[i]).argmax())
        cm=float(cf[i,y[i]]-cf[i,competitor]);om=float(oc[i,y[i]]-oc[i,competitor])
        cat='C_FUSION_ALREADY_CORRECT' if ff[i] else ('A_ONE_BRANCH_CORRECT_MISSED' if cc[i]^oo[i] else 'B_BOTH_BRANCHES_WRONG')
        row=dict(record_id=str(rid),split='val_repeated_development_only',label_eval_only=NAMES[y[i]],OCT_candidates=int(v['candidate_counts'][i]),CFP_pred=NAMES[cp[i]],OCT_pred=NAMES[op[i]],fusion_pred=NAMES[fp[i]],CFP_correct_eval_only=bool(cc[i]),OCT_correct_eval_only=bool(oo[i]),fusion_correct_eval_only=bool(ff[i]),case_type=cat,CFP_weight=float(g[i,0]),OCT_weight=float(g[i,1]),favored_branch='OCT' if g[i,1]>g[i,0] else ('CFP' if g[i,0]>g[i,1] else 'tie'),favored_branch_correct_eval_only=bool(oo[i] if g[i,1]>g[i,0] else cc[i]),branch_disagreement=bool(cp[i]!=op[i]),CFP_max_probability=float(cf_conf[i]),OCT_max_probability=float(oc_conf[i]),CFP_top2_probability_margin=float(cf_gap[i]),OCT_top2_probability_margin=float(oc_gap[i]),CFP_true_probability_eval_only=float(pc[i,y[i]]),OCT_true_probability_eval_only=float(po[i,y[i]]),fusion_true_probability_eval_only=float(pf[i,y[i]]),strongest_fusion_wrong_class_eval_only=NAMES[competitor],CFP_true_vs_wrong_logit_eval_only=cm,OCT_true_vs_wrong_logit_eval_only=om,both_negative_same_competitor_eval_only=bool(cm<0 and om<0),corrected_vs_CFP=bool(~cc[i]&ff[i]),new_error_vs_CFP=bool(cc[i]&~ff[i]),corrected_vs_OCT=bool(~oo[i]&ff[i]),new_error_vs_OCT=bool(oo[i]&~ff[i]))
        for c,cn in enumerate(NAMES):
            row['CFP_logit_'+cn]=float(cf[i,c]);row['OCT_logit_'+cn]=float(oc[i,c]);row['fusion_logit_'+cn]=float(f[i,c]);row['CFP_probability_'+cn]=float(pc[i,c]);row['OCT_probability_'+cn]=float(po[i,c]);row['fusion_probability_'+cn]=float(pf[i,c])
        casebook.append(row)
    assert int(cc.sum())==50 and int(oo.sum())==68 and int(ff.sum())==69
    assert sum(a['A_one_correct_but_fusion_wrong'] for a in diagnostics)==3 and sum(a['B_both_wrong_fusion_wrong'] for a in diagnostics)==7
    # Fixed descriptive associations only: no thresholds, selectors, fits or intervention.
    disagree=cp!=op;correct_disagree=(cc^oo);target=(cc&~oo)[correct_disagree].astype(float)
    features={'CFP_weight':g[:,0], 'CFP_minus_OCT_max_probability':cf_conf-oc_conf,'CFP_minus_OCT_top2_probability_margin':cf_gap-oc_gap}
    associations={}
    for name,values in features.items():
        rho=float(spearmanr(values[correct_disagree],target).statistic)
        associations[name]=dict(spearman_rho=rho,records=int(correct_disagree.sum()),CFP_only_correct=int(target.sum()),OCT_only_correct=int((1-target).sum()),conditioning='posthoc subset exactly one branch correct; label not an inference input',caveat='same79 repeated development; no p value, threshold, selection rule or generalization claim')
    confidence={}
    for name,corr,conf,gap in [('CFP',cc,cf_conf,cf_gap),('OCT',oo,oc_conf,oc_gap)]:
        confidence[name]={}
        for state,mask in [('correct',corr),('wrong',~corr)]:
            confidence[name][state]=dict(max_probability=summary(conf[mask]),top2_probability_margin=summary(gap[mask]))
    # Keep source-specific file qualification attached, never promote train cache to OOF.
    for item in INV:
        if item['path']!='NOT_AVAILABLE':
            if item['split']=='val': item['alignment']='79 formal ID/label order verified for numerical source; non-current candidate files inventory only'
            elif item['path']==str(LAY/'train_per_OCT_CLS.npz'):item['alignment']='610 unique formal train IDs/labels/offsets verified; in-sample, no two-branch outputs'
            else:item['alignment']='952 per-view logits; ordered generator trace to train CLS; no standalone record IDs; not suitable as paired record-level output'
    for p,info in INPUTS.items():
        if any(a['path']==p for a in INV):continue
        INV.append(dict(path=p,SHA256=info['SHA256'],array_key='N/A',shape='N/A',dtype='N/A',split='source_or_provenance',availability='AVAILABLE',prediction_kind=info['role'],current_baseline_qualification='READ_ONLY_EVIDENCE',alignment='N/A',checkpoint_SHA256=src['checkpoint_SHA256'],source_note='actual input read/hash; no model execution'))
    # Full precision outputs, plus no invented missing-data rows in diagnostics.
    writecsv('source_inventory.csv',INV);writecsv('classwise_reliability_diagnostics.csv',diagnostics);writecsv('classwise_route_casebook.csv',casebook)
    def link(rel,title,line=None):return f'[{title}]({(ROOT/rel).as_posix()}{":"+str(line) if line else ""})'
    class_table='\n'.join(f"|{a['class_name']}|{a['N']}|{a['CFP_correct']}|{100*a['CFP_recall']:.4f}%|{a['OCT_correct']}|{100*a['OCT_recall']:.4f}%|{100*a['delta_recall_OCT_minus_CFP']:+.4f}pp|{a['both_correct']}|{a['CFP_only_correct']}|{a['OCT_only_correct']}|{a['both_wrong']}|{a['fusion_correct']}|" for a in diagnostics)
    assoc_table='\n'.join(f"|{name}|{a['spearman_rho']:+.6f}|{a['records']}（4 CFP独有正确/22 OCT独有正确）|" for name,a in associations.items())
    conf_table='\n'.join(f"|{name}|{state}|{a['max_probability']['N']}|{a['max_probability']['min']:.6f} / {a['max_probability']['median']:.6f} / {a['max_probability']['max']:.6f}|{a['top2_probability_margin']['min']:.6f} / {a['top2_probability_margin']['median']:.6f} / {a['top2_probability_margin']['max']:.6f}|" for name,gp in confidence.items() for state,a in gp.items())
    report=f'''# EI类别级模态可靠性瓶颈只读审计

时间：{START_ISO}。**最终决策：INCONCLUSIVE。** 当前均值基线保留；不实现类别可靠性残差路由、不训练、不做新前向。

## 1. 必须区分的三项结论

1. **结构事实已确认**：原路由每个样本输出两个权重，四类共享，不能对同一样本的不同疾病分数列分别配置模态权重。“全局”只能指类别维共享，**不是所有样本共用同一固定权重**。
2. **开发集错分已确认**：79例中3例一分支正确却未被融合纠正；另7例两分支都错。前者是真实预测错分，不是仅概率变化，但不能由此证明根因就是缺少类别权重。
3. **类别级可靠性瓶颈尚未确认**：当前权威mean资源缺训练集完整双分支与route；没有配套全链路OOF或未反复开发的独立评价；患者身份也未核实。按本任务判定规则，必须INCONCLUSIVE，不能晋级SUPPORTED，也不能据缺失证据宣称此方法无效。

## 2. 实际源码与融合公式

{link('nets/ei_fusion.py','EIFusion',52)}52–62创建跨模态MLP、两路Linear768→4和Linear1536→2的最终route。第一阶段CLS在74行选出；83–90行经对侧投影成为INT prompt，100–102行送入第二阶段。两路768维第二阶段CLS均已接收对侧第一阶段信息。

因此本报告一律称`z_C,z_O`为**经过跨模态交互的CFP/OCT分支分数**，不视作相互独立的纯单模态证据。

105–112行：每图Transformer/INT/MSRA/norm后的token在I维均值，CLS进入原线性头，得到`z_C,z_O∈R^(B×4)`。119–126行两路CLS拼接成`[B,1536]`，经原route产生`r∈R^(B×2)`，`w=Softmax_modalities(r)`。128–130行最终为：

`z_fuse[i,c] = w_C[i] z_C[i,c] + w_O[i] z_O[i,c]`，`w_C+w_O=1`。

原融合混的是**logits**，不是先Softmax后的两路概率。分类用最终logits的argmax；本轮查看分支置信度时才各自对四类logits做稳定Softmax。route的Softmax在模态维，分类概率的Softmax在类别维，不可混用。两原头各输入768、输出4；route输入1536、输出2，权重广播为`[B,2,1]`。

{link('nets/base_net.py','BaseNetWithFC',21)}21–62说明第一阶段token及I维max；{link('data/dataset.py','dataset.py',190)}190–201是历史train随机1张、eval排序首张。当前{link('reproduction/ei_oct_multi_instance_zero_train_20261025/frozen_mean_probe_v3.py','权威mean接入',133)}133–168保持第一阶段首图，逐候选提取第二阶段post-norm CLS，再取同记录均值；这不是INT本身。MSRA实际代码{link('reproduction/smsa_patch_adapter.py','MSRA',68)}68–89只在第二阶段最后block前对patch残差增强，CLS/register/INT保留；原分类头和route保持。

### 梯度、辅助目标和冻结

ei_fusion.py124的`route_feature.detach()`阻止route输入梯度回到特征；129的`out_scores.detach()`阻止最终融合CE训练分支头/特征，但不妨碍融合CE更新route本身。{link('nets/processor.py','ProcessorEI',188)}188–213：原融合CE系数1、两路第一阶段辅助CE各0.3、第二阶段各1、route NLL0.1；监督目标为`argmin([CE_CFP×1, CE_OCT×0.001])`，由当前配置快照确认。

原EI可训练时route收到融合CE+NLL，分支主要由辅助CE训练；INT投影经目标第二阶段辅助CE有梯度。当前选中基线来自冻结原EI、只训练198016个MSRA参数的路线，原route/头已冻结；本轮所有参数都不加载或更新。mean推理并不自动重新校准旧route。

这提供了可能不匹配的设计线索，不能称实现错误、不能未经新证据重复解除detach；历史441步接通未通过，局部梯度不代表当前全部目标普遍冲突。

## 3. 数据来源与资格门槛

原checkpoint SHA：`{src['checkpoint_SHA256']}`，完整状态历史hash：`{src['state_SHA256']}`。完整大权重本轮未读取，仅据来源回执、原头导出件及实际缓存交叉核验；没有声称当前重新核验服务器权重。

- 权威`layout_consistent_run/val_per_OCT_CLS.npz`：79个正式ID/标签、offset80、候选134、末层CLS以及原single/mean最终logits；SHA与已有清单相符。
- 权威train缓存：610唯一记录、952张OCT CLS、offset611，含最终logits，但**没有记录级CFP原logits、记录级均值OCT原logits或两模态route**。它是使用已训练模型产生的训练内资源，不是OOF。
- 直接关联的`ei_oct_deep_evidence_audit_20261025/native_val_components.npz`含所需两分支、route及最终分数；不是另一个实验模型。其生成代码仅用当前checkpoint导出的原头/route和权威特征，保存的mean_final与权威mean_logits逐值相等；又与首图敏感性A条件的两路分数和route逐值相等。ID/标签、顺序与正式val anno全部相等。
- 该native缓存是历史原头算术回放，**不是另一次原模型完整前向**；其原生BF16分支分数转float32保存，route/final为float32。dtype与历史回执相符。本轮只读这些已保存数组，不重新运行任何头或route。
- `native_train_per_view_OCT.npz`仅有952张逐图OCT logits、没有独立记录ID字段，也没有CFP或route，不能冒充610条记录级双分支预测，更不能直接平均数值冒充原生mean头结果。
- ABMIL0与147、敏感性B均列入来源清单，明确排除作为当前mean的新数据。A是同一批79例的来源交叉核验，不是新增独立样本。
- 训练/验证记录ID不交叉已复核；这不能证明患者独立。未发现本任务范围内可信的配套OOF、独立未用评价或患者—眼—visit映射。

source_inventory逐数组记录真实路径、SHA、键、shape、dtype、资格和缺失字段。NOT_AVAILABLE是核查结果，不是伪造文件路径。旧readout清单自引用空hash问题保持原样，仅其正确非自引用payload用于核验。

## 4. 允许执行的分析及其边界

**第三阶段数据资格对“确认瓶颈”不通过。** 下列两张CSV仅因79例开发预测的来源与对齐已核验而生成，标明`EXPLORATORY_NOT_BOTTLENECK_VALIDATION`，用于完整披露已有观察；没有训练集稳定性分析、没有独立验证或新规则评价。不是用验证集替代缺失训练数据。

### 分类别分支表现

|真类|N|CFP正确|CFP召回|OCT正确|OCT召回|Δ=OCT−CFP|两路对|仅CFP对|仅OCT对|两路错|融合正确|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{class_table}

四类Δ全部为正。数值大小不同，但当前没有类别出现CFP整体召回超过OCT。它不支持直接设计“该病种统一更信CFP”的规则；也不排除类别分数校准或样本相关可靠性存在问题。每类20/20/20/19、单个记录改变约5或5.263pp，患者/重复检查未知，不能把这一个检查点的差异称为稳定类别规律。

融合相对CFP纠正{int((~cc&ff).sum())}例、新增{int((cc&~ff).sum())}例；相对OCT纠正{int((~oo&ff).sum())}例、新增{int((oo&~ff).sum())}例。两路都对46、仅CFP对4、仅OCT对22、两路均错7。融合保留全部68例OCT正确，并恢复1例CFP独有正确，合计69/79。

### A/B/C的具体边界

- A：3例一分支正确却融合仍错，均为CFP对而OCT错，分属dry4671-l、PCV4713-l、wet4722-r。属于有正确分支分数未转成最终纠错，不证明可无标签识别，也不证明必须类别路由。
- B：7例两路头都错，不能把它们统一称为路由没利用正确分支。5例对同一错误竞争类的真类边际均负；在固定两头下任何非负、类别共享的模态标量组合仍负，普通路由不能纠正该比较。
- C：69例融合已正确，其中22例只有OCT正确，需要保护；1例仅CFP正确的dry5174-l已被原融合纠正，其OCT权重仍约0.958。它是“偏重OCT就一定遗漏CFP”的反例。

全部79例均偏向OCT（OCT权重>CFP），偏向分支正确68例、错误11例，其中1例已被小权重CFP纠正。最终10例错误=A3+B7。casebook完整保留成功与失败，没有只挑3个遗漏。

## 5. 推理可得信息能否识别修正方向？

我们只对已存logits计算最大概率、top2概率差、两路预测分歧与原权重；真实标签仅在带`eval_only`字段中计算正确性和边际，没有作为任何路由输入。未测试最大置信度选路、未搜索阈值、未拟合权重或分类器。

|分支|事后正确性|N|最大概率 min / median / max|top2概率差 min / median / max|
|---|---|---:|---|---|
{conf_table}

这些描述展示分数与错误的关系，但置信度不是临床可靠性标签；正确和错误范围的重叠、类别混合及已反复开发的样本都限制解释。分歧不等于已知应该信哪一路。

下面对“恰好一路正确”的26例做固定、未拟合的Spearman描述：目标为事后CFP独有正确，输入分别是原CFP权重、两路最大概率差、两路top2间隔差。这一子集的确定本身依赖事后标签，仅用于解释，**不可作为部署筛选条件**。

|推理可得量|Spearman rho|样本组成|
|---|---:|---|
{assoc_table}

无p值、无阈值、无选择器，没有从相关系数推出可泛化修正。4个CFP独有正确只是极小正例组；按真实类别再分后更少，不能证明一个类别级可靠性函数可学习或可稳定保住PCV。**第三个最终问题的答案是：有可复核的开发集关联描述，但没有可信的识别/修正能力验证。**

## 6. 缺失资源及为什么阻止SUPPORTED

|缺失项|所需字段|阻断作用|
|---|---|---|
|当前mean训练记录CFP分支与OCT均值分支输出|610条ID、标签、两路4 logits、固定类别顺序、checkpoint/source/生成记录|无法核对训练阶段的模态差异与验证观察是否一致；逐图OCT不能替代|
|当前mean训练route|每记录2权重或原route logits、同一批次分支来源|无法验证训练时route行为与分支正确性的关系，不能凭val代入推断训练目标|
|可靠训练外配套预测/独立留出|两路全链路没有使用对应留出记录的训练与选点清单|当前79反复开发不能独立验证相关性或候选收益；旧训练内缓存不能改名OOF|
|患者—眼—检查映射|可靠覆盖正式记录的patient/eye/visit关系|仅记录ID不重合不能证明患者独立；不能猜文件名|

需要先补可追溯来源与评价安排，再决定是否值得新的研究。新训练内缓存即使补齐，也不能自动变独立评价；本轮不自动前向补齐，更不创建OOF训练任务。没有指定额外学习率、阈值、类别权重或模块。

## 7. 五个问题的明确回答

1. **有代码可确认的类别共享表达限制**：同一记录四类共用2个权重。但这是架构约束，不等于已证实性能瓶颈。
2. **存在真实错分观察，尚未归因**：A类3例正确分支证据未被转成纠错；其余7例两路都错。不能把所有错分归因于类别路由。
3. **推理信息可算但识别能力未证实**：只有79例描述性分数/权重关联；无可靠训练外复现，不足以产生修正规则。
4. **需要补齐预测资源和独立评价**：训练双分支/route缺失，OOF和患者独立性未知，当前资料不足以支持可信进一步效果验证。
5. **INCONCLUSIVE**：数据资格门槛未通过。不是SUPPORTED，也不是证明该方向无效；本轮停止，不实现类别级可靠性残差路由。

## 8. 执行与完整性

新目录仅保存本报告、来源清单、4行探索性逐类CSV、79行病例CSV、执行日志和实际审计脚本。所有读取的原输入SHA在execution_log中前后复核；无训练、反向、优化器、新模型/原头前向、GPU、Test、原图、依赖安装、下载或服务器操作。完整远程模型仅通过已有回执追溯，本轮未重新读取，不冒充服务器端新核验。

已按信源、逻辑及未证实事项串行自审；所有本轮数值来自直接读取的原始数组，而非复用上次汇总CSV。到此停止。
'''
    (OUT/expected_outputs[0]).write_text(report,encoding='utf-8')
    after={p:sha(Path(p)) for p in INPUTS};assert all(a==INPUTS[p]['SHA256'] for p,a in after.items())
    log=dict(started_at=START_ISO,completed_at=datetime.datetime.now().astimezone().isoformat(),wall_seconds=time.perf_counter()-START,command=[sys.executable,*sys.argv],exit_status=0,decision='INCONCLUSIVE',stop_reason='No complete current-mean train two-branch/router predictions; no qualified paired OOF/independent patient evaluation;79 validation is repeatedly developed',
      stages={'static_source':'PASS','current_mean_val_source_alignment':'PASS','training_complete_evidence':'NOT_AVAILABLE','independent_evidence':'NOT_AVAILABLE','stage3_confirmatory_bottleneck_verification':'NOT_RUN','stage3_exploratory_val_description':'COMPLETED_WITH_LIMITATION','stage4_decision':'INCONCLUSIVE'},
      source_checkpoint={'SHA256':src['checkpoint_SHA256'],'remote_current_rehash':'NOT_RUN','basis':'existing matching receipts, source hashes, saved native exact replay and current A arrays'},
      inputs=[dict(path=p,SHA256_before=a['SHA256'],SHA256_after=after[p],unchanged=True,role=a['role']) for p,a in INPUTS.items()],schema_inventory=DETAILS,
      numerical_array_keys_decoded={str(LAY/'val_per_OCT_CLS.npz'):['ids','labels','offsets','candidate_counts','mean_logits','single_logits'],str(LAY/'train_per_OCT_CLS.npz'):['ids','labels','offsets','candidate_counts'],str(DEP/'native_val_components.npz'):['ids','labels','mean_cfp','mean_oct','mean_route','mean_final','single_final'],str(ST/'_run/A_B_outputs.npz'):['ids','labels','A_logits','A_second_scores_0','A_second_scores_1','A_route']},
      arrays_not_substituted=['ABMIL147','sensitivity B','inconsistent first-run cache','old DeMo outputs'],missing=missing,alignment={'native_val_to_authoritative_mean_exact':True,'native_to_sensitivity_A_components_exact':True,'val_formal_ID_labels_order_exact':True,'train_formal_unique_ID_labels_offsets_exact':True,'train_val_record_disjoint':True,'patient_independence':'NOT_VERIFIED'},
      descriptive_results={'classwise':diagnostics,'inference_feature_associations':associations,'confidence_correct_wrong_groups':confidence,'both_negative_common_competitor_errors':[r['record_id'] for r in casebook if not r['fusion_correct_eval_only'] and r['both_negative_same_competitor_eval_only']]},
      no_operations={'training':True,'backward':True,'optimizers':True,'model_or_head_forward':True,'GPU':True,'Test':True,'parameter_or_threshold_fit':True,'historical_mutation':True,'raw_image_access':True,'server_operations':True},
      notes=['Classwise diagnostics are populated descriptive val outputs only, not evidence that complete training/independent gate passed','Spearman uses fixed continuous observables; no p values or prediction rules; posthoc selected subgroup is label-dependent and not deployable','readout manifest self-reference legacy bug excluded, existing payload hashes remain unchanged'],errors=ERRORS,
      serial_self_review={'source':'PASS original arrays/hash/calls, no version substitution','logic':'PASS class shared is not global fixed; all delta positive not stable class preference; source limitations force INCONCLUSIVE','unverified':'PASS no train reliability, patient independent, causal mechanism or classifier improvement claim'})
    (OUT/'execution_log.json').write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(decision='INCONCLUSIVE',classwise=diagnostics,associations=associations,output=str(OUT),inputs_unchanged=True),ensure_ascii=False))

if __name__=='__main__':main()
