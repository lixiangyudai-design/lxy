"""Read-only CE-target attribution on authenticated saved122 scores. No model."""
from pathlib import Path
import sys,json,csv,hashlib,time,datetime
sys.dont_write_bytecode=True
import numpy as np
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
SRC=ROOT/'reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified'
START=time.monotonic();INPUTS={}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for data in iter(lambda:f.read(8*1024*1024),b''):h.update(data)
    return h.hexdigest()
def text(p):
    INPUTS[str(p)]=sha(p);return p.read_text(encoding='utf-8-sig')
def read(p):return json.loads(text(p))
def save(name,x):
    with (HERE/name).open('x',encoding='utf-8') as f:
        if isinstance(x,str):f.write(x)
        else:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvsave(name,rows):
    with (HERE/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ce64(a,y):
    a=a.astype(np.float64);m=a.max(1)
    return m+np.log(np.exp(a-m[:,None]).sum(1))-a[np.arange(len(y)),y]
def probabilities(a):
    a=a.astype(np.float64);q=np.exp(a-a.max(1,keepdims=True));return q/q.sum(1,keepdims=True)
def group_names(fp,op,y):
    return np.where((fp==y)&(op==y),'both_correct',np.where((fp==y)&(op!=y),'CFP_only_correct',np.where((fp!=y)&(op==y),'OCT_only_correct','both_wrong')))

def main():
    torch.set_num_threads(4);torch.set_grad_enabled(False)
    assert not torch.cuda.is_initialized()
    protocol=read(SRC/'protocol_locked.json');split=read(SRC/'split_locked.json')
    receipt=read(SRC/'verified_download/export_completed.json');complete=read(SRC/'completion_verified.json')
    init=read(SRC/'verified_download/stages/EI/initialization.json')
    msra=read(SRC/'verified_download/stages/MSRA/initialization.json')
    cfg=init['config'];tp=cfg['training_params'];gap=np.array(tp['prior_gaps'],dtype=np.float32)
    assert tp['route_sup']=='ce' and gap.tolist()==np.array([1,.001],np.float32).tolist()
    assert tp.get('route_loss_impl','nll')=='nll' and tp['route_sup_loss_weight']==.1
    assert tp['mm_loss_weight']==1 and tp['modality_idx']==[0,1]
    assert msra['trainable_names'] and all(n.startswith('smsa_adapters.') for n in msra['trainable_names'])
    rels=['nets/processor.py','nets/ei_fusion.py','nets/models.py','data/dataset.py']
    for rel in rels:
        text(ROOT/rel);assert INPUTS[str(ROOT/rel)]==protocol['code_SHA256'][rel]
    export_source=SRC/'export_and_diagnose.py';text(export_source)
    assert sha(export_source)==read(SRC/'verified_download/runtime_verified.json')['execution_code_SHA256']['export_and_diagnose.py']
    training_header=text(SRC/'verified_download/stages/EI/training_loss.csv').splitlines()[0]
    text(SRC/'verified_download/stages/EI/completed.json')
    text(SRC/'verified_download/stages/MSRA/completed.json')
    labels={}
    for line in text(SRC/'collections/heldout122/anno.txt').splitlines():
        rid,c=line.rsplit('\t',1);labels[rid]=c
    p=SRC/'verified_download/heldout122_outputs.npz';INPUTS[str(p)]=sha(p)
    assert INPUTS[str(p)]==receipt['output_SHA256']
    with np.load(p,allow_pickle=False) as f:z={k:f[k].copy() for k in f.files}
    names=protocol['class_order'];y=z['labels'];ids=z['ids']
    assert names==['no_amd','dry_amd','pcv','wet_amd']
    assert ids.tolist()==split['holdout_ids'] and not(set(ids)&set(split['fit_ids']))
    assert [labels[i] for i in ids]==[names[int(t)] for t in y]
    assert len(y)==122 and np.bincount(y,minlength=4).tolist()==[31,4,29,58]
    offsets=z['offsets'];assert len(offsets)==123 and np.array_equal(np.diff(offsets),z['counts'])
    assert offsets[-1]==len(z['OCT_per_view_logits'])==194
    CF=z['CFP_logits'];R=z['route'];predF=CF.argmax(1);pref=R.argmax(1)
    assert np.all(pref==1)
    assert np.array_equal((np.stack([CF,z['OCT_mean_logits']],1)*R[:,:,None]).sum(1),z['new_EI_MSRA_mean'])
    contexts=[('first_OCT_postMSRA',z['OCT_per_view_logits'][offsets[:-1]],False),
        ('mean_OCT_postMSRA',z['OCT_mean_logits'],True),('corrected_OCT_postMSRA',z['OCT_corrected_logits'],True)]
    cf_ce=F.cross_entropy(torch.from_numpy(CF),torch.from_numpy(y),reduction='none').numpy()
    assert not torch.cuda.is_initialized()
    record_rows=[];summary_rows=[];precision=[];stored={}
    for kind,O,route_available in contexts:
        oc_ce=F.cross_entropy(torch.from_numpy(O),torch.from_numpy(y),reduction='none').numpy()
        costs=np.stack([cf_ce,oc_ce],1);scaled=costs*gap[None]
        unscaled=costs.argmin(1);target=scaled.argmin(1)
        exact_targets=torch.argmin(torch.from_numpy(costs.T.copy())*torch.from_numpy(gap[:,None]),dim=0).numpy()
        assert np.array_equal(exact_targets,target)
        double=np.stack([ce64(CF,y),ce64(O,y)],1)
        raw64=double.argmin(1);target64=(double*np.array([1,.001])[None]).argmin(1)
        precision.append(dict(context=kind,CPU_FP32_vs_float64_raw_target_disagreements=int((unscaled!=raw64).sum()),
            CPU_FP32_vs_float64_scaled_target_disagreements=int((target!=target64).sum()),
            max_unscaled_loss_abs_difference=float(np.abs(costs.astype(float)-double).max()),
            numpy_vs_torch_CPU_FP32_targets_exact=True,original_CUDA_training_replay='NOT_RUN'))
        predO=O.argmax(1);groups=group_names(predF,predO,y);pf=probabilities(CF);po=probabilities(O)
        only_one=(predF==y)^(predO==y);right=np.where(predF==y,0,1)
        for i,rid in enumerate(ids):
            row=dict(context=kind,record_id=str(rid),true_class=names[int(y[i])],OCT_candidates=int(z['counts'][i]),
                CFP_prediction=names[int(predF[i])],OCT_prediction=names[int(predO[i])],evidence_group=str(groups[i]),
                CFP_true_probability=float(pf[i,y[i]]),OCT_true_probability=float(po[i,y[i]]),
                CFP_CE_CPU_FP32=float(cf_ce[i]),OCT_CE_CPU_FP32=float(oc_ce[i]),
                scaled_CFP_cost=float(scaled[i,0]),scaled_OCT_cost=float(scaled[i,1]),
                target_without_asymmetric_prior=['CFP','OCT'][int(unscaled[i])],target_with_recorded_prior=['CFP','OCT'][int(target[i])],
                prior_changed_target=bool(unscaled[i]!=target[i]),
                exactly_one_branch_correct=bool(only_one[i]),
                raw_target_selects_correct_branch=bool(unscaled[i]==right[i]) if only_one[i] else 'NOT_APPLICABLE',
                scaled_target_selects_correct_branch=bool(target[i]==right[i]) if only_one[i] else 'NOT_APPLICABLE',
                observed_mean_route_CFP=float(R[i,0]),observed_mean_route_OCT=float(R[i,1]),
                corresponding_route_available=route_available,
                actual_corresponding_route_preference=['CFP','OCT'][int(pref[i])] if route_available else 'NOT_AVAILABLE_SINGLE_ROUTE',
                scaled_target_vs_route_agreement=bool(target[i]==pref[i]) if route_available else 'NOT_AVAILABLE_SINGLE_ROUTE',
                target_scope='Hypothetical formula application to postMSRA eval scores; not actual historical training labels')
            record_rows.append(row)
        subsets=[('all',np.ones(len(y),bool))]+[(g,groups==g) for g in ['CFP_only_correct','OCT_only_correct','both_correct','both_wrong']]+[(c,y==j) for j,c in enumerate(names)]
        for label,take in subsets:
            ambiguous=take&only_one
            summary_rows.append(dict(context=kind,group=label,n=int(take.sum()),
                raw_target_CFP=int((take&(unscaled==0)).sum()),raw_target_OCT=int((take&(unscaled==1)).sum()),
                scaled_target_CFP=int((take&(target==0)).sum()),scaled_target_OCT=int((take&(target==1)).sum()),
                prior_changed_F_to_O=int((take&(unscaled==0)&(target==1)).sum()),
                prior_changed_O_to_F=int((take&(unscaled==1)&(target==0)).sum()),
                exactly_one_correct=int(ambiguous.sum()),raw_target_correct_on_disagreement=int((ambiguous&(unscaled==right)).sum()),
                scaled_target_correct_on_disagreement=int((ambiguous&(target==right)).sum()),
                observed_route_CFP=int((take&(pref==0)).sum()) if route_available else 'NOT_AVAILABLE',
                observed_route_OCT=int((take&(pref==1)).sum()) if route_available else 'NOT_AVAILABLE',
                scaled_target_matches_observed_route=int((take&(target==pref)).sum()) if route_available else 'NOT_AVAILABLE'))
        stored[kind]=dict(groups=groups,target=target,raw=unscaled)
    assert all(r['CPU_FP32_vs_float64_raw_target_disagreements']==r['CPU_FP32_vs_float64_scaled_target_disagreements']==0 for r in precision)
    csvsave('逐记录监督目标与路由对照.csv',record_rows)
    csvsave('分组与分类别监督归因.csv',summary_rows)
    csvsave('精度复核.csv',precision)
    cases=[r for r in record_rows if r['context']=='mean_OCT_postMSRA']
    csvsave('CFP独有纠错九例.csv',[r for r in cases if r['evidence_group']=='CFP_only_correct'])
    csvsave('OCT独有保护八例.csv',[r for r in cases if r['evidence_group']=='OCT_only_correct'])
    csvsave('两路共同错误十三例.csv',[r for r in cases if r['evidence_group']=='both_wrong'])
    base=next(r for r in summary_rows if r['context']=='mean_OCT_postMSRA' and r['group']=='all')
    nine=[r for r in cases if r['evidence_group']=='CFP_only_correct'];bad=[r for r in nine if r['target_with_recorded_prior']=='OCT']
    counter=[r for r in nine if r['target_with_recorded_prior']=='CFP']
    assert len(nine)==9 and len(bad)==7 and len(counter)==2
    assert base['raw_target_CFP']==63 and base['scaled_target_OCT']==119
    conclusions=dict(state='FORMULA_AND_SAVED_OUTPUT_ARITHMETIC_VERIFIED',actual_training_history='NOT_AVAILABLE',
        context='postMSRA fixed122, mean baseline',formula='argmin(CE_CFP,0.001*CE_OCT)',
        raw_target_counts=dict(CFP=63,OCT=59),scaled_target_counts=dict(CFP=3,OCT=119),changed_F_to_O=60,
        CFP_only_correct_cases=9,prior_overrides_correct_CFP_in=7,scaled_target_already_F_but_actual_route_O=2,
        observed_route_prefers_OCT=122,actual_OCT_route_mean=float(R[:,1].mean(dtype=np.float64)),
        source_design_bias='CONFIRMED_ASYMMETRIC_SUPERVISION_RULE',historical_degradation_root_cause='NOT_IDENTIFIED_UNIQUELY',
        original_CUDA_training_precision_replay=False,new_module_recommended=False,new_training_started=False)
    save('findings.json',conclusions)
    availability=[
        dict(item='Current postMSRA mean/corrected branch scores and route',status='VERIFIED_AVAILABLE',reason='Saved122 NPZ, source receipts and export hooks matched'),
        dict(item='PostMSRA first OCT branch scores',status='VERIFIED_AVAILABLE',reason='OCT_per_view_logits[offsets[:-1]], unchanged CFP asserted in exporter'),
        dict(item='Corresponding single-image route weights',status='NOT_AVAILABLE',reason='NPZ contains route only for mean readout; no inferred replacement used'),
        dict(item='Original preMSRA EI branch scores',status='NOT_AVAILABLE',reason='Only fused new_EI_single stored; cannot decompose two branches uniquely'),
        dict(item='488 training-record per-step CE, route targets and route weights',status='NOT_AVAILABLE',reason='Actual training log header: '+training_header),
        dict(item='Actual historical counterfactual training without prior',status='NOT_RUN',reason='Would require a separately fixed matched training control'),
        dict(item='Patient-independent generalization',status='UNKNOWN',reason='No reliable patient mapping;122 already used in development')]
    csvsave('证据可用性与缺失项.csv',availability)
    report=f'''# 原EI路由监督只读归因报告

## Material Passport
状态：源码公式与已保存输出的算术复算VERIFIED；历史训练因果归因未完成。使用academic-research-suite实验核验流程。仅本机读取既有源码和122条缓存，不运行模型、不求梯度、不更新参数、不访问Test或79例，不拟合新权重。

## 核心结论
当前规则具有明确的OCT非对称先验：先比较分类损失，再将OCT损失乘以0.001。对当前固定122例套用该规则，监督目标为CFP3例、OCT119例；不施加该非对称乘数的原始CE比较为CFP63例、OCT59例，有60例从CFP目标变为OCT目标。

9例CFP正确而OCT错误中，7例被该乘数改为监督OCT；另外2例即使监督已经偏向CFP，实际路由仍偏OCT。现有证据直接支持“规则本身具有强OCT倾向”，但不能把终点OCT偏重或历史退化全部归因于它。

## 真实源码与公式
- `{ROOT/'nets/processor.py'}:163`：按模态键排序。配置modality_idx=[0,1]，对应CFP、OCT。
- 同文件172—173行：prior_gaps构造成[2,1]张量，实际配置[1,0.001]。
- 同文件190—196行：逐模态CE，再乘prior_gaps，沿模态维argmin并detach。
- 同文件9—14、166、202行：route_sup='ce'描述目标生成；实际route_loss_impl未显式覆盖，默认为nll，即−log(w_target+1e−8)，权重0.1。不是据字符串猜测的二次Softmax CE。
- 同文件203—214行：融合CE权重1，第一阶段辅助权重0.3、第二阶段辅助权重1。
- `{ROOT/'nets/ei_fusion.py'}:123—130`：路由输入[B,1536]先detach，Linear输出[B,2]并Softmax；两路[B,4]分数detach后，用同一组模态权重加权四类logits。融合CE能更新路由参数，但不能沿这些detach更新分支；辅助损失另行优化分支。

记ℓ_F=CE(s_F,y)、ℓ_O=CE(s_O,y)，则目标t=argmin(ℓ_F,0.001ℓ_O)。CFP只有在ℓ_F≤0.001ℓ_O时才获选（相等时argmin首项）；这等价于p_F(y)≥p_O(y)^0.001。比如OCT真类概率0.05时，CFP真类概率约需超过99.7009%才满足门槛。它是比较CE的门槛，**不是**直接将OCT推理权重设为1000倍。

## 数值结果
以下是当前postMSRA均值读出的事后诊断，不是488训练记录的历史目标。

|组别|样本数|原始CE目标CFP/OCT|乘先验后目标CFP/OCT|实际路由倾向CFP/OCT|
|---|---:|---:|---:|---:|
'''
    for r in summary_rows:
        if r['context']=='mean_OCT_postMSRA' and r['group'] in ['all','CFP_only_correct','OCT_only_correct','both_correct','both_wrong']:
            report+=f"|{r['group']}|{r['n']}|{r['raw_target_CFP']}/{r['raw_target_OCT']}|{r['scaled_target_CFP']}/{r['scaled_target_OCT']}|{r['observed_route_CFP']}/{r['observed_route_OCT']}|\n"
    report+='''
原始CE目标在本批17例“一路正确、一路错误”的样本中均选中正确分支；这需要真实标签才能计算，是事后监督适配性描述，不能当成推理时可用的选择器，也不能把它的选择结果写成新方法成绩。全部122例以及三种读出上下文均已保存，不只报告9例有利纠错。

## 关键反例与例证
'''
    dry=next(r for r in nine if r['true_class']=='dry_amd')
    report+=f"- {dry['record_id']}：CFP预测dry、OCT预测wet。两路CE分别为{dry['CFP_CE_CPU_FP32']:.6f}和{dry['OCT_CE_CPU_FP32']:.6f}，原始损失较小的是CFP；但OCT乘0.001后仅{dry['scaled_OCT_cost']:.6f}，监督目标变为OCT。实际均值路由OCT权重{dry['observed_mean_route_OCT']:.6f}。\n"
    for r in counter:
        report+=f"- 反例 {r['record_id']}：CFP正确、OCT错误，乘先验后的目标仍为CFP，实际OCT权重却为{r['observed_mean_route_OCT']:.6f}。仅删除先验是否能修复这类实际选择，现有数据无法确定。\n"
    report+='''
8例OCT独有正确中，原始及加先验目标均指向OCT。13例两路共同错误不能靠“挑对其中一路”纠正；目标切换不等于产生新的正确类别证据。当前融合损失与路由监督共同训练路由，终点关系不能仅用监督目标频数解释。

## 精度与真实调用边界
1. NumPy FP64 CE与CPU PyTorch FP32 CE双路复算，三种读出的原始与缩放目标索引均完全一致。没有执行模型层、CUDA前向、backward或优化器更新；不能把这一检查称为原CUDA BF16训练轨迹逐值回放。
2. first_OCT_postMSRA来自每条offset首个逐图分数，更接近原单图输入位置；mean和corrected是实际当前下游读出。三者目标计数相同，但分歧组成员和数量并非完全相同，表格分别提供，不拼接版本。
3. 缓存只有均值路径route；没有单图route，故单图的路由匹配结果标记NOT_AVAILABLE，未用均值route冒充。
4. 这些分支已受MSRA影响，不能当作原EI第1911步、MSRA训练前的两路输出。MSRA训练前的EI状态在此缓存中仅保存融合总分，无法唯一反解两路分支分数。
5. 122例被本轮所有任务训练阶段排除，因此本次监督目标只是“将公式用于固定输出”的假设诊断。488例训练日志未保存逐步分支CE、路由目标或权重，实际训练期OCT目标占比NOT_AVAILABLE。
6. MSRA阶段仅smsa_adapters可训练，原路由参数冻结；不能说MSRA阶段用这些诊断标签训练了路由。当前分支是经过INT交互的分支，不能称为相互独立的单模态证据。

## 事实、解释与下一步
已证实：非对称监督公式；63/59变3/119的终点目标重算；7例正确CFP证据被目标覆盖；2例目标与实际路由反例；原路由平均OCT权重约0.9708。

合理解释：这个先验可能鼓励OCT偏重，并妨碍利用部分CFP纠错。但这是研究假设，不是实际退化唯一根因；不能据此认定作者实现错误。实际路由还受融合CE、特征/线性路由表达、训练历程与输入变化影响。

下一项最有针对性的受控验证应是**原路由监督对照**，先于添加第三网络：在同一上游、同一初始化、同一训练和评价安排下，仅比较现行非对称先验与原始CE目标生成，保留融合CE等其余项。必须以相同预算的原规则继续训练对照区分“多训练了一段”与“监督规则变化”。这只是原路由机制的因果验证方向，不自动构成第三创新。

若未来执行，需要本轮同一上游对应的488训练侧冻结分数/特征及固定评价职责；当前缓存只含122，不能将其用于新路由训练后又用于评价。本轮不提取缺失缓存，不设新学习率/步数，不开始训练，不输出新的融合预测。验证若没有兼顾CFP纠错与OCT保护，便不能认定删除先验已经解决问题。

现有122例已参与历史开发，dry仅4例，患者身份映射缺失。所有结果均为探索性机制诊断，不是独立泛化、显著性或临床有效性证据。完成本轮后停止。
'''
    save('原路由监督归因报告.md',report)
    fallacies=[('Simpson paradox','分真实类别和正确性组分别统计；不以总体频数替代类别结论'),('Ecological fallacy','给出全部逐记录证据，未用平均路由直接判断单例可靠性'),('Berkson bias','四种正确性组是事后诊断分组，未推广到总体患者'),('Collider bias','不将条件筛选出的9例关系作为因果估计'),('Base rate','样本构成31/4/29/58披露；原始CE需要真类标签，不是推理选择'),('Regression to mean','未进行新的训练前后效果比较或只选择最差病例'),('Survivorship','三上下文各122条全部纳入，无删样本'),('Look elsewhere','仅原规则与取消不对称乘数的算术目标比较；无网格或显著性筛选'),('Forking paths','源码公式驱动的事后探索，记录全部输入和精度分支，非确认性检验'),('Correlation causation','目标偏置与终点路由一致不等于历史退化因果；保留2例反例'),('Reverse causality','终点类别损失受到已学习模型影响，未重建训练时间顺序')]
    csvsave('统计解释自审.csv',[dict(item=a,status='CHECKED_EXPLORATORY_LIMITATIONS_DISCLOSED',note=b) for a,b in fallacies])
    for path,h in INPUTS.items():assert sha(Path(path))==h,path
    csvsave('输入来源及SHA256.csv',[dict(path=p,SHA256=h,unchanged=True) for p,h in INPUTS.items()])
    save('execution_log.json',dict(status='COMPLETE_READ_ONLY_ANALYSIS_STOPPED',command='D:/python/python.exe '+str(__file__),
        time_Asia_Shanghai=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),elapsed_seconds=time.monotonic()-START,
        inputs=list(INPUTS),model_forward_calls=0,backward_calls=0,optimizer_steps=0,GPU_tasks=0,server_connections=0,Test_access=False,
        development79_access=False,new_weight_fitting=False,training_history_replay='NOT_AVAILABLE',precision='CPU FP32 loss arithmetic and NumPy FP64',
        cuda_initialized=torch.cuda.is_initialized(),fallacy_checks=11,automatic_followup=False))
    lines=[]
    for p in sorted(HERE.iterdir()):
        if p.is_file() and p.name!='SHA256SUMS.txt':lines.append(sha(p)+'  '+p.name)
    lines += [h+'  '+p for p,h in INPUTS.items()]
    save('SHA256SUMS.txt','\n'.join(lines)+'\n')
    print(json.dumps(conclusions,ensure_ascii=False))

if __name__=='__main__':main()
