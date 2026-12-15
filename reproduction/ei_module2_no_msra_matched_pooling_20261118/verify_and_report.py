"""Independent endpoint checks and descriptive analysis, no more training."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score,f1_score,confusion_matrix
H=Path(__file__).resolve().parent;R=H.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,obj):
    with (H/name).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(name,rows):
    with (H/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def probabilities(z):
    z=z.astype(np.float64);p=np.exp(z-z.max(1,keepdims=True));return p/p.sum(1,keepdims=True)
p=read(H/'protocol_locked.json');done=read(H/'completed.json');allm=read(H/'all_softmax_metrics.json')
for rel,digest in p['input_SHA256'].items():assert sha(R/rel)==digest,rel
dev=dict(np.load(R/p['dev_cache'],allow_pickle=False));train=dict(np.load(R/p['train_cache'],allow_pickle=False))
checks=[];changes=[];scope_rows=[]
with (H/'逐记录实例权重.csv').open(encoding='utf-8-sig') as f:attention=list(csv.DictReader(f))
for arm in ['G_SHARED','C_CLASS']:
    trace=read(H/f'{arm}_receipt.json');assert sha(H/f'{arm}_step0200.pt')==trace['checkpoint_SHA256']
    assert trace['steps']==200 and trace['first_nonzero_hidden_gradient']==3
    for split,z in [('fit488',train),('dev122',dev)]:
        a=dict(np.load(H/f'{arm}_{split}_step0200.npz',allow_pickle=False))
        assert np.array_equal(a['ids'],z['ids']) and np.array_equal(a['labels'],z['labels'])
        y=a['labels'];logits=a['logits'];prob=probabilities(logits);guess=logits.argmax(1)
        ap=float(np.mean([average_precision_score(y==c,prob[:,c]) for c in range(4)]))
        auc=float(np.mean([roc_auc_score(y==c,prob[:,c]) for c in range(4)]))
        f1=float(f1_score(y,guess,average='macro'));m=allm[f'{split}/{arm}/200']
        assert abs(ap-m['mAP'])<1e-14 and abs(auc-m['mAUC'])<1e-14 and abs(f1-m['F1'])<1e-14
        assert confusion_matrix(y,guess,labels=range(4)).tolist()==m['confusion_matrix']
        baseline=z['mean_fused' if split=='fit488' else 'B_mean'];diff=logits-baseline
        top=np.sort(baseline,axis=1);margin=top[:,-1]-top[:,-2]
        bound=2*np.abs(diff).max(1)
        k1=z['counts']==1;assert np.array_equal(logits[k1],baseline[k1])
        c=dict(arm=arm,split=split,correct=int(np.sum(guess==y)),max_abs_OCT_delta=float(np.abs(a['delta']).max()),max_abs_fusion_change=float(np.abs(diff).max()),top1_margin_bound_certificates=int(np.sum(margin>bound)),records=len(y),K1_exact=True,parameter_groups_changed=trace['changed_parameters'])
        checks.append(c)
        for multi,label in [(False,'single_OCT'),(True,'multi_OCT')]:
            keep=z['counts']>1 if multi else z['counts']==1
            old=baseline.argmax(1)
            scope_rows.append(dict(arm=arm,split=split,group=label,N=int(keep.sum()),correct=int(np.sum((guess==y)&keep)),corrected_vs_mean=int(np.sum((old!=y)&(guess==y)&keep)),new_errors_vs_mean=int(np.sum((old==y)&(guess!=y)&keep))))
        if split=='dev122':
            old=dev['A_single'].argmax(1);mean=dev['B_mean'].argmax(1)
            for i,rid in enumerate(a['ids']):changes.append(dict(arm=arm,record_id=rid,true_class=p['class_order'][int(y[i])],EI_single=p['class_order'][int(old[i])],mean=p['class_order'][int(mean[i])],endpoint=p['class_order'][int(guess[i])],corrected_vs_EI=bool(old[i]!=y[i] and guess[i]==y[i]),new_error_vs_EI=bool(old[i]==y[i] and guess[i]!=y[i]),corrected_vs_mean=bool(mean[i]!=y[i] and guess[i]==y[i]),new_error_vs_mean=bool(mean[i]==y[i] and guess[i]!=y[i])))
    weights=[json.loads(a['weights_class_order']) for a in attention if a['arm']==arm]
    own=[a for a in attention if a['arm']==arm]
    counts={rid:int(k) for rid,k in zip(dev['ids'],dev['counts'])}
    deviations=[max(abs(x-1/counts[row['record_id']]) for x in w) for row,w in zip(own,weights)]
    save(f'{arm}_descriptive.json',dict(max_weight_deviation_from_uniform=max(deviations),gradient_started_hidden_at=trace['first_nonzero_hidden_gradient'],checkpoint_SHA256=trace['checkpoint_SHA256']))
table('独立复核与修正幅度.csv',checks);table('单图与多图分组结果.csv',scope_rows);table('相对原EI逐样本取舍.csv',changes)
save('independent_verification.json',dict(state='PASS',input_hashes_unchanged=True,endpoint_checkpoint_SHA256=True,AP_AUC_F1_confusion_recomputed=True,no_extra_training=True,Test=False))
rows=done['dev_rows'];mean=rows['mean'];shared=rows['shared'];specific=rows['class_specific']
original=allm['dev122/EI_SINGLE_REFERENCE/0']
y=dev['labels'];single=dev['A_single'].argmax(1);mp=dev['B_mean'].argmax(1)
gains=int(np.sum((single!=y)&(mp==y)));harms=int(np.sum((single==y)&(mp!=y)))
def fmt(r):return f"{r['correct']}/122 | {100*r['mAP']:.6f}% | {100*r['mAUC']:.6f}% | {100*r['Macro_F1']:.6f}%"
report=f'''# 无MSRA类别实例聚合：固定预算匹配对照

日期：2026-11-18。结论：**未通过本轮开发筛选；停止，不追加训练或搜索。**

## 1. 比较结果

|条件|正确数|mAP|mAUC|Macro-F1|
|---|---:|---:|---:|---:|
|原EI单OCT参照|{int((single==y).sum())}/122|{100*original['mAP']:.6f}%|{100*original['mAUC']:.6f}%|{100*original['F1']:.6f}%|
|原EI＋均值|{fmt(mean)}|
|共享实例权重，200步|{fmt(shared)}|
|类别实例权重，200步|{fmt(specific)}|

两种学习聚合相对均值纠错0、新增错误0，全部122条最终类别不变。dry→wet均为2例，PCV→wet均为8例。mAP、mAUC、Macro-F1、Accuracy、mS2、混淆矩阵均与均值相同。完整总体、逐类与逐样本结果另存CSV。

相对原EI单图，均值和两种学习聚合均纠错{gains}例、新增错误{harms}例，净少1例。因此在这套来源和划分上，均值也不能被写成分类准确率优于单图；其排序指标略好，不等于新增净正确分类。不能将旧79例上的均值收益直接外推到此122条开发记录。

## 2. 固定协议

同一原EI检查点SHA256：`{p['checkpoint_SHA256']}`；模型状态为`{p['model_state_SHA256']}`。没有MSRA，没有中位数修正或第三模块。

训练使用488条记录的758张冻结OCT CLS与原生逐图分数，936行类别平衡采样；开发使用已有122条同源缓存，没有重新运行编码器。全部原CFP/OCT分数、原路由和特征固定，仅学习实例聚合小头。

共享组与类别组使用相同768→16隐藏层初始化、数据顺序、融合交叉熵、种子0、batch8、每组200次更新。SGD 0.001、momentum0.95、weight_decay0.0001；沿用现有118步预热、5900步总长度的余弦调度，首步学习率0。两组学习率轨迹逐项一致。只在第0和200步评价，不选择中间检查点。

共享组12,320参数，类别组12,368参数，相差48个（约0.39%）；不是严格相同容量，不把额外输出权重本身称为创新。所有结果使用原single_label_metrics.py的Softmax排序口径与Macro平均。

训练设备为本机CPU、FP32。原编码器只在此前CUDA BF16冻结缓存阶段运行，本轮编码器前向0次。缓存小头实验主体约{done['seconds']:.2f}秒，不是几秒完成原EI重训。每个学习组恰好200次更新，未增加种子或配置。

## 3. 是否真的训练了

两组hidden.weight、hidden.bias、output.weight均实际变化，末层梯度有限非零，隐藏层均在第3步首次得到非零梯度。前两步的零隐藏梯度来自末层零初始化与首步零学习率，符合链式关系。端点重新加载后全部输出逐值复现。

学习后分数确实变化，但幅度很小：

|条件|开发OCT修正最大绝对值|最终融合分数变化最大绝对值|
|---|---:|---:|
'''
for a in ['G_SHARED','C_CLASS']:
    c=next(r for r in checks if r['arm']==a and r['split']=='dev122')
    report+=f"|{a}|{c['max_abs_OCT_delta']:.10f}|{c['max_abs_fusion_change']:.10f}|\n"
report+='''
交叉熵出现微小变化，但没有转化为本轮排序指标或类别预测改善。修正幅度与原top1-top2边际的逐记录关系见独立复核表；其中“边际>2×最大分数扰动”是预测不变的充分界，仅作事后解释，不是新阈值或推理规则。

## 4. 一个关键证据限制

固定均值训练缓存本来已经488/488正确，训练mAP、mAUC均为1，交叉熵约0.01353。上游训练过这些记录；平衡后的936行没有增加独立病例。

这不意味着没有训练梯度，交叉熵仍可继续提高正确类置信度。但当前聚合训练没有见到这个冻结均值模型的真实训练错误，也就不能把它当成充分覆盖“如何纠正未知病例错误”的监督条件。训练饱和、较小梯度和本次固定学习预算与微小修正相容；现有一次对照不能分别确认哪项是唯一原因，不能据此自动提高学习率或延长训练。

现有结果只支持：在当前冻结表征、训练内缓存、损失和固定200步协议下，类别特异聚合没有显示超过共享实例权重的额外收益。不能证明其在所有任务上无效，也不能证明增加类别自由度能解决现有错误。

## 5. 决策和停止

训练前固定的门槛要求类别组正确数、Macro-F1严格高于均值及共享组，mAP不低于二者，各类召回不低于均值。正确数与Macro-F1门槛均失败，候选不通过。

不把这组结果写成有效创新，不在相同开发集上追加预算、学习率、隐藏维度或选择规则。所有源文件和输入缓存哈希未变，检查点已保留。当前开发集反复使用、患者级独立性UNKNOWN；没有访问Test。

如果未来继续，应先解决监督证据覆盖：需要模型未训练过的记录上产生的可追溯预测/实例响应，或有清晰隔离安排的校准数据，来判断是否存在可学习的实例选择差异。当前未自动生成OOF、未训练新的上游，也未启动下一项实验。
'''
with (H/'无MSRA聚合匹配对照报告.md').open('x',encoding='utf-8') as f:f.write(report)
save('final_status.json',dict(state='COMPLETE_STOPPED_NO_GO',gate_pass=False,additional_training=False,MSRA=False,Test=False,reason='no classification or ranking gain over uniform mean or shared instance weights at fixed200'))
files=[q for q in H.iterdir() if q.is_file()]
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for q in files:f.write(sha(q)+'  '+str(q)+'\n')
print(json.dumps(dict(verified=True,report_written=True,mean_vs_EI=dict(corrected=gains,new_errors=harms),gate=False)))
