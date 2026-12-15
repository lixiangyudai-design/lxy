"""Local, no-update independent audit of the one ABMIL run and its artifacts."""
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone,timedelta
import csv,hashlib,importlib.util,json
import numpy as np
import torch
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,average_precision_score,roc_auc_score

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
SRC=ROOT/'reproduction/ei_oct_multi_instance_zero_train_20261025/layout_consistent_run'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(name,data):
    with (OUT/name).open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2)
def wc(name,rows):
    with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def md(name,body):
    with (OUT/name).open('x',encoding='utf-8') as f:f.write(body)

torch.set_num_threads(2)
done=read(OUT/'completed.json');assert done['state']=='completed' and done['updates']==147
assert read(OUT/'exit.json')['exit_code']==0 and not (OUT/'failed.json').exists()
manifest=read(OUT/'server_result_SHA256.json');assert all(sha(OUT/n)==h for n,h in manifest.items())
cfg=read(OUT/'run_config.json');pre=read(OUT/'preflight_passed.json')
assert pre['step0_logits_equal_mean'] and pre['original_A_exact'] and pre['original_B_exact'] and pre['all_K1_exact']
freeze=read(OUT/'冻结参数及缓冲区前后核验.json');assert freeze['state']=='passed' and freeze['changed']==[]
assert len(freeze['per_tensor'])==1522 and all(v['before']==v['after'] and v['equal'] for v in freeze['per_tensor'].values())
assert freeze['all_modules_eval'] and freeze['all_original_gradients_none']
spec=importlib.util.spec_from_file_location('same_metrics',ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py')
met=importlib.util.module_from_spec(spec);spec.loader.exec_module(met)
classes=list(met.CLASS_NAMES);z=np.load(SRC/'val_per_OCT_CLS.npz',allow_pickle=False)
v0=np.load(OUT/'validation_step0000.npz',allow_pickle=False);v147=np.load(OUT/'validation_step0147.npz',allow_pickle=False)
for v in (v0,v147):assert np.array_equal(v['ids'],z['ids']) and np.array_equal(v['labels'],z['labels'])
assert np.array_equal(v0['scores'],z['mean_logits'])
single=z['candidate_counts']==1;multi=~single
assert single.sum()==42 and multi.sum()==37
assert np.array_equal(v147['scores'][single],z['single_logits'][single])
scores={'EI_MSRA_single':z['single_logits'],'mean':z['mean_logits'],'ABMIL147':v147['scores']}
y=z['labels'];metrics={k:met.evaluate(s,y)['metrics']['softmax'] for k,s in scores.items()}
for k,v in metrics['ABMIL147'].items():assert np.allclose(v,done['final_metrics'][k],rtol=0,atol=1e-12)
for k,v in metrics['mean'].items():assert np.allclose(v,done['mean_metrics'][k],rtol=0,atol=1e-12)
def softmax(x):
    v=x.astype(np.float64);e=np.exp(v-v.max(1,keepdims=True));return e/e.sum(1,keepdims=True)
probs={k:softmax(s) for k,s in scores.items()};preds={k:p.argmax(1) for k,p in probs.items()}
same_predictions=bool(np.array_equal(preds['ABMIL147'],preds['mean']))
changes=[]
for i,rid in enumerate(z['ids']):
    a,b,c=(int(preds[k][i]) for k in scores)
    r=dict(record_id=str(rid),true_class=classes[int(y[i])],OCT_candidates=int(z['candidate_counts'][i]),
        EI_prediction=classes[a],mean_prediction=classes[b],ABMIL_prediction=classes[c],
        ABMIL_corrects_mean=bool(b!=y[i] and c==y[i]),ABMIL_harms_mean=bool(b==y[i] and c!=y[i]),
        ABMIL_corrects_EI=bool(a!=y[i] and c==y[i]),ABMIL_harms_EI=bool(a==y[i] and c!=y[i]),
        ABMIL_prediction_differs_mean=c!=b,ABMIL_logits_differ_mean=not np.array_equal(scores['ABMIL147'][i],scores['mean'][i]))
    for condition in scores:
        for j,name in enumerate(classes):r[f'{condition}_prob_{name}']=float(probs[condition][i,j])
    changes.append(r)
wc('逐样本预测变化.csv',changes)

# Full and grouped metrics. Missing-class subset ranking metrics remain NA.
overall=[];perclass=[];groups={}
for scope,mask in [('all',np.ones(79,bool)),('single_OCT',single),('multi_OCT',multi)]:
    groups[scope]={}
    for condition,s in scores.items():
        yy=y[mask];pp=probs[condition][mask];pred=preds[condition][mask]
        cm=confusion_matrix(yy,pred,labels=range(4));p,r,f,support=precision_recall_fscore_support(yy,pred,labels=range(4),zero_division=0)
        valid=set(yy.tolist())==set(range(4));m=met.evaluate(s[mask],yy)['metrics']['softmax'] if valid else None
        correct=int((yy==pred).sum())
        row=dict(scope=scope,condition=condition,N=len(yy),mAP_percent=100*m['mAP'] if m else 'NA_MISSING_CLASS',
            mAUC_percent=100*m['mAUC'] if m else 'NA_MISSING_CLASS',mS2_percent=100*m['mS2'] if m else 'NA_MISSING_CLASS',
            Macro_Precision_percent=float(p.mean()*100),Macro_Recall_percent=float(r.mean()*100),Macro_F1_percent=float(f.mean()*100),
            Accuracy_percent=float(correct/len(yy)*100),correct=correct,confusion_matrix=json.dumps(cm.tolist()),
            averaging='fixed4 classes; zero_division0; Softmax ranking; missing-class ranking not reported')
        overall.append(row);groups[scope][condition]=dict(correct=correct,N=len(yy),confusion_matrix=cm.tolist())
        for j,name in enumerate(classes):
            have=0<support[j]<len(yy)
            perclass.append(dict(scope=scope,condition=condition,class_name=name,support=int(support[j]),
                AP_percent=float(average_precision_score(yy==j,pp[:,j])*100) if have else 'NA_MISSING_POSITIVE_OR_NEGATIVE',
                AUC_percent=float(roc_auc_score(yy==j,pp[:,j])*100) if have else 'NA_MISSING_POSITIVE_OR_NEGATIVE',
                Precision_percent=float(p[j]*100),Recall_percent=float(r[j]*100) if support[j] else 'NA_NO_POSITIVE',F1_percent=float(f[j]*100),
                confusion_matrix=json.dumps(cm.tolist()),class_correct=int(cm[j,j])))
wc('原始EI、均值池化、ABMIL三组完整指标.csv',overall)
wc('四类别指标与混淆矩阵.csv',perclass)

# Source-independent CPU loading/checking of small pool checkpoints and attention.
spec=importlib.util.spec_from_file_location('pool_source',OUT/'abmil_pool.py');pm=importlib.util.module_from_spec(spec);spec.loader.exec_module(pm)
states={};parameter_changes={}
for step in (0,147):
    ck=torch.load(OUT/f'abmil_step{step:04d}.pt',map_location='cpu',weights_only=True)
    assert ck['step']==step and ck['base_checkpoint_SHA256']==cfg['baseline_checkpoint_SHA256']
    assert ck['config_SHA256']==sha(OUT/'run_config.json')
    st=ck['pool_state_dict'];assert sum(v.numel() for v in st.values())==49280
    assert {n:tuple(v.shape) for n,v in st.items()}=={'V.weight':(64,768),'V.bias':(64,),'w.weight':(1,64)}
    assert all(torch.isfinite(v).all() for v in st.values());states[step]=st
assert torch.count_nonzero(states[0]['w.weight'])==0 and torch.count_nonzero(states[147]['w.weight'])>0
assert sha(OUT/'abmil_step0147.pt')==done['checkpoint_SHA256']
for n in states[0]:parameter_changes[n]=float((states[147][n]-states[0][n]).norm())
attention=list(csv.DictReader((OUT/'多OCT逐记录注意力权重.csv').open(encoding='utf-8-sig',newline='')))
assert len(attention)==2*(256+37)
caches={split:dict(np.load(SRC/f'{split}_per_OCT_CLS.npz',allow_pickle=False)) for split in ('train','val')}
indexes={split:{str(rid):i for i,rid in enumerate(zs['ids'])} for split,zs in caches.items()}
max_cpu_attention_difference=0.
for step in (0,147):
    pool=pm.OCTAttentionPool();pool.load_state_dict(states[step]);pool.eval()
    with torch.inference_mode():
        for row in attention:
            if int(row['step'])!=step:continue
            split=row['split'];i=indexes[split][row['record_id']];zs=caches[split]
            a,b=map(int,zs['offsets'][i:i+2]);bag=torch.from_numpy(zs['features'][a:b]);out,ww=pool(bag)
            orig=np.array(json.loads(row['weights']));assert len(orig)==len(bag)==int(row['K'])
            diff=float(np.max(np.abs(ww.numpy()-orig)));max_cpu_attention_difference=max(diff,max_cpu_attention_difference)
            assert np.allclose(ww.numpy(),orig,rtol=1e-6,atol=1e-6)
            if step==0:assert torch.equal(out,bag.mean(0,keepdim=True))
attention_summary={}
for split in ('train','val'):
    rows=[r for r in attention if r['split']==split and int(r['step'])==147]
    deviations=[float(np.max(np.abs(np.array(json.loads(r['weights']))-1/int(r['K'])))) for r in rows]
    attention_summary[split]=dict(records=len(rows),max_uniform_deviation=max(deviations),mean_uniform_deviation=float(np.mean(deviations)),
        min_entropy=float(min(float(r['entropy']) for r in rows)),max_entropy=float(max(float(r['entropy']) for r in rows)))

trace=[json.loads(s) for s in (OUT/'training.jsonl').read_text().splitlines()]
assert len(trace)==147 and [r['step'] for r in trace]==list(range(1,148))
assert all(r['all_original_gradients_none'] for r in trace)
assert Counter(i for r in trace[:146] for i in r['indices'])==Counter(
    indexes['train'][line.rsplit('\t',1)[0]] for line in (ROOT/'datasplit/mmc-amd_train_balance/anno.txt').read_text().splitlines())
assert Counter(v for row in trace[:146] for v in row['labels'])==Counter({0:292,1:292,2:292,3:292})
assert all(not (set(r['record_ids'])&set(map(str,z['ids']))) for r in trace)
assert trace[0]['loss']==pre['initial_loss']
assert trace[0]['lr_before']==0 and trace[-1]['lr_after']==.001
assert all(abs(row['lr_before']-.001*(row['step']-1)/147)<1e-12 for row in trace)
assert trace[2]['gradient_norms']['V.weight']>0 and trace[2]['gradient_norms']['V.bias']>0
assert done['first_effective_w_update']==2 and done['inner_gradients_verified_step']==3
B=metrics['mean'];C=metrics['ABMIL147']
rules=dict(mAP_gt_mean=C['mAP']>B['mAP'],correct_ge69=int(round(C['accuracy']*79))>=69,mS2_ge_mean=C['mS2']>=B['mS2'],dry_recall_ge80=C['recall'][1]>=.8,pcv_recall_ge85=C['recall'][2]>=.85)
assert rules==done['acceptance_rules'] and all(rules.values())==done['accepted']
deltas={k:100*(C[k]-B[k]) for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']}
source_rows=[dict(path=str(OUT/n),SHA256=h,role='single_run_artifact',verification='current_bytes_equal_server_manifest') for n,h in manifest.items()]
for name,h in cfg['authoritative_input_SHA256'].items():
    p=ROOT/name[5:] if name.startswith('ROOT:') else SRC/name;assert sha(p)==h
    source_rows.append(dict(path=str(p),SHA256=h,role='authoritative_input_layout_consistent_only',verification='current_bytes_verified'))
for rel,h in cfg['source_SHA256'].items():
    assert sha(ROOT/rel)==h
    source_rows.append(dict(path=str(ROOT/rel),SHA256=h,role='actual_EI_source',verification='matches_pinned_server_source'))
source_rows.append(dict(path='selected EI_MSRA checkpoint (server)',SHA256=cfg['baseline_checkpoint_SHA256'],role='frozen_original_model',verification='server_file_SHA_and1522_states_verified'))
wc('源码版本与SHA256.csv',source_rows)
summary=dict(state='passed',formal_screen_pass=all(rules.values()),rules=rules,metrics=metrics,deltas_vs_mean_pp=deltas,
    predictions_identical_to_mean=same_predictions,corrected_vs_mean=sum(r['ABMIL_corrects_mean'] for r in changes),new_errors_vs_mean=sum(r['ABMIL_harms_mean'] for r in changes),
    logit_changed_records=sum(r['ABMIL_logits_differ_mean'] for r in changes),
    attention=attention_summary,max_CPU_attention_difference=max_cpu_attention_difference,parameter_delta_norms=parameter_changes,
    train_updates=147,first146_class_counts={str(k):v for k,v in Counter(v for r in trace[:146] for v in r['labels']).items()},
    frozen_state_tensors=1522,frozen_unchanged=True,source_review='All supplied artifacts/checkpoints/cache SHA verified; only layout-consistent source used.',
    logic_review='Single147 step run,0/147 validation only,exact initialization,balanced-row sampling,all79 argmax compared to mean.',
    uncertainty_review='Formal pass is tiny ranking gain,not extra correct predictions,stability,independent generalization,significance or clinical efficacy.',
    checkpoint_SHA256=done['checkpoint_SHA256'],checkpoint_step=147,no_Test=True,no_extra_training=True)
js('独立复算与三级串行自审.json',summary)
js('注意力权重分布摘要.json',attention_summary)
js('单图与多图分组结果.json',groups)

table='\n'.join('| '+name+' | '+' | '.join(f'{m[k]*100:.4f}' for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'])+f" | {int(round(m['accuracy']*79))}/79 |" for name,m in metrics.items())
class_table='\n'.join(f"| {name} | {B['class_AP'][i]*100:.4f} → {C['class_AP'][i]*100:.4f} | {B['class_AUC'][i]*100:.4f} → {C['class_AUC'][i]*100:.4f} | {B['recall'][i]*100:.4f} → {C['recall'][i]*100:.4f} |" for i,name in enumerate(classes))
group_table='\n'.join(f"| {name} | {g['mean']['N']} | {g['EI_MSRA_single']['correct']} | {g['mean']['correct']} | {g['ABMIL147']['correct']} |" for name,g in groups.items())
end=datetime.fromtimestamp(done['time_unix'],timezone(timedelta(hours=8))).isoformat()
md('ABMIL单组实验审计报告.md',f'''# EI 第二阶段 OCT ABMIL 单组实验审计

## Material Passport
完成时间：{end}。验证：服务器单组0/147、原状态逐项核验、本机保存数组独立复算及CPU注意力复核。当前主智能体串行，单个探索性seed0，79例反复开发验证；无Test、无后续自动训练。

## 结论
**按预先固定规则通过，可保留为候选；但增量仅为非常小的排序改善。** 相对无参数均值，mAP增加{deltas['mAP']:.6f}个百分点、mAUC增加{deltas['mAUC']:.6f}个百分点；79例预测类别全部一致，新增纠错0、新增错误0，仍69/79。不能把相对原首张已有的净增2例归因于本轮注意力训练。

## 1. 三组完整指标（%，P/R/F1为Macro）
| 条件 | mAP | mAUC | mS2 | Precision | Recall | F1 | Accuracy | 正确数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{table}

基准使用布局一致性运行的原始未舍入值；94.3380%和91.2041%只是表内四舍五入展示，非人为调整门槛。独立复算规则：`{json.dumps(rules)}`。没有按中间或第0步重新挑best，候选固定第147步。

## 2. 类别与混淆矩阵
| 类别 | 均值AP → ABMIL AP | 均值AUC → ABMIL AUC | 均值Recall → ABMIL Recall |
|---|---:|---:|---:|
{class_table}

三组逐类Precision/Recall/F1/AP/AUC和矩阵在 `四类别指标与混淆矩阵.csv`，没有省略类别。均值与ABMIL矩阵完全相同（真实为行、预测为列，no/dry/PCV/wet）：`{json.dumps(C['confusion_matrix'])}`。

相对均值：0纠错、0新增错误，全部79个argmax相同。相对原首张：3纠错、1新增错误，属于前一轮均值已有取舍。dry召回80%、PCV85%、wet84.2105%、no_amd100%均保持；此次AP/AUC增量仅发生在dry，不能称分类准确率提高。

| 分组 | N | 原单图正确 | 均值正确 | ABMIL正确 |
|---|---:|---:|---:|---:|
{group_table}

单OCT42例logits逐值不变。多OCT组无no_amd正例，完整四类mAP/mAUC/mS2记NA；其它可定义指标和逐类统计照实列出，P/R/F1固定四类zero_division0，不伪造缺类AUC。

## 3. 来源、初始化与接入
唯一特征源为 `reproduction/ei_oct_multi_instance_zero_train_20261025/layout_consistent_run/`，未使用首轮布局不一致输出。核验缓存SHA、610/79条ID/标签/类别顺序、952/134个768维CLS及offset；训练/验证ID不交叉。当前EI+MSRA检查点SHA为 `{cfg['baseline_checkpoint_SHA256']}`，布局一致缓存/source SHA均匹配。

pool结构固定Linear768→64（bias）→Tanh→Linear64→1（无bias），每记录K维softmax。真实参数数49152+64+64=49280。只训练V.weight、V.bias、w.weight；w初始零。用数学等价式 `mean(h)+Σ(a_i−1/K)h_i` 实现普通加权均值，以保证均匀时位级复现mean；不是新增残差分类分支，不改EI的detach。

训练前：A逐值复现原单图、B逐值复现原均值、C0逐值等于B，最大logits差0；K1权重严格1、聚合特征和logits原样。真实原forward保留INT/MSRA及分类头；在第二阶段OCT post-norm CLS接口注入池化结果，验证中两路INT、第一阶段、CFP特征/分类头输出与对应B相等。不存在跨记录注意力。

## 4. 唯一训练配置与梯度
seed0、batch8、147次optimizer调用，正式验证只有0和147。沿用当前runtime的SGD：峰值lr0.001、momentum0.95、weight_decay0.0001、CosineWithWarmup（warmup147，总调度7350）；本轮仅覆盖warmup，不擅自改短调度。第1步lr=0，第2步w首次有效变化，第3步验证V.weight/V.bias梯度非零。没有额外预检更新。

训练用原1168行平衡列表shuffle，前146批恰好各类292行；第147批来自下一遍列表，共1176行采样曝光，不把重复行当新增病例。缓存固定特征、没有原图增强或骨干重训；它是新的冻结特征适配实验，不冒充原端到端训练的等价重复。

损失为原第二阶段OCT辅助四类CE（系数1），冻结原头但允许梯度传给其输入。最终融合detach保留，融合CE不能直接优化pool，不称为融合损失训练。其它冻结损失项不提供pool梯度。

经用户确认：末层零时初始V梯度为0是数学预期；全部梯度存在且有限，w和总梯度非零。实际初始w梯度范数{pre['initial_gradients']['w.weight']:.12g}；首次有效更新后第3步内层梯度已非零。147行真实loss/梯度/LR见CSV与JSONL；原EI所有参数grad始终None。

## 5. 冻结、注意力与检查点
1522个原参数/缓冲状态逐项前后SHA相同，整个原模型hash均为 `{freeze['state_hash_before']}`；原编码器、MoR、INT投影、MSRA、头和route全部冻结/eval。核验JSON逐项列出了before/after，任何不等都会失败。

注意力权重0/147覆盖全部256条多OCT训练及37条多OCT验证记录，共586行。第147步最大偏离均匀值：train {attention_summary['train']['max_uniform_deviation']:.8f}、val {attention_summary['val']['max_uniform_deviation']:.8f}，总体仍接近均匀。CPU从最终checkpoint重算全部权重，最大GPU/CPU差{max_cpu_attention_difference:.3g}（仅CPU重建的数值核验采用1e-6容差；第0步模型等价性仍严格0差）。不能将微小权重偏移解释为已验证的病灶定位。

仅保存pool小检查点与原模型引用：`abmil_step0147.pt`，SHA256 `{done['checkpoint_SHA256']}`。原大权重不下载、不覆盖。全任务墙钟{done['elapsed_seconds']:.2f}秒，含加载、初始三条件及终点评价/哈希；不是纯147步训练耗时。峰值reserved {done['peak_reserved_bytes']/1024**3:.3f}GiB。训练单独时长未独立计时，记UNKNOWN。

## 6. 结论边界与停止
已观察到的是：初始化完全等价、pool确实更新、原模型冻结、微小dry排序改善、所有预测不变。合理解释为本配置中注意力权重仅在均匀附近变化；不能将其认定为所有预算的唯一限制因素，也不能根据结果自动延长训练。

规则通过与实质收益必须分开：本轮通过开发门槛，但没有比无参数均值多纠正病例。不是独立泛化验证、显著性、临床有效性或稳定创新性证据。患者级映射缺口仍在。保留两种pool结果，未自行新增种子、超参、训练或模块。**本轮停止，等待明确指令。服务器保持开启。**

三级串行自审：信源核验SHA/真实日志/检查点；逻辑核验147更新、0/147选点、均值主对照及逐样本取舍；未证实信息审查不将排序提升写成纠错或独立泛化。
''')
with (OUT/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    f.write('\n'.join(f'{sha(p)}  {p.name}' for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='SHA256SUMS.txt')+'\n')
print(json.dumps({'state':'independently_verified','accepted':done['accepted'],'same_all79_predictions_as_mean':same_predictions,'deltas_pp':deltas,'attention':attention_summary,'completed_time':end},ensure_ascii=False))
