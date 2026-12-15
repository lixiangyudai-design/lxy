"""Independent local arithmetic on the two fixed endpoints; never runs EI."""
from pathlib import Path
import json,sys,hashlib,csv
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];D=HERE/'verified_download'
sys.path.insert(0,str(ROOT/'reproduction/demo_metric_audit_20261022'))
from single_label_metrics import evaluate,CLASS_NAMES

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,x):
    with (HERE/name).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvsave(name,rows):
    with (HERE/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

job=read(D/'job_completed.json');assert job['state']=='COMPLETE_BOTH_FIXED_ENDPOINTS'
assert job['identical_initialization'] and job['identical_input_trace'] and job['identical_learning_rate_trace']
proto=read(HERE/'protocol_locked.json');metadata=read(ROOT/'reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified/split_locked.json')
expected=metadata['holdout_ids'];z={};metrics={};rows=[];classes=[];runtime=[];metric_checks=[]
for arm in ('S_SINGLE','M_MEAN'):
    receipt=read(D/arm/'completed.json');assert receipt['updates']==1911 and receipt['unique_fit_seen']==488
    assert receipt['checkpoint_full_state_reconstruction']=='PASS' and receipt['original_frozen_state_unchanged']
    assert sha(D/arm/'endpoint1911_delta.pt')==receipt['checkpoint_SHA256']
    assert sha(D/arm/'input_trace.jsonl')==receipt['input_trace_SHA256']
    assert sha(D/arm/'training_loss.csv')==receipt['loss_log_SHA256']
    loss=list(csv.DictReader((D/arm/'training_loss.csv').open(encoding='utf-8')))
    assert len(loss)==1911 and [int(r['step']) for r in loss]==list(range(1,1912))
    assert all(np.isfinite(float(r['loss'])) for r in loss)
    runtime.append(dict(arm=arm,updates=1911,seconds=receipt['seconds'],peak_allocated_bytes=receipt['peak_allocated_bytes'],checkpoint_bytes=receipt['checkpoint_bytes']))
    for step in (0,1911):
        a=load(D/arm/f'heldout_step{step:04d}.npz');record=read(D/arm/f'metrics_step{step:04d}.json')
        assert sha(D/arm/f'heldout_step{step:04d}.npz')==record['output_SHA256']
        assert a['ids'].tolist()==expected and len(a['ids'])==122
        assert np.bincount(a['labels'],minlength=4).tolist()==[31,4,29,58]
        m=evaluate(a['fused'],a['labels'])['metrics']['softmax']
        for k in ('mAP','mAUC','mS2','Precision','Recall','F1','accuracy'):
            difference=m[k]-record['metrics'][k]
            assert abs(difference)<=1e-12,(arm,step,k,m[k],record['metrics'][k])
            metric_checks.append(dict(arm=arm,step=step,metric=k,server_value=record['metrics'][k],local_value=m[k],difference=difference,arithmetic_tolerance=1e-12))
        key=f'{arm}_{step}';z[key]=a;metrics[key]=m
        correct=int((a['fused'].argmax(1)==a['labels']).sum());assert correct==record['correct']
        rows.append(dict(arm=arm,step=step,N=122,correct=correct,**{k:m[k] for k in ('mAP','mAUC','mS2','Precision','Recall','F1','accuracy')},fusion_CE=record['fusion_CE']))
        for c,name in enumerate(CLASS_NAMES):
            classes.append(dict(arm=arm,step=step,class_name=name,N=m['class_support'][c],AP=m['class_AP'][c],AUC=m['class_AUC'][c],Precision=m['class_precision'][c],Recall=m['recall'][c],F1=m['class_F1'][c],S2=m['class_S2'][c],Specificity=m['specificity'][c],confusion_row=json.dumps(m['confusion_matrix'][c])))
s=z['S_SINGLE_1911'];m=z['M_MEAN_1911'];y=s['labels'];sp=s['fused'].argmax(1);mp=m['fused'].argmax(1)
assert np.array_equal(s['labels'],m['labels'])
assert sha(D/'S_SINGLE/input_trace.jsonl')==sha(D/'M_MEAN/input_trace.jsonl')
smetric=metrics['S_SINGLE_1911'];mmetric=metrics['M_MEAN_1911']
delta={k:100*(mmetric[k]-smetric[k]) for k in ('mAP','mAUC','mS2','Precision','Recall','F1','accuracy')}
corrected=int(((sp!=y)&(mp==y)).sum());harmed=int(((sp==y)&(mp!=y)).sum())
details=[]
for i,rid in enumerate(s['ids']):
    details.append(dict(record_id=str(rid),true_class=CLASS_NAMES[y[i]],
        S_initial=CLASS_NAMES[z['S_SINGLE_0']['fused'][i].argmax()],M_initial=CLASS_NAMES[z['M_MEAN_0']['fused'][i].argmax()],
        S_final=CLASS_NAMES[sp[i]],M_final=CLASS_NAMES[mp[i]],corrected_vs_single=bool(sp[i]!=y[i] and mp[i]==y[i]),
        new_error_vs_single=bool(sp[i]==y[i] and mp[i]!=y[i]),S_logits=json.dumps(s['fused'][i].tolist()),M_logits=json.dumps(m['fused'][i].tolist())))
gates=dict(correct_above_single=int((mp==y).sum())>int((sp==y).sum()),MacroF1_above_single=mmetric['F1']>smetric['F1'],
           mAP_not_below_single=mmetric['mAP']>=smetric['mAP'],each_class_recall_not_below_single=all(a>=b for a,b in zip(mmetric['recall'],smetric['recall'])))
summary=dict(corrected=corrected,new_errors=harmed,net_correct=corrected-harmed,metric_delta_pp=delta,
             development_screen=gates,all_screen_conditions_pass=all(gates.values()),
             same_initialization=True,same_augmented_input_and_LR_traces=True,Test_access=False,
             patient_independence='UNKNOWN',independent_generalization='NOT_ESTABLISHED')
csvsave('四个固定时点完整指标.csv',rows);csvsave('逐类指标与混淆矩阵.csv',classes)
csvsave('跨平台指标独立复算核对.csv',metric_checks)
csvsave('逐样本纠错与新增错误.csv',details);csvsave('实际训练资源.csv',runtime);save('matched_pair_verification.json',summary)
table='|条件|正确数|mAP|mAUC|Macro-F1|Macro Recall|mS2|\n|---|---:|---:|---:|---:|---:|---:|\n'
for arm,label in [('S_SINGLE','原EI单图匹配训练'),('M_MEAN','原EI多OCT均值匹配训练')]:
    a=z[f'{arm}_1911'];mm=metrics[f'{arm}_1911']
    table+=f"|{label}|{int((a['fused'].argmax(1)==y).sum())}/122|{mm['mAP']*100:.6f}%|{mm['mAUC']*100:.6f}%|{mm['F1']*100:.6f}%|{mm['Recall']*100:.6f}%|{mm['mS2']*100:.6f}%|\n"
class_table='|类别|样本数|单图召回率|多图召回率|变化|\n|---|---:|---:|---:|---:|\n'
for c,name in enumerate(CLASS_NAMES):class_table+=f"|{name}|{smetric['class_support'][c]}|{100*smetric['recall'][c]:.6f}%|{100*mmetric['recall'][c]:.6f}%|{100*(mmetric['recall'][c]-smetric['recall'][c]):+.6f}个百分点|\n"
decision='通过预先固定的一致收益开发筛查' if all(gates.values()) else '未通过预先固定的一致收益开发筛查'
report=f'''## Material Passport

- 任务：原EI单图与多OCT均值完整可训练链路匹配对照。
- Verification Status: VERIFIED（固定端点、完整状态重建、数据与学习率轨迹、独立指标复算）。
- 独立泛化：NOT_ESTABLISHED；Test未访问。

# 原EI单图与多OCT均值完整训练匹配报告

## 1. 最终结果

{table}

多图相对本次匹配训练的单图原EI，纠正{corrected}例，新增{harmed}例错误，净变化{corrected-harmed:+d}例。mAP变化{delta['mAP']:+.6f}个百分点，Macro-F1变化{delta['F1']:+.6f}个百分点。**{decision}**。逐条件结果见`matched_pair_verification.json`，不通过的条件不放宽。

{class_table}

正确数与排序指标分别解释；只有mAP上升不称为分类纠错，只有正确数上升也不称为全部指标改善。四类AP、AUC、Precision、Recall、F1、S2、特异度和混淆矩阵均完整保留。

## 2. 这次真正训练了什么

每组均训练原EI的7,099,026个原可训练参数（790张量），包括第一与第二阶段MoR、INT投影、模态分类头和最终路由。不是此前只训练9,226个读出参数的实验。冻结原DINO其余权重，不加入MSRA、稳健中位数读出或第三模块，以隔离多图参与原EI学习的作用。

两组均从已排除122条留出记录的CFP/OCT预训练权重构建EI，初始完整模型SHA256一致。没有用已训练EI终点初始化；旧EI仅作为不变的冻结张量存储参照，保存与重建时全部790个可训练张量均被新终点覆盖。

两组都执行1911次SGD调用（首步学习率为0），使用seed0、学习率0.001、动量0.95、权重衰减0.0001、原warmup118和cosine5900步。两组均单记录微批量、累积8条记录，使用同一激活重计算策略。不删除两处detach、不更改原损失和路由先验。

两组每一步的全部记录、OCT锚点、增强后CFP/OCT张量SHA256及学习率逐一一致。单图与多图的唯一区别是第二阶段OCT使用锚点CLS或全部候选CLS均值。第一阶段仍使用相同单张OCT锚点。

## 3. 训练与评价边界

参数优化只使用488条拟合记录，平衡后936行。留出122条未参与本轮及该上游链路参数更新，正式评价仅第0步与第1911步；未选择中间检查点，没有增加种子、预算或搜索参数。

122条记录已经反复用于开发，且患者身份映射仍UNKNOWN，因此这不是新的最终独立评价。不能据此宣称历史Test问题已修复。旧历史EI终点采用不同的批量数值归约和增强轨迹，仅作历史背景，不能替代本次S_SINGLE匹配基线。

## 4. 审计结果

两组冻结参数与缓冲区前后哈希一致，梯度覆盖及有限性检查通过；全部488条拟合记录均被训练访问。保存的两组增量终点均通过整个模型状态SHA256重建验证。每个模型只保留预先固定终点，原始源码、权重和旧实验未修改。服务器和本机指标独立复算按预先记录的1e-12跨平台算术容差核对，完整差值另表保留；这不是模型前向的比较容差，前向预检仍要求逐值一致。

服务器日志、输入轨迹、训练损失、逐样本logits、路由以及检查点SHA256均已保存。实际资源数据在`实际训练资源.csv`；这次的实测耗时不等于旧45分钟参考估计。

## 5. 结论和停止

本次只回答多OCT参与原EI完整可训练链路是否优于其匹配单图训练，不能据此单独证明MSRA或第三模块有效。不同指标或类别存在取舍时全部披露，不根据本次错误追加规则，不自动重测Test、不启动下一实验。

本轮两组固定训练完成后停止。若一致收益筛查未通过，保留全部结果，先结合逐类指标解释该结果，不自动增加训练步数、模块或随机种子。
'''
with (HERE/'原EI单图与多OCT完整训练匹配报告.md').open('x',encoding='utf-8') as f:f.write(report)
with (HERE/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for path in sorted(HERE.rglob('*')):
        if path.is_file() and path.name not in ['SHA256SUMS.txt','controller_status.json','controller.log','controller_error.log']:
            f.write(f'{sha(path)}  {path.relative_to(HERE).as_posix()}\n')
print(json.dumps(summary,ensure_ascii=False))
