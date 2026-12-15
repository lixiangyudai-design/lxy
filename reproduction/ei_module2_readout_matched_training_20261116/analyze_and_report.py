"""Independent CPU saved-array metrics after both fixed arms and native replay."""
from pathlib import Path
import csv,json,hashlib,sys,time
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'reproduction/demo_metric_audit_20261022'))
from single_label_metrics import evaluate,CLASS_NAMES
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arr(p):
    with np.load(p,allow_pickle=False) as a:return {k:a[k] for k in a.files}
def csvread(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(n,s):
    with (HERE/n).open('x',encoding='utf-8') as f:f.write(s)
def jsave(n,z):write(n,json.dumps(z,ensure_ascii=False,indent=2,allow_nan=False))
def csvsave(n,z):
    if not z:return
    with (HERE/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(z[0]));w.writeheader();w.writerows(z)
def probability(z):
    x=z.astype(float);x=np.exp(x-x.max(1,keepdims=True));return x/x.sum(1,keepdims=True)
def main():
    started=time.time();p=read(HERE/'protocol_locked.json');job=read(HERE/'job_completed.json');production=read(HERE/'production_replay_completed.json')
    assert job['state']=='COMPLETE_FIXED_PAIRED200_STOPPED' and production['state']=='PASS_BOTH_FIXED_ENDPOINTS_FULL_EI_BITWISE'
    ref=arr(ROOT/p['reference_relative']);y=ref['labels'];count=ref['counts'];N=len(y)
    choices={'FROZEN_EI_SINGLE':ref['A_single'],'FROZEN_EI_MEAN':ref['B_mean']};endpoints={};source_rows=[]
    for arm in p['arms']:
        cp=HERE/arm/'readouts_step0200.pt';outpath=HERE/arm/'heldout_step0200.npz';r=read(HERE/arm/'completed.json')
        assert sha(cp)==r['checkpoint_SHA256'] and sha(outpath)==r['output_SHA256'] and r['updates']==200
        z=arr(outpath);assert np.array_equal(z['ids'],ref['ids']) and np.array_equal(z['labels'],y) and np.array_equal(z['counts'],count)
        choices[arm]=z['fused'];endpoints[arm]=z
        source_rows.extend([dict(path=str(cp),SHA256=sha(cp),role='fixed200 readout checkpoint'),dict(path=str(outpath),SHA256=sha(outpath),role='heldout raw endpoint')])
    assert np.array_equal(endpoints['S_SINGLE_READOUT']['CFP'],endpoints['M_MEAN_READOUT']['CFP'])
    base=choices['FROZEN_EI_SINGLE'].argmax(1);metrics=[];classes=[];rows=[];group=[];all_m={};matrices={}
    for arm,s in choices.items():
        m=evaluate(s,y)['metrics']['softmax'];pred=s.argmax(1);prob=probability(s);all_m[arm]=m;matrices[arm]=m['confusion_matrix']
        gain=(base!=y)&(pred==y);harm=(base==y)&(pred!=y)
        metrics.append(dict(arm=arm,N=N,correct=int((pred==y).sum()),**{k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},corrected_vs_EI=int(gain.sum()),new_errors_vs_EI=int(harm.sum()),prediction_changes_vs_EI=int((pred!=base).sum()),dry_to_wet=int(((y==1)&(pred==3)).sum()),PCV_to_wet=int(((y==2)&(pred==3)).sum()),cross_entropy=float(-np.log(prob[np.arange(N),y]).mean())))
        for c,name in enumerate(CLASS_NAMES):
            mask=y==c;classes.append(dict(arm=arm,class_name=name,N=int(mask.sum()),correct=int((pred[mask]==c).sum()),AP=m['class_AP'][c],AUC=m['class_AUC'][c],Precision=m['class_precision'][c],Recall=m['recall'][c],F1=m['class_F1'][c],corrected_vs_EI=int(gain[mask].sum()),new_errors_vs_EI=int(harm[mask].sum()),confusion_matrix_row=json.dumps(m['confusion_matrix'][c])))
        for label,take in [('single_OCT',count==1),('multi_OCT',count>1)]:
            yy=y[take];gm=evaluate(s[take],yy)['metrics']['softmax'] if set(yy.tolist())==set(range(4)) else None
            group.append(dict(arm=arm,group=label,N=int(take.sum()),class_support=json.dumps(np.bincount(yy,minlength=4).tolist()),correct=int((pred[take]==yy).sum()),accuracy=float((pred[take]==yy).mean()),mAP=gm['mAP'] if gm else 'UNDEFINED_MISSING_CLASS',Macro_F1=gm['F1'] if gm else 'UNDEFINED_MISSING_CLASS',corrected_vs_EI=int(gain[take].sum()),new_errors_vs_EI=int(harm[take].sum())))
    edges=[]
    for a,b in [('FROZEN_EI_SINGLE','S_SINGLE_READOUT'),('FROZEN_EI_MEAN','M_MEAN_READOUT'),('S_SINGLE_READOUT','M_MEAN_READOUT'),('FROZEN_EI_SINGLE','M_MEAN_READOUT')]:
        pa=choices[a].argmax(1);pb=choices[b].argmax(1)
        edges.append(dict(before=a,after=b,corrected=int(((pa!=y)&(pb==y)).sum()),new_errors=int(((pa==y)&(pb!=y)).sum()),wrong_to_wrong=int(((pa!=y)&(pb!=y)&(pa!=pb)).sum()),prediction_changes=int((pa!=pb).sum()),net_correct=int((pb==y).sum()-(pa==y).sum()),**{k+'_change_pp':100*(all_m[b][k]-all_m[a][k]) for k in ['mAP','mAUC','F1','accuracy','mS2']}))
    for i,rid in enumerate(ref['ids']):
        r=dict(record_id=str(rid),true_class=CLASS_NAMES[y[i]],OCT_count=int(count[i]))
        for arm,s in choices.items():
            pr=probability(s);pred=s.argmax(1);r[arm+'_prediction']=CLASS_NAMES[pred[i]];r[arm+'_correct']=bool(pred[i]==y[i]);r[arm+'_corrected_vs_EI']=bool(base[i]!=y[i] and pred[i]==y[i]);r[arm+'_new_error_vs_EI']=bool(base[i]==y[i] and pred[i]!=y[i])
            for c,name in enumerate(CLASS_NAMES):r[arm+'_logit_'+name]=float(s[i,c]);r[arm+'_p_'+name]=float(pr[i,c])
        rows.append(r)
    train_summary=[]
    for arm in p['arms']:
        log=csvread(HERE/arm/'training_loss.csv');assert len(log)==200 and [int(r['step']) for r in log]==list(range(1,201))
        train_summary.append(dict(arm=arm,updates=200,nonzero_LR_steps=sum(float(r['lr_before'])>0 for r in log),first_loss=float(log[0]['total_loss']),last_loss=float(log[-1]['total_loss']),first_LR=float(log[0]['lr_before']),last_LR=float(log[-1]['lr_before']),CFP_gradient_norm_min=min(float(r['CFP_gradient_norm']) for r in log),OCT_gradient_norm_min=min(float(r['OCT_gradient_norm']) for r in log),router_gradient_norm_min=min(float(r['router_gradient_norm']) for r in log),limit='different augmented batches; first/last loss is not a same-input improvement estimate'))
    assert all(a['lr_before']==b['lr_before'] for a,b in zip(csvread(HERE/p['arms'][0]/'training_loss.csv'),csvread(HERE/p['arms'][1]/'training_loss.csv')))
    a=all_m['FROZEN_EI_SINGLE'];s=all_m['S_SINGLE_READOUT'];m=all_m['M_MEAN_READOUT'];b=all_m['FROZEN_EI_MEAN']
    correct=lambda key:int((choices[key].argmax(1)==y).sum())
    gates=dict(correct_strictly_above_EI_and_single=correct('M_MEAN_READOUT')>max(correct('FROZEN_EI_SINGLE'),correct('S_SINGLE_READOUT')),Macro_F1_strictly_above_EI_and_single=m['F1']>max(a['F1'],s['F1']),mAP_not_lower_than_EI_frozen_mean_and_single=m['mAP']>=max(a['mAP'],b['mAP'],s['mAP']),each_class_recall_not_lower_than_EI=all(v>=u for v,u in zip(m['recall'],a['recall'])))
    passed=all(gates.values())
    csvsave('四组完整指标.csv',metrics);csvsave('逐类指标与混淆矩阵.csv',classes);csvsave('匹配对照纠错与损害.csv',edges);csvsave('逐记录预测变化.csv',rows);csvsave('单OCT与多OCT分组.csv',group);csvsave('训练执行与梯度摘要.csv',train_summary);jsave('混淆矩阵.json',matrices);jsave('预定筛选判定.json',dict(pass_gate=passed,conditions=gates,interpretation='development screen only; no novelty or independent generalization proof'))
    t=read(HERE/'training_completed.json');ex=read(HERE/'extract_completed.json')
    for path,role in [(HERE/'paired_training_features.npz','shared augmented training stream (in-sample, not OOF)'),(HERE/'paired_batch_trace.json','identical paired input order'),(HERE/'initial_readouts.pt','identical initialization'),(ROOT/p['reference_relative'],'previous frozen heldout reference')]:source_rows.append(dict(path=str(path),SHA256=sha(path),role=role))
    csvsave('实际输入与检查点SHA256.csv',source_rows)
    tab='| 条件 | 正确数 | Accuracy | mAP | mAUC | Macro-F1 | mS2 |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for r in metrics:tab+=f"| {r['arm']} | {r['correct']}/122 | "+' | '.join(f'{r[k]*100:.6f}%' for k in ['accuracy','mAP','mAUC','F1','mS2'])+' |\n'
    edge=next(r for r in edges if r['before']=='S_SINGLE_READOUT' and r['after']=='M_MEAN_READOUT')
    status='通过预定开发筛选，可以提交后续评审，但不代表独立泛化或创新成立。' if passed else '未通过预定开发筛选。保留本轮负结果和取舍，停止追加预算或搜索。'
    report=f'''## Material Passport

- 范围：同源、同初始化、同输入流、同预算的冻结上游读出适配。
- Verification Status: VERIFIED（严格step0与完整EI端点重放通过，指标由保存数组独立复算）。
- 研究问题：多图均值训练的额外作用能否超过普通单图读出适配？
- 数据：488拟合记录，122历史开发留出；患者独立性未知。

# 模块二：单图与多图均值读出适配匹配对照

## 1. 固定方案和实际执行

源EI来自新488上游，检查点SHA256`{p['EI_checkpoint_SHA256']}`。未加入MSRA、中位数修正或第三模块。两个原第二阶段分类头与原路由共9,226个已有参数分别复制并适配，不新增网络；编码器、INT、第一阶段头与全部原始缓冲区冻结。

两组各200次优化器调用，seed0、batch8，SGD lr0.001、momentum0.95、weight_decay0.0001；复用原CosineWithWarmup，warmup118、total5900、eta_min1e-7。第一次LR=0，两组均199次非零LR调用；这是固定小预算适配，不是原EI全程训练的重放或充分收敛证明。

两组共享200批真实训练增强与原随机第一阶段anchor。所有候选在同一正式记录内聚合，抽取时按原INT依赖计算。S组使用被原规则选中anchor的第二阶段CLS；M组使用同记录全部第二阶段CLS均值。两组CFP输入、第一阶段分数、ID、标签、批次顺序与增强完全一致。

冻结特征一次抽取后供两组读出优化复用，因为所训练的两个第二阶段头和路由不影响其上游CLS。这是合法训练内特征，绝非折外预测。第一批单图CLS读出与完整原EI单图逐值相同，每批均值读出与完整均值接口逐值相同；两组第0步全部122条分类分数、路由和融合logits均逐值复现对应冻结缓存。

训练记录使用正式936行平衡采样，共488条唯一记录，每类234行；dry只有15条唯一拟合记录。覆盖全部488条，122条无训练梯度。损失、prior_gaps=[1,0.001]与原detach边界不变，最终融合CE不直接训练分类头，原第二阶段辅助CE训练分类头。原路由先验问题未在本轮同时修改。

## 2. 结果

{tab}

M相对S纠正{edge['corrected']}例、新增{edge['new_errors']}例错误，净{edge['net_correct']:+d}；mAP变化{edge['mAP_change_pp']:+.6f}个百分点，Macro-F1变化{edge['F1_change_pp']:+.6f}个百分点。完整四类指标、分组、四类概率与逐记录取舍均保留，不能仅报告某一个上升指标。

预先固定的筛选结果：**{status}** 具体各项判定见`预定筛选判定.json`。即使只超过冻结均值，也不足以证明多图训练有独立作用，仍需比较S组和原EI；如仅排序变化而类别不变，不称为新增分类纠错。

## 3. 工程和冻结复核

两个训练后小头均已重新放回原完整EI的内存副本，分别通过实际单图与多图接口运行同一122记录，四类融合logits、CFP/OCT分数与路由全部逐值复现保存端点，最大差0。只加载六个授权训练张量，原编码器、INT与其他状态哈希不变；磁盘原检查点与源码未改动。两组最终CFP头参数与CFP分数仍逐值相同，说明其训练输入及独立辅助监督匹配。

两组只在第0与200步评价，无中间筛选，无额外种子、追加训练或调参。特征抽取实测{ex['seconds']:.3f}秒，读出训练及缓存评价实测{t['seconds']:.3f}秒，完整端点重放{production['seconds']:.3f}秒，总任务{job['seconds']:.3f}秒。阶段耗时包含各自构建/校验，不能作为完整端到端训练成本或纯推理FPS。原EI始终冻结，更新的是任务目录保存的9,226参数副本。

## 4. 能回答和不能回答的问题

本轮只检验当前冻结表征、小预算、原损失和原路由先验下的读出适配。它不能证明完整骨干多图训练是否有效，也不能证明两图冲突已能被可靠识别。无论结果方向如何，都不能据此断言所有均值方法或所有预算无效。

122虽在本轮上游之外，已经多次参与开发；患者映射缺失，dry留出仅4条。所有结论属于记录级探索，非独立患者泛化、统计显著或临床有效性证据。原Test和79例本轮均未访问。

11项解释自审：不混合不同上游/子集（辛普森），不由总分推断患者（生态），披露历史选择，未按标签筛子集（碰撞），披露类别支持（基础率），不承诺旧高分重现（均值回归），保留全部固定组（幸存者），不搜新配置（多重探索），固定预算和端点（自由度），不把局部对照外推唯一根因（因果），不由下降反推程序错误（反向因果）。

## 5. 停止

两组固定200步及完整端点复核均已完成，本轮停止。不以这122条重新搜索学习率、延长更新、改中位数或新增门控，不自动启动下一实验。
'''
    write('模块二匹配读出训练报告.md',report)
    jsave('completion_verified.json',dict(state='COMPLETE_FIXED_MATCHED_CONTROL_STOPPED',pass_development_gate=passed,original_source_unchanged=True,original_checkpoint_unchanged=True,readout_updates_each=200,production_replay='PASS_BITWISE',Test=False,dev79=False,M1=False,M3=False,median=False,no_automatic_followup=True,analysis_seconds=time.time()-started))
    files=sorted(q for q in HERE.rglob('*') if q.is_file() and q.name!='SHA256SUMS.txt')
    write('SHA256SUMS.txt','\n'.join(f'{sha(q)}  {q.relative_to(HERE).as_posix()}' for q in files)+'\n')
    print(json.dumps(dict(metrics=metrics,edges=edges,gates=gates,passed=passed,report=str(HERE/'模块二匹配读出训练报告.md')),ensure_ascii=True,indent=2))
if __name__=='__main__':main()
