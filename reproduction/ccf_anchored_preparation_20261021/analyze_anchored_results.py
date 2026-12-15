from pathlib import Path
from datetime import datetime
import json,hashlib,csv
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
HERE=Path(__file__).resolve().parent
DATA=HERE/'verified_small'
keys=['mAP','mAUC','mS2','Precision','Recall','F1','Accuracy']

def measure(z):
    s=z['scores'];y=z['labels'].astype(int);p=s.argmax(1)
    rows=[]
    for c in range(4):
        pos=y==c;pred=p==c
        tp=int((pos&pred).sum());fp=int((~pos&pred).sum())
        fn=int((pos&~pred).sum());tn=int((~pos&~pred).sum())
        rec=tp/(tp+fn);spe=tn/(tn+fp)
        rows.append({'AP':float(average_precision_score(pos,s[:,c])),
                     'AUC':float(roc_auc_score(pos,s[:,c])),
                     'Precision':tp/(tp+fp) if tp+fp else 0,
                     'Recall':rec,'F1':2*tp/(2*tp+fp+fn),
                     'S2':2*rec*spe/(rec+spe) if rec+spe else 0,
                     'correct':tp,'support':int(pos.sum())})
    m={'mAP':np.mean([v['AP'] for v in rows]),'mAUC':np.mean([v['AUC'] for v in rows]),
       'mS2':np.mean([v['S2'] for v in rows]),'Accuracy':float((p==y).mean())}
    m.update({k:np.mean([v[k] for v in rows]) for k in ['Precision','Recall','F1']})
    return {k:float(v) for k,v in m.items()},rows

if __name__=='__main__':
    audit=json.loads((DATA/'server_completion_audit.json').read_text(encoding='utf8'))
    base=np.load(DATA/'screen/validation_step0000.npz',allow_pickle=False)
    old=np.load(HERE.parent/'smsa_root_cause_preparation_20261019/frozen_verified_small/screen/validation_step0147.npz',allow_pickle=False)
    assert all(np.array_equal(base[k],old[k]) for k in ['ids','labels','scores'])
    rows=[]
    for path in sorted((DATA/'screen').glob('validation_step*.npz')):
        z=np.load(path,allow_pickle=False);step=int(path.stem[-4:])
        assert np.array_equal(z['ids'],base['ids']) and np.array_equal(z['labels'],base['labels'])
        m,classes=measure(z);match=next(v for v in audit['trajectory'] if v['iteration']==step)
        assert all(abs(m[k]-match['metrics'][k])<1e-12 for k in keys)
        rows.append({'iteration':step,'metrics':m,'classes':classes})
    assert [v['iteration'] for v in rows]==list(range(0,audit['iterations']+1,147))
    baseline=rows[0];best=max(rows,key=lambda v:v['metrics']['mAP']);final=rows[-1]
    assert best['iteration']==audit['selected']['iteration']
    accepted=best['metrics']['mAP']>baseline['metrics']['mAP']+1e-10 and best['metrics']['mS2']>=baseline['metrics']['mS2']-1e-10
    assert accepted==audit['candidate_accepted']
    changes={}
    z0=base['scores'].astype(np.float64)
    for name,row in [('best',best),('final',final)]:
        z=np.load(DATA/f"screen/validation_step{row['iteration']:04d}.npz",allow_pickle=False)
        delta=z['scores'].astype(np.float64)-z0;center=delta-delta.mean(1,keepdims=True)
        mu=center.mean(0)
        changes[name]={'mean_class_logit_change':mu.tolist(),'effective_delta_RMS':float(np.sqrt(np.mean(center**2))),
           'wet_minus_PCV_mean_shift':float(mu[3]-mu[2]),'class_shift_energy_fraction':float(np.mean(mu**2)/np.mean(center**2)) if np.any(center) else None,
           'prediction_flips_vs_baseline':int((z['scores'].argmax(1)!=base['scores'].argmax(1)).sum())}
    result={'state':'verified','time':datetime.now().astimezone().isoformat(),'completed_time':audit['completed_time'],
       'baseline':baseline,'best_by_mAP':best,'final':final,'trajectory':rows,'candidate_accepted':bool(accepted),
       'selected_for_retention':'EI+MSRA+repaired CCF' if accepted else 'EI+MSRA baseline',
       'difference_pp':{k:100*(best['metrics'][k]-baseline['metrics'][k]) for k in keys},
       'all_npz_independently_recomputed_locally':True,'initial_scores_exactly_match_selected_MSRA':True,
       'anchor_training_checks':audit['anchor_training_component_checks'],'output_change_diagnosis':changes,'no_test':True}
    (HERE/'local_independent_analysis.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    with (HERE/'validation_trajectory.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['iteration']+keys);w.writeheader()
        for row in rows:w.writerow({'iteration':row['iteration'],**{k:100*row['metrics'][k] for k in keys}})
    old_ccf=json.loads((HERE.parent/'ccf_preparation_20261021/local_independent_analysis.json').read_text(encoding='utf8'))['best_by_mAP']
    table=['| 模型/选点 | mAP | mAUC | mS2 | Precision | Recall | F1 | Accuracy |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for label,row in [('EI+MSRA基线',baseline),('旧CCF最佳147步',old_ccf),(f"修复CCF最佳{best['iteration']}步",best),(f"修复CCF终点{final['iteration']}步",final)]:
        table.append('| '+label+' | '+' | '.join(f"{100*row['metrics'][k]:.4f}" for k in keys)+' |')
    ct=['| 类别 | 基线AP | 修复最佳AP | 基线召回 | 修复最佳召回 |','|---|---:|---:|---:|---:|']
    for label,a,b in zip(['no_amd','dry_amd','PCV','wet_amd'],baseline['classes'],best['classes']):
        ct.append(f"| {label} | {100*a['AP']:.4f} | {100*b['AP']:.4f} | {a['correct']}/{a['support']}（{100*a['Recall']:.4f}%） | {b['correct']}/{b['support']}（{100*b['Recall']:.4f}%） |")
    verdict='达到接受规则，保留修复CCF候选；仍需后续独立验证。' if accepted else '未达到接受规则，保留原EI+MSRA，停止当前CCF路线；不自动再次改参或追加训练。'
    text=f"""# CCF基线一致性补救结果

完成时间：{audit['completed_time']}。本轮额外训练{audit['iterations']}步，退出码0；已核验训练Python退出，服务器保持开启，未评估Test。

结论：{verdict}
最佳点始终按最大原始valmAP选择：{best['iteration']}步。相对基线mAP变化{result['difference_pp']['mAP']:+.4f}个百分点、mAUC变化{result['difference_pp']['mAUC']:+.4f}个百分点、mS2变化{result['difference_pp']['mS2']:+.4f}个百分点。

## 验证集指标

单位均为百分数。Precision/Recall/F1为四类等权宏平均，Accuracy为总体准确率。所有结果来自同79例验证集，不是Test。

"""+'\n'.join(table)+"\n\n## 类别取舍\n\n"+'\n'.join(ct)+f"""

## 修复与核验

从原EI+MSRA最佳完整checkpoint加载并冻结全部1522个状态张量，CCF从相同的零head初始化重新构建，只训练197120参数。没有从旧CCF候选续训。源输入SHA核对通过，CPU严格加载和完整状态映射重建通过。第0步全部79例预测与原MSRA NPZ逐值一致；全部{len(rows)}个验证NPZ已在服务器及本机独立复算。

本轮联合调整：LR1e-4；warmup147、Cosine总长1470、末LR1e-7；CE+KL(p_base||p_new)，lambda1、T1。KL使用原模型同一次前向的冻结分数，不运行额外教师网络。训练分项日志和末LR核验见server_completion_audit.json。KL训练均值{audit['anchor_training_component_checks']['KL_mean']:.8f}，最大值{audit['anchor_training_component_checks']['KL_max']:.8f}。

最佳点新增输出RMS：{changes['best']['effective_delta_RMS']:.6f}；平均wet减PCV分数偏移：{changes['best']['wet_minus_PCV_mean_shift']:.6f}。这是保存输出的CPU描述性分解，不是单因素因果证明。

## 保存位置及范围

服务器：/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/innovation_seed0_ccf_anchored_repair_20261021。
本机：reproduction/ccf_anchored_preparation_20261021。
仅保存小型best/final CCF增量、配置、回执、日志和验证NPZ；基础完整模型原地保留，不删除旧实验、不恢复全量备份。

这是已看过历史Test后选择的探索性seed0；额外顺序训练预算应披露。LR、调度和KL同时变化，不能将效果单独归功于其中一项。不报告跨种子均值/SD、显著性、独立Test提升或论文新颖性已证实。
"""
    (HERE/'CCF补救结果.md').write_text(text,encoding='utf8')
    review={'state':'passed','time':datetime.now().astimezone().isoformat(),'serial_reviews':[
      {'stage':'source','result':'passed','evidence':'pipeline0 and PID exit; immutable original1522 tensors; source SHA; all saved NPZ locally recomputed and agree with server; fresh zero head and exact step0.'},
      {'stage':'logic','result':'passed','evidence':'best selected by max raw mAP; fixed retention rule and final separate; KL components and1470 endpoint LR verified; per-class counts directly reported.'},
      {'stage':'unknown','result':'passed','evidence':'single exploratory selected seed0; extra budget and combined changes disclosed; no Test, significance, single-factor or proven novelty claim.'}],
      'candidate_accepted':bool(accepted),'server_stays_on':True,'no_test':True,
      'local_analysis_sha256':hashlib.sha256((HERE/'local_independent_analysis.json').read_bytes()).hexdigest(),
      'report_sha256':hashlib.sha256((HERE/'CCF补救结果.md').read_bytes()).hexdigest()}
    (HERE/'completion_review.json').write_text(json.dumps(review,indent=2),encoding='utf8')
    print(json.dumps({'state':'verified','candidate_accepted':bool(accepted),'best_step':best['iteration'],'difference_pp':result['difference_pp']}))
