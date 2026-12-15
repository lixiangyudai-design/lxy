"""Recompute every saved validation point locally; no model inference."""
from pathlib import Path
from datetime import datetime
import csv
import hashlib
import json
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

HERE=Path(__file__).resolve().parent
DATA=HERE/'verified_small'
AUDIT=json.loads((DATA/'server_completion_audit.json').read_text())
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
    base=np.load(DATA/'screen/validation_step0000.npz',allow_pickle=False)
    old_path=HERE.parent/'smsa_root_cause_preparation_20261019/frozen_verified_small/screen/validation_step0147.npz'
    old=np.load(old_path,allow_pickle=False)
    assert all(np.array_equal(base[k],old[k]) for k in ['ids','labels','scores'])
    records=[]
    for f in sorted((DATA/'screen').glob('validation_step*.npz')):
        z=np.load(f,allow_pickle=False)
        assert np.array_equal(z['ids'],base['ids']) and np.array_equal(z['labels'],base['labels'])
        m,classes=measure(z);step=int(f.stem[-4:]);match=next(v for v in AUDIT['trajectory'] if v['iteration']==step)
        assert all(abs(m[k]-match['metrics'][k])<1e-12 for k in keys)
        assert np.allclose([v['AP'] for v in classes],match['metrics']['class_AP'],atol=1e-12,rtol=0)
        records.append({'iteration':step,'metrics':m,'classes':classes})
    assert [r['iteration'] for r in records]==list(range(0,1471,147))
    best=max(records,key=lambda r:r['metrics']['mAP']);baseline=records[0];final=records[-1]
    assert best['iteration']==AUDIT['selected']['iteration']
    accepted=best['metrics']['mAP']>baseline['metrics']['mAP']+1e-10 and best['metrics']['mS2']>=baseline['metrics']['mS2']-1e-10
    assert accepted==AUDIT['candidate_accepted']
    analysis={'state':'verified','time':datetime.now().astimezone().isoformat(),
              'completed_time':AUDIT['completed_time'],'all11_npz_independently_recomputed_locally':True,
              'initial_scores_exactly_match_selected_msra':True,'baseline':baseline,'best_by_mAP':best,'final':final,
              'candidate_accepted':bool(accepted),'selected_for_retention':'EI+MSRA baseline' if not accepted else 'EI+MSRA+CCF',
              'difference_pp':{k:100*(best['metrics'][k]-baseline['metrics'][k]) for k in keys},
              'trajectory':records,'no_test':True}
    (HERE/'local_independent_analysis.json').write_text(json.dumps(analysis,indent=2))
    with (HERE/'validation_trajectory.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['iteration']+keys);w.writeheader()
        for r in records:w.writerow({'iteration':r['iteration'],**{k:100*r['metrics'][k] for k in keys}})
    table=['| 模型/选点 | mAP | mAUC | mS2 | Precision | Recall | F1 | Accuracy |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for label,r in [('EI+MSRA基线',baseline),('EI+MSRA+CCF最佳mAP点（147步）',best),('CCF训练终点（1470步）',final)]:
        table.append('| '+label+' | '+' | '.join(f'{100*r["metrics"][k]:.4f}' for k in keys)+' |')
    classes=['no_amd','dry_amd','PCV','wet_amd']
    ct=['| 类别 | 基线AP | CCF最佳点AP | 基线召回（正确数） | CCF最佳点召回（正确数） |',
        '|---|---:|---:|---:|---:|']
    for c,a,b in zip(classes,baseline['classes'],best['classes']):
        ct.append(f'| {c} | {100*a["AP"]:.4f} | {100*b["AP"]:.4f} | {100*a["Recall"]:.4f}（{a["correct"]}/{a["support"]}） | {100*b["Recall"]:.4f}（{b["correct"]}/{b["support"]}） |')
    report=f'''# CCF seed0筛选结果与磁盘清理

训练完成时间：{AUDIT['completed_time']}。训练1470步，退出码0，已核验Python退出；11个验证时点的79例病例ID、标签一致。服务器保持开启，未评估Test。

结论：CCF最佳mAP点在147步，mAP相对EI+MSRA增加{analysis['difference_pp']['mAP']:.4f}个百分点，但mS2下降{-analysis['difference_pp']['mS2']:.4f}个百分点，不满足事先固定的“mAP严格改善且同点mS2不下降”规则。本轮不接受CCF，继续保留原EI+MSRA。未修改旧权重，也未追加训练。

## 验证集结果

单位均为百分数。Precision、Recall和F1为四类等权宏平均，Accuracy为总体准确率；mS2为逐类敏感度和特异度的调和平均后再等权平均。以下均为验证结果，不能与历史Test或论文Test直接相减。

'''+ '\n'.join(table)+'''

最佳点按最大原始valmAP选择，终点另列，不按mS2事后换点。最佳点总体正确病例数从67/79降至65/79，说明mAP排序改善没有同时转化为argmax分类改善。

## 类别取舍

'''+ '\n'.join(ct)+'''

wet AMD增加1例正确，同时dry AMD减少1例、PCV减少2例；不能据此判定CCF在整体上优于创新一。后期验证指标进一步降低是本次配置的观察，不把它当作优化失败或过拟合原因已被单因素证明。

## 核验与保留

原EI+MSRA完整checkpoint的SHA与原记录匹配，1522个原状态张量保持不变。197120个新增CCF参数独立训练；保存约0.8MB的best/final增量，CPU严格加载并重建完整状态映射通过。初始79例预测与既有MSRA最佳NPZ逐值相等。全部11个NPZ指标在服务器核验后，又在本机独立复算一致。

清理仅移除约17.7GiB的冗余旧tar。2362个归档文件与当前文件SHA完全一致，唯一不同的258B旧策略文件已另存，旧manifest和tar成员元数据也保留。磁盘从93%使用降至57%，可用约21.6GiB。数据集、原权重及实验记录保留。

服务器记录：/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/innovation_seed0_ccf_20261021。
基础完整权重仍在innovation_seed0_smsa_frozen_repair_20261019/outputs下；本任务增量依赖该基础checkpoint，不另存完整大模型。
本机记录：reproduction/ccf_preparation_20261021。

## 范围

这是在已选MSRA最佳模型上新增1470步的单seed0探索性验证筛选，起点和额外预算需披露，不是匹配冷启动对照。seed0在查看历史Test后选择；不报告跨种子均值/SD、显著性、独立Test收益或论文新颖性已成立。CCF机制改写借鉴CaMN（WACV2025），不包含其跨病例batch注意力或完整架构。
'''
    (HERE/'CCF筛选结果.md').write_text(report,encoding='utf8')
    review={'state':'passed','time':datetime.now().astimezone().isoformat(),
            'serial_reviews':[{'stage':'source','result':'passed','evidence':'pipeline0, exited Python, immutable base/source SHA, small checkpoint CPU shape/finite checks, all11 NPZ locally recomputed and equal server audit.'},
                              {'stage':'logic','result':'passed','evidence':'best raw mAP147, final1470 separately reported; fixed mS2 acceptance fails; retain prior EI+MSRA; four-class counts reconcile67 to65.'},
                              {'stage':'unknown','result':'passed','evidence':'one exploratory selected seed0, additional training budget, validation only; no claim of Test gains, significance, causal root cause or proven novelty.'}],
            'candidate_accepted':bool(accepted),'server_stays_on':True,'no_test':True,
            'local_analysis_sha256':hashlib.sha256((HERE/'local_independent_analysis.json').read_bytes()).hexdigest(),
            'report_sha256':hashlib.sha256((HERE/'CCF筛选结果.md').read_bytes()).hexdigest()}
    (HERE/'completion_review.json').write_text(json.dumps(review,indent=2))
    print(json.dumps({'state':'verified','candidate_accepted':bool(accepted),'best_step':best['iteration'],
                      'completed_time':AUDIT['completed_time'],'difference_pp':analysis['difference_pp']}))
