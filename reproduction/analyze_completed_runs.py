"""Audit archived predictions, recompute metrics, and summarize training logs."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils import Evaluater

BASE=ROOT/'reproduction/remote_logs'
ARCHIVE=BASE/'completed_artifacts'
OUT=ROOT/'reproduction/comparison_20261018'
OUT.mkdir(exist_ok=True)
mapping=json.loads((ROOT/'datasplit/mapping_mmc-amd.json').read_text())
names=sorted(mapping,key=mapping.get)
gt=dict(line.split('\t') for line in (ROOT/'datasplit/mmc-amd_test/anno.txt').read_text().splitlines())
predroot=ARCHIVE/'out/mmc-amd_test/Predictions/mmc-amd_train_balance/mmc-amd_val/mmc_dinov2_b_ei_modal01_all_sgd_ft_448.json'
modelroot=ARCHIVE/'out/mmc-amd_train_balance/Models/mmc-amd_val'
paper={'mAP':.909,'mAUC':.959,'mS2':.887,'class_AP':[1.0,.916,.929,.789]}
runs=[];training=[];predicted=[];keys=list(gt);ys=np.array([mapping[gt[k]] for k in keys])
for run in range(3):
    path=predroot/f'runs_{run}'
    lines=[line.split('\t') for line in (path/'results.csv').read_text().splitlines()]
    assert len(lines)==len(gt)==79 and len({k for k,_ in lines})==79
    scores={k:list(map(float,v.split(','))) for k,v in lines}
    assert set(scores)==set(gt)
    scores=np.array([scores[k] for k in keys]);assert scores.shape==(79,4) and np.isfinite(scores).all()
    hist,recall,spec,f1,auc,ap,acc=Evaluater().evaluate(scores,ys,thre=.5)
    s2=np.divide(2*recall*spec,recall+spec,out=np.zeros(4),where=recall+spec>0)
    pred=scores.argmax(1);predicted.append(pred)
    cm=np.bincount(4*ys+pred,minlength=16).reshape(4,4)
    recomputed={'sensitivity':recall.mean(),'specificity':spec.mean(),'f1':f1.mean(),'auc':auc.mean(),'ap':ap.mean(),'accuracy':float(acc)}
    rows=list(csv.DictReader((path/'eval_results.csv').open()))
    for row in rows:assert abs(recomputed[row['']]-float(row['mean']))<=.000051,(run,row[''])
    runs.append({'seed':run,'mAP':float(ap.mean()),'mAUC':float(auc.mean()),'mS2':float(s2.mean()),
                 'accuracy':float(acc),'macro_F1':float(f1.mean()),'correct':int((pred==ys).sum()),
                 'class_AP':ap.tolist(),'class_recall':recall.tolist(),'class_specificity':spec.tolist(),
                 'class_S2':s2.tolist(),'confusion_matrix':cm.tolist(),'official_csv_verified':True})
    for stage,config in [('cfp','mmc_dinov2_b_modal0_sgd_mor3_448.json'),('oct','mmc_dinov2_b_modal1_sgd_mor3_448.json'),('fusion','mmc_dinov2_b_ei_modal01_all_sgd_ft_448.json')]:
        records=list(csv.DictReader((modelroot/config/f'runs_{run}/log.csv').open()))
        train=[r for r in records if r['train/loss']];val=[r for r in records if r['valid/ap']]
        best=max(val,key=lambda r:float(r['valid/ap']));last=val[-1]
        prior=[r for r in train if int(r['iteration'])<=int(best['iteration'])]
        window=prior[-146:] if prior else []
        training.append({'seed':run,'stage':stage,'steps':len(train),'validations':len(val),
                         'best_validation_iteration':int(best['iteration']),'best_validation_mAP':float(best['valid/ap']),
                         'best_validation_accuracy':float(best['valid/acc']),'final_validation_mAP':float(last['valid/ap']),
                         'validations_after_best':len(val)-1-val.index(best),'elapsed_seconds':float(last['total_time']),
                         'mean_augmented_batch_accuracy_near_best':float(np.mean([float(r['train/acc']) for r in window])) if window else None,
                         'mean_last_146_augmented_batch_accuracy':float(np.mean([float(r['train/acc']) for r in train[-146:]])),
                         'mean_last_146_total_loss':float(np.mean([float(r['train/loss']) for r in train[-146:]]))})
aggregate={}
for metric in ['mAP','mAUC','mS2','accuracy','macro_F1','class_AP','class_recall']:
    values=np.array([r[metric] for r in runs])
    aggregate[metric]={'mean':values.mean(axis=0).tolist(),'sample_std':values.std(axis=0,ddof=1).tolist()}
predicted=np.array(predicted)
all_wrong=np.all(predicted!=ys[None,:],axis=0)
disagreed=np.any(predicted!=predicted[0],axis=0)
class_counts={}
for split in ['train','train_balance','val','test']:
    labels=[line.split('\t')[1] for line in (ROOT/f'datasplit/mmc-amd_{split}/anno.txt').read_text().splitlines()]
    class_counts[split]={name:labels.count(name) for name in names}
report={'class_order':names,'paper_source':'arXiv2603.17514v2 Table3/Table5, DINOv2 MMC-AMD','paper':paper,
        'runs':runs,'aggregate':aggregate,'training':training,'split_class_counts':class_counts,
        'three_seed_prediction_disagreements':int(disagreed.sum()),
        'cases_misclassified_by_all_three':int(all_wrong.sum()),
        'persistent_errors_by_class':{name:int(np.sum(all_wrong&(ys==i))) for i,name in enumerate(names)},
        'gap_ours_minus_paper_percentage_points':{k:100*(aggregate[k]['mean']-paper[k]) for k in ['mAP','mAUC','mS2']},
        'caveats':['3 seeds on a fixed test split are not 3 independent test cohorts',
                   'A published point estimate with no seed distribution cannot establish statistical equivalence or a causal reason',
                   'S2 is computed per class then macro averaged; neither F1 nor harmonic mean of macro sensitivity/specificity',
                   'Training batch-window accuracy is augmentation-dependent and is not a new full-training-set evaluation']}
(OUT/'verified_analysis.json').write_text(json.dumps(report,indent=2)+'\n')
with (OUT/'three_run_comparison.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['metric','paper','ours_mean','ours_sample_std','ours_minus_paper_pp'])
    for metric in ['mAP','mAUC','mS2']:
        w.writerow([metric,paper[metric],aggregate[metric]['mean'],aggregate[metric]['sample_std'],report['gap_ours_minus_paper_percentage_points'][metric]])
print(json.dumps(report,indent=2))
