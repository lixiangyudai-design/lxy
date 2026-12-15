"""Verify pairing and compare the only predeclared endpoint."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
sys.path.insert(0, str(REPRO.parent))
from reproduction.demo_metric_audit_20261022.single_label_metrics import CLASS_NAMES, evaluate

CONTROL = REPRO/'msra_supcon_paired_screen_20261101/verified_download/CE_ONLY'
RANK = HERE/'verified_remote_bf16'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, data):
    with (HERE/name).open('x', encoding='utf8') as file:
        json.dump(data,file,indent=2,ensure_ascii=False)


def table(name, rows):
    with (HERE/name).open('x', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_npz(path):
    with np.load(path,allow_pickle=False) as file:
        return dict(file)


def core(logits, labels):
    group = (labels==2) | (labels==3)
    z = logits.astype(np.float64)
    metrics = evaluate(z, labels)['metrics']['softmax']
    cm = np.array(metrics['confusion_matrix'])
    return dict(correct=int(cm.trace()), n=len(labels), accuracy=metrics['accuracy'],
                mAP=metrics['mAP'],mAUC=metrics['mAUC'],mS2=metrics['mS2'],
                MacroPrecision=metrics['Precision'],MacroRecall=metrics['Recall'],MacroF1=metrics['F1'],
                pairwise_auc=float(roc_auc_score(labels[group]==3,z[group,3]-z[group,2])),
                pcv_to_wet=int(cm[2,3]),wet_to_pcv=int(cm[3,2]), model_metrics=metrics)


def difference(before, after, labels):
    return dict(changed=int((before!=after).sum()),
                corrected=int(((before!=labels)&(after==labels)).sum()),
                harmed=int(((before==labels)&(after!=labels)).sum()))


def main():
    expected = read(HERE/'input_manifest.json')
    for path, checksum in expected.items():
        name = Path(path).name
        if '/CE_ONLY/' in path:
            assert sha(CONTROL/name)==checksum, name
    for path, checksum in read(RANK/'download_SHA256.json').items():
        assert sha(RANK/Path(path).name)==checksum, path
    complete=read(RANK/'completed.json')
    assert complete['iterations']==147 and complete['arm']=='CE_RANK'
    assert complete['train_batches_paired'] and complete['base_state_unchanged'] and complete['no_test']
    assert sha(RANK/'endpoint147_adapter.pt')==complete['checkpoint_sha256']
    assert read(RANK/'exit.json')['exit_code']==0
    assert read(RANK/'training_batch_trace.json')==read(CONTROL/'training_batch_trace.json')
    init = [read(k/'initialization.json') for k in (CONTROL,RANK)]
    assert all(init[0][key]==init[1][key] for key in (
        'base_state_sha256','adapter_state_sha256','initial_adapter_sha256',
        'seed','fresh_optimizer','additional_update_budget'))
    start, replay, ce, rank = [load_npz(x) for x in (
        CONTROL/'validation_step0000.npz',RANK/'validation_step0000.npz',
        CONTROL/'validation_step0147.npz',RANK/'validation_step0147.npz')]
    assert all(np.array_equal(start[k],replay[k]) for k in start)
    labels=start['labels']
    assert len(labels)==len(set(start['ids']))==79
    assert all(np.array_equal(start[k],z[k]) for z in (ce,rank) for k in ('ids','labels','counts'))
    baseline_off=None
    old=REPRO/'ei_mmc_legacy_three_modules_pooled_audit_20261123'
    pins=read(old/'server_delivery.json')
    def base_variant(key):
        rel=f'frozen_upstream/MSRA_{key}.npz'
        assert sha(old/rel)==pins[rel]
        return load_npz(old/rel)
    on=base_variant('ON')
    if all(np.array_equal(start[k],on[k]) for k in ('ids','labels','counts')) and np.array_equal(start['single'],on['single_logits']):
        off=base_variant('OFF')
        assert all(np.array_equal(on[k],off[k]) for k in ('ids','labels','counts'))
        baseline_off=off['single_logits']
    stats={}
    overall=[]
    classwise=[]
    generated={}
    for mode in ('single','mean'):
        scores={k:x[mode] for k,x in [('initial_MSRA',start),('CE_ONLY147',ce),('CE_RANK147',rank)]}
        if mode=='single' and baseline_off is not None:
            scores={'original_EI':baseline_off,**scores}
        generated[mode]=scores
        pred={k:x.argmax(1) for k,x in scores.items()}
        stats[mode]={}
        for model,z in scores.items():
            result=core(z,labels)
            stats[mode][model]=result
            overall.append(dict(mode=mode,model=model,**{k:v for k,v in result.items() if k!='model_metrics'},
                **{f'versus_init_{k}':v for k,v in difference(pred['initial_MSRA'],pred[model],labels).items()},
                **{f'versus_CE_{k}':v for k,v in difference(pred['CE_ONLY147'],pred[model],labels).items()}))
            m=result['model_metrics']
            for i,c in enumerate(CLASS_NAMES):
                classwise.append(dict(mode=mode,model=model,class_name=c,support=m['class_support'][i],
                    correct=m['confusion_matrix'][i][i],precision=m['class_precision'][i],recall=m['recall'][i],
                    F1=m['class_F1'][i],AP=m['class_AP'][i],AUC=m['class_AUC'][i],specificity=m['specificity'][i]))
    stat=stats['single']
    base,cand=stat['CE_ONLY147'],stat['CE_RANK147']
    conditions={
        'higher_PCV_wet_AUC':cand['pairwise_auc']>base['pairwise_auc'],
        'no_more_PCV_to_wet':cand['pcv_to_wet']<=base['pcv_to_wet'],
        'no_more_wet_to_PCV':cand['wet_to_pcv']<=base['wet_to_pcv'],
        'correct_count_no_lower':cand['correct']>=base['correct'],
        'PCV_wet_recall_no_lower':all(cand['model_metrics']['recall'][i]>=base['model_metrics']['recall'][i] for i in (2,3))}
    outputs=[]
    for i,(rid,label) in enumerate(zip(start['ids'],labels)):
        row=dict(record_id=rid,truth=CLASS_NAMES[label])
        for model,z in generated['single'].items():
            row[f'{model}_pred']=CLASS_NAMES[z[i].argmax()]
            for j,c in enumerate(CLASS_NAMES):
                row[f'{model}_{c}_logit']=float(z[i,j])
        row['corrected_vs_CE']=rank['single'][i].argmax()==label and ce['single'][i].argmax()!=label
        row['harmed_vs_CE']=rank['single'][i].argmax()!=label and ce['single'][i].argmax()==label
        outputs.append(row)
    with (RANK/'training_losses.csv').open(encoding='utf-8-sig',newline='') as handle:
        trained=list(csv.DictReader(handle))
    assert [int(x['step']) for x in trained]==list(range(1,148))
    pair_counts=[int(x['pairs']) for x in trained]
    table('总体指标.csv',overall)
    table('逐类指标.csv',classwise)
    table('逐记录变化.csv',outputs)
    details=dict(state='PASS' if all(conditions.values()) else 'NOT_PASSED',
                 conditions=conditions,paired_updates=len(trained),
                 batches_with_rank=sum(x>0 for x in pair_counts),pairs=sum(pair_counts),
                 exact_step0=True, exact_tensor_hash_trace=True,
                 EI_without_adapter_exactly_aligned=baseline_off is not None, metrics=stats)
    save('comparison.json',details)
    for result in overall:
        print(result)
    print('GATES',conditions,'pair batches',details['batches_with_rank'],'pairs',details['pairs'])


if __name__=='__main__':
    main()
