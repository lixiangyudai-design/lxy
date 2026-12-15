"""Replay locked proposals with label-free, first-stage OCT confirmation."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
HISTORY = REPRO/'module3_slice_signal_repair_20261130'
CLASSES = ('no_amd','dry_amd','pcv','wet_amd')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (HERE/name).open('x',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def decisions(row, f, stage_index):
    target = CLASSES.index(row['target'])
    return dict(all_proposals_no_confirmation=True,
                anchor_first_stage_confirmation=int(f['anchor'][stage_index].argmax())==target,
                same_slice_first_stage_confirmation=int(f['same_slice'][stage_index].argmax())==target)


def main():
    spec = importlib.util.spec_from_file_location('prior_slice_audit',HISTORY/'audit.py')
    archived = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archived)
    old, a, split, setup = archived.load_archived()
    data_path = HERE/'verified_remote/candidate_first_stage.npz'
    receipt = json.loads((HERE/'verified_remote/completed.json').read_text())
    assert receipt['first_slice_exact'] and receipt['formal_test'] is False and receipt['training_updates']==0
    assert sha(data_path)==receipt['output_SHA256']
    conn = [json.loads(s) for s in (HERE/'connection.jsonl').read_text().splitlines()]
    hashes = next(x['hashes'] for x in reversed(conn) if x['event']=='retrieved')
    assert all(sha(HERE/'verified_remote'/k)==v for k,v in hashes.items())
    with np.load(data_path,allow_pickle=False) as npz:
        f = dict(npz)
    cases = HISTORY/'candidate_evidence.csv'
    assert sha(cases)=='2783de9acf9c55bf3b214e55f4268e65618385a86a71ae50e80a0ddd6591a17c'
    rows = read_csv(cases)
    request = read_csv(HERE/'candidate_evidence.csv')
    assert len(rows)==len(request)==len(set(f['ids']))==15
    index = {r:i for i,r in enumerate(f['ids'])}
    for r in request:
        j = index[r['record_id']]
        assert f['role'][j]==r['role'] and f['selected_slice_index'][j]==int(r['selected_slice_index'])
    totals, detail, classes = [], [], []
    for role,anchor_file in [('calibration97','anchor97.npz'),('development122','anchor122.npz')]:
        current = old.historical_input(role,**setup)
        ids, y, start = current['ids'],current['y'],current['base'].argmax(1)
        assert not set(ids)&set(split['upstream_ids'])
        lookup = {r:i for i,r in enumerate(ids)}
        base = current['old']
        base_pred = base.argmax(1)
        correct = base_pred==y
        with np.load(HERE/anchor_file,allow_pickle=False) as anchor:
            assert np.array_equal(ids,anchor['ids']) and np.array_equal(y,anchor['labels'])
            anchor_scores = anchor['OCT_first']
        outputs = dict(module2=current['base'],old_module3=base,
                       all_proposals_no_confirmation=base.copy(),anchor_first_stage_confirmation=base.copy(),
                       same_slice_first_stage_confirmation=base.copy())
        for row in [r for r in rows if r['role']==role]:
            rid = row['record_id']
            i,j = lookup[rid],index[rid]
            assert CLASSES[y[i]]==row['truth'] and CLASSES[start[i]]==row['initial'] and f['labels'][j]==y[i]
            assert np.array_equal(f['anchor'][j],anchor_scores[i])
            flags = decisions(row,f,j)
            initial,target = map(CLASSES.index,(row['initial'],row['target']))
            eligible = row['old_proposed']=='False' and base_pred[i]==initial
            if eligible:
                for name, passed in flags.items():
                    if passed:
                        z = outputs[name]
                        z[i,[initial,target]] = base[i,[target,initial]]
                        assert z[i].argmax()==target and np.array_equal(np.sort(z[i]),np.sort(base[i]))
            detail.append(dict(role=role,record_id=rid,truth=row['truth'],original=row['initial'],target=row['target'],
                               old_proposed=row['old_proposed'], eligible=eligible,outcome=row['outcome'],
                               same_slice_index=int(f['selected_slice_index'][j]),anchor_prediction=CLASSES[f['anchor'][j].argmax()],
                               same_slice_prediction=CLASSES[f['same_slice'][j].argmax()],
                               anchor_applied=eligible and flags['anchor_first_stage_confirmation'],
                               same_slice_applied=eligible and flags['same_slice_first_stage_confirmation']))
        for name, z in outputs.items():
            if name not in ('old_module3','module2'):
                assert np.array_equal(z[:,:2],base[:,:2])
                assert np.array_equal(np.sort(z,axis=1),np.sort(base,axis=1))
                assert np.array_equal(z[current['accepted']],base[current['accepted']])
            prediction = z.argmax(1)
            win = prediction==y
            scores = a.original.evaluate(z,y)['metrics']['softmax']
            totals.append(dict(role=role,variant=name,N=len(y),correct=int(win.sum()),
                               corrected_vs_old=int((win&~correct).sum()), harmed_vs_old=int((~win&correct).sum()),
                               **{k:scores[v] for k,v in old.METRIC_KEYS.items()}))
            for c,l in enumerate(CLASSES):
                mask = y==c
                classes.append(dict(role=role,variant=name,class_name=l,N=int(mask.sum()),correct=int((win&mask).sum()),
                    recall=scores['recall'][c],f1=scores['class_F1'][c],AP=scores['class_AP'][c],AUC=scores['class_AUC'][c],
                    **{f'pred_{k}':v for k,v in zip(CLASSES,scores['confusion_matrix'][c])}))
    labelled = {(r['role'],r['variant']):r for r in totals}
    role = 'development122'
    same = labelled[role,'same_slice_first_stage_confirmation']
    base = labelled[role,'old_module3']
    primary = ('correct','Macro_F1','mAP')
    retain = all(same[k]>=base[k] for k in primary) and any(same[k]>base[k] for k in primary)
    retain = retain and labelled['calibration97','same_slice_first_stage_confirmation']['correct']>=labelled['calibration97','old_module3']['correct']
    write('metrics.csv',totals)
    write('per_class.csv',classes)
    write('per_proposal.csv',detail)
    with (HERE/'replay_receipt.json').open('x',encoding='utf-8') as out:
        json.dump(dict(keep_for_follow_up=retain,protocol_SHA256=sha(HERE/'protocol.json'),
                       frozen_score_SHA256=sha(data_path),training_updates=0,formal_test_read=False),out,indent=2)
    print(json.dumps(dict(retain=retain,totals=totals)))


if __name__ == '__main__':
    main()
