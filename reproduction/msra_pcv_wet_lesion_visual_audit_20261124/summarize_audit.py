"""Join the completed blind review and reproduce paired margin diagnostics."""
from pathlib import Path
from collections import Counter
from itertools import product
import csv
import json

import numpy as np
from sklearn.metrics import roc_auc_score

import seal_visual_cohort as cohort


HERE = Path(__file__).resolve().parent
MARKS = (
    'dark_pocket_candidate', 'rpe_elevation_candidate',
    'sharp_peak_candidate', 'subrpe_ring_candidate',
)


def write_csv(name, rows):
    with (HERE/name).open('x', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze_margins(split, off_path, on_path):
    with np.load(off_path, allow_pickle=False) as off, np.load(on_path, allow_pickle=False) as on:
        y = off['labels']
        n = len(y)
        assert np.array_equal(y, on['labels']) and np.array_equal(off['ids'], on['ids'])
        logits = [x['single_logits'].astype(float) for x in (off, on)]
        weights = [x['single_route'].astype(float) for x in (off, on)]
        branches = [np.stack([x[f'single_{m}_logits'].astype(float)
                              for m in ('CFP', 'OCT')], 1) for x in (off, on)]
        errs = [float(np.max(np.abs((weight[:, :, None] * scores).sum(1)-fused)))
                for weight, scores, fused in zip(weights, branches, logits)]
        assert max(errs) < 0.00001, errs
        margin = [x[:, 3]-x[:, 2] for x in logits]
        branch_margin = [x[:, :, 3]-x[:, :, 2] for x in branches]
        contribution = (weights[0]+weights[1])/2*(branch_margin[1]-branch_margin[0])
        route = ((branch_margin[0]+branch_margin[1])/2*(weights[1]-weights[0])).sum(1)
        shift = margin[1]-margin[0]
        residual = shift - contribution.sum(1)-route
        assert np.max(np.abs(residual)) < 0.00002
        preds = [x.argmax(1) for x in logits]
        group = (y == 2) | (y == 3)
        pred_moves = {}
        for truth, error, name in [(2,3,'PCV_to_wet'),(3,2,'wet_to_PCV')]:
            a,b = (p==error for p in preds)
            rows = y==truth
            pred_moves[name] = dict(before=int((rows & a).sum()),after=int((rows & b).sum()),
                                    exits=int((rows & a & ~b).sum()),entries=int((rows & ~a & b).sum()))
        return {
            'split': split, 'n': n, 'PCV':int((y==2).sum()), 'wet':int((y==3).sum()),
            'margin_shift_positive_all':int((shift>0).sum()),
            'margin_shift_all_median':float(np.median(shift)),
            'margin_shift_PCv_wet_median':float(np.median(shift[group])),
            'mean_contributions_all_CFP_OCT_route':[
                *contribution.mean(0).tolist(),float(route.mean())],
            'margin_shift_all_mean':float(shift.mean()),
            'fused_margin_auc_wet_vs_pcv':[
                roc_auc_score(y[group]==3,x[group]) for x in margin],
            'oct_margin_auc_wet_vs_pcv':[
                roc_auc_score(y[group]==3,x[group,1]) for x in branch_margin],
            'reconstructed_logit_max_abs_error':errs,
            'decomposition_max_abs_error':float(np.max(np.abs(residual))),
            'reciprocal_error_counts':pred_moves
        }


def main():
    with (HERE/'blind_observations.csv').open(encoding='utf-8-sig', newline='') as file:
        observations = {r['blind_id']:r for r in csv.DictReader(file)}
    key = cohort.read(HERE/'case_key.json')
    assert len(key) == len(observations) == 42
    assert set(observations) == {r['blind_id'] for r in key}
    assert all(row[k] in ('Y','N','U') for row in observations.values() for k in MARKS)
    cases = []
    for r in key:
        row = dict(**r, **{k:v for k,v in observations[r['blind_id']].items() if k!='blind_id'})
        row['shared_shape_candidate'] = (
            'Y' if 'Y' in (row[MARKS[0]],row[MARKS[1]])
            else 'N' if 'U' not in (row[MARKS[0]],row[MARKS[1]]) else 'U'
        )
        row['fused_margin_shift'] = r['msra_preference']-r['original_preference']
        row['oct_margin_shift'] = r['oct_preference_after']-r['oct_preference_before']
        cases.append(row)
    write_csv('每张首图与分数对照.csv',cases)

    desc = []
    for split, truth, role in product(
        ('train','dev','all'),('PCV','wet AMD','all'),
        ('all', 'stable_correct','wet_rescued','PCV_harmed','prior_mutual_error'),
    ):
        rows = [r for r in cases if (split=='all' or r['split']==split)
                and (truth=='all' or r['truth']==truth) and (role=='all' or r['role']==role)]
        if not rows:
            continue
        info = dict(split=split,truth=truth,role=role,n=len(rows))
        for k in (*MARKS, 'shared_shape_candidate'):
            counts = Counter(r[k] for r in rows)
            info.update({f'{k}_{m}':counts[m] for m in ('Y','N','U')})
        desc.append(info)
    write_csv('逐组形态统计.csv',desc)
    numeric = [
        analyze_margins('train',*(cohort.TRAIN/f'MSRA_{s}_train610.npz' for s in ('OFF','ON'))),
        analyze_margins('dev',*(cohort.DEV/f'frozen_upstream/MSRA_{s}.npz' for s in ('OFF','ON'))),
    ]
    with (HERE/'全量分数复算.json').open('x',encoding='utf8') as file:
        json.dump(numeric,file,indent=2)
    print(json.dumps(numeric,indent=2))
    for r in desc:
        if r['split']=='all' and r['truth']!='all':
            print(r['truth'],r['role'],r['n'],[(r[k+'_Y'],r[k+'_N'],r[k+'_U']) for k in (*MARKS,'shared_shape_candidate')])
    for r in cases:
        if r['role'] in ('PCV_harmed','wet_rescued','prior_mutual_error') or r['sharp_peak_candidate']=='Y':
            print(r['blind_id'],r['split'],r['truth'],r['role'],
                  [r[k] for k in MARKS],f"{r['original_preference']:.3f} -> {r['msra_preference']:.3f}")


if __name__ == '__main__':
    main()
