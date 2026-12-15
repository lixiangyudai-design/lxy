"""Recompute published CSV metrics and both OCT and fusion case changes."""
import csv
import hashlib
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / 'module3_cwa_matched_20261130'


def external(name, digest):
    path = SHARED/f'{name}.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    spec = importlib.util.spec_from_file_location(f'checked_{name}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def table(name, rows):
    with (HERE/name).open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    peer = external('verify', '48f6ea64d75d4f5fab842281c3639b2b36a8ee77b796196906c74db457fafe26')
    peer.HERE = HERE
    peer.main()
    analyze = external('analyze_oct','8772271baf4e21bd71572b33b30cf792077a14b9570fbf07216e16c468912158')
    with np.load(HERE/'verified_remote/predictions.npz', allow_pickle=False) as file:
        data = dict(file)
    with np.load(HERE/'development_reference.npz', allow_pickle=False) as file:
        reference = dict(file)
    alias = {'frozen_baseline': 'frozen_baseline', 'aligned': 'block10', 'shifted': 'block12'}
    mapped = {k: data[k] for k in ('labels', 'm1_switched')}
    for alias_name, actual in alias.items():
        for tag in ('mean_oct', 'slice_scores', 'g', 'final'):
            mapped[f'{alias_name}_{tag}'] = data[f'{actual}_{tag}']
    diagnostics = analyze.analyze(mapped, reference)
    for row in diagnostics:
        row['arm'] = alias[row['arm']]
    table('oct_and_route_diagnostics.csv', diagnostics)
    y = data['labels']
    old = data['frozen_baseline_final'].argmax(1)
    changed = []
    checks = []
    for arm in ('block10', 'block12'):
        scores = data[arm+'_final']
        pred = scores.argmax(1)
        score_diff = np.any(scores != data['frozen_baseline_final'], axis=1)
        comparisons = pred != old
        for i in np.flatnonzero(comparisons):
            changed.append(dict(arm=arm, record_id=data['ids'][i], truth=peer.CLASS_NAMES[y[i]],
                                before=peer.CLASS_NAMES[old[i]], after=peer.CLASS_NAMES[pred[i]],
                                repaired=bool(pred[i] == y[i]), harmed=bool(old[i] == y[i])))
        checks.append(dict(arm=arm, final_scores_changed=int(score_diff.sum()),
                           final_categories_changed=int(comparisons.sum()),
                           oct_scores_changed=int(np.any(data[arm+'_mean_oct'] != data['frozen_baseline_mean_oct'], axis=1).sum())))
    table('score_change_counts.csv', checks)
    if changed:
        table('changed_cases.csv', changed)
    print('PASS fixed-route score reconstruction and paired category audit')


if __name__ == '__main__':
    main()
