"""Recompute outcomes, confirm the shared baseline, and isolate changes in OCT scores."""
import csv
import hashlib
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'module3_cwa_matched_20261130'


def load_checked(name, digest):
    path = PREVIOUS / f'{name}.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    spec = importlib.util.spec_from_file_location(f'cwa_previous_{name}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_table(name, rows):
    with (HERE / name).open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def correct_margin(scores, labels):
    row = np.arange(len(labels))
    competitors = scores.copy()
    competitors[row, labels] = -np.inf
    return scores[row, labels] - competitors.max(axis=1)


def main():
    verify = load_checked('verify', '48f6ea64d75d4f5fab842281c3639b2b36a8ee77b796196906c74db457fafe26')
    verify.HERE = HERE
    verify.main()
    analyze = load_checked('analyze_oct', '8772271baf4e21bd71572b33b30cf792077a14b9570fbf07216e16c468912158')
    prior = PREVIOUS / 'verified_remote' / 'predictions.npz'
    assert hashlib.sha256(prior.read_bytes()).hexdigest() == 'd8353d77bbb9040176ea9b2500c90c8ea18ff508a64b4e871bd55dffad7e39f3'
    with np.load(HERE / 'verified_remote' / 'predictions.npz', allow_pickle=False) as archive:
        current = dict(archive)
    with np.load(prior, allow_pickle=False) as archive:
        previous = dict(archive)
    with np.load(HERE / 'development_reference.npz', allow_pickle=False) as archive:
        reference = dict(archive)
    for key in ('ids', 'labels', 'm1_switched', *(k for k in current if k.startswith('frozen_baseline_'))):
        assert np.array_equal(current[key], previous[key]), key
    write_table('oct_and_route_diagnostics.csv', analyze.analyze(current, reference))

    classes = ('no_amd', 'dry_amd', 'pcv', 'wet_amd')
    y = current['labels']
    indicators = []
    for mode, data in [('multiplicative', previous), ('additive', current)]:
        for layer in ('mean_oct', 'final'):
            base = current[f'frozen_baseline_{layer}']
            base_ok = base.argmax(1) == y
            for arm in ('aligned', 'shifted'):
                scored = data[f'{arm}_{layer}']
                predictions = scored.argmax(1)
                gap = correct_margin(scored, y) - correct_margin(base, y)
                for label, mask in [('all', np.ones_like(base_ok)), *[(name, y == i) for i, name in enumerate(classes)]]:
                    indicators.append(dict(mode=mode, arm=arm, layer=layer, class_name=label,
                        predicted_category_changes=int((mask & (base.argmax(1) != predictions)).sum()),
                        score_rows_changed=int((mask & (scored != base).any(1)).sum()),
                        max_abs_score_change=float(np.abs(scored - base)[mask].max()),
                        average_margin_change=float(gap[mask].mean()),
                        original_errors_closer=int((mask & ~base_ok & (gap > 0)).sum()),
                        original_errors_farther=int((mask & ~base_ok & (gap < 0)).sum()),
                        original_errors_same_margin=int((mask & ~base_ok & (gap == 0)).sum())))
    write_table('additive_vs_multiplicative.csv', indicators)
    print('PASS exact shared baseline and frozen-route score reconstruction')


if __name__ == '__main__':
    main()
