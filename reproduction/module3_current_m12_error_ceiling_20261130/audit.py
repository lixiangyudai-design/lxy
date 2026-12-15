"""Read-only upper bound on correction using the current selected branch scores."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog
import torch

HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
SOURCE = REPRO / 'module3_oct_prefix_matched_20261130'
sys.path.insert(0, str(REPRO / 'ei_dsmil_patch_interface_20261108'))
from median_readout import CenteredMedianEvidence

CLASSES = ('no_amd', 'dry_amd', 'pcv', 'wet_amd')
TOL = 1e-8


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_npz(path, digest):
    assert sha(path) == digest, path
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def maximum_margin(rows, correct):
    """Maximize the minimum true-class gap across the three wrong classes."""
    rows = np.asarray(rows, dtype=np.float64)
    k = len(rows)
    others = np.arange(len(CLASSES)) != correct
    gaps = rows[:, [correct]] - rows[:, others]
    a = np.column_stack((-gaps.T, np.ones(gaps.shape[1])))
    result = linprog(np.r_[np.zeros(k), -1.], A_ub=a, b_ub=np.zeros(len(a)),
                     A_eq=np.r_[np.ones(k), 0.][None, :], b_eq=[1.],
                     bounds=[(0., 1.)] * k + [(None, None)], method='highs')
    assert result.success, result.message
    margin = float(result.x[-1])
    assert abs(float((result.x[:-1] @ gaps).min()) - margin) < 1e-7
    return margin


def gap(scores, correct):
    return float(scores[correct] - np.delete(scores, correct).max())


def verdict(margin):
    if abs(margin) <= TOL:
        return 'tie_at_best'
    return 'strictly_reachable' if margin > 0 else 'unreachable'


def main():
    path_baseline = SOURCE/'verified_remote/predictions.npz'
    path_reference = SOURCE/'development_reference.npz'
    baseline_sha = '1ceabb59846796d31af4d40e90933f2fc10e64e3bffa068bf7716469bdfd606c'
    reference_sha = '7b9d8d75369f8b884ed4204d3a8d0be9248abe47623363418409c7121e6f7df7'
    baseline = checked_npz(path_baseline, baseline_sha)
    ref = checked_npz(path_reference, reference_sha)
    for key in ('ids', 'labels', 'm1_switched'):
        assert np.array_equal(ref[key], baseline[key])
    switch, labels = ref['m1_switched'], ref['labels']
    counts, bounds = ref['counts'], ref['offsets']
    assert len(set(ref['ids'])) == 79 and np.array_equal(np.diff(bounds), counts)
    cfp = np.where(switch[:, None], ref['rank_f'], ref['base_f'])
    assert np.array_equal(baseline['frozen_baseline_mean_oct'], np.where(switch[:, None], ref['rank_mean_oct'], ref['base_mean_oct']))
    assert np.array_equal(baseline['frozen_baseline_g'], np.where(switch[:, None], ref['rank_g'], ref['base_g']))
    slices = np.where(np.repeat(switch, counts)[:, None], ref['rank_slice_scores'], ref['base_slice_scores'])
    assert np.array_equal(baseline['frozen_baseline_slice_scores'], slices)
    mean = torch.from_numpy(baseline['frozen_baseline_mean_oct'])
    bags = [torch.from_numpy(slices[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]
    with torch.inference_mode():
        adjusted = CenteredMedianEvidence()(mean, bags).numpy()
    oct_branch = np.where((counts == 3)[:, None], mean.numpy(), adjusted)
    fuse = (np.stack((cfp, oct_branch), axis=1) * baseline['frozen_baseline_g'][:, :, None]).sum(1)
    assert np.array_equal(fuse, baseline['frozen_baseline_final'])
    rows = []
    for i in np.flatnonzero(fuse.argmax(1) != labels):
        y = int(labels[i])
        a, b = bounds[i:i+2]
        branch = np.stack([cfp[i], oct_branch[i]])
        best_branch = maximum_margin(branch, y)
        best_slice = maximum_margin(np.concatenate((branch, slices[a:b])), y)
        assert best_slice >= best_branch - TOL
        rows.append(dict(record_id=ref['ids'][i], truth=CLASSES[y], prediction=CLASSES[fuse[i].argmax()],
                         OCT_count=int(counts[i]), CFP_prediction=CLASSES[cfp[i].argmax()],
                         OCT_prediction=CLASSES[oct_branch[i].argmax()],
                         slice_predictions='|'.join(CLASSES[p] for p in slices[a:b].argmax(1)),
                         baseline_margin=gap(fuse[i], y), branch_best_margin=best_branch,
                         branch_status=verdict(best_branch), all_slices_best_margin=best_slice,
                         all_slices_status=verdict(best_slice)))
    assert len(rows) == 11
    for field in ('branch_status', 'all_slices_status'):
        print(field, {k: sum(r[field] == k for r in rows) for k in ('strictly_reachable', 'tie_at_best', 'unreachable')})
    for row in rows:
        print(row['truth'], row['prediction'], row['CFP_prediction'], row['OCT_prediction'], row['slice_predictions'],
              round(row['branch_best_margin'], 4), round(row['all_slices_best_margin'], 4))
    with (HERE/'error_reachability.csv').open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    receipt = dict(development=79, errors=11, baseline_exact=True, patient_independence='UNKNOWN',
                   scope='Convex combinations of the selected CFP and OCT branch logits plus existing OCT slice logits. True classes are used only to compute an optimistic mathematical upper bound.',
                   positive_margin_tolerance=TOL, checkpoint_updates=0, new_model_forward=False, test_read=False,
                   source_SHA256={str(path_baseline): baseline_sha, str(path_reference): reference_sha})
    with (HERE/'receipt.json').open('x', encoding='utf-8') as f:
        json.dump(receipt, f, indent=2)


if __name__ == '__main__':
    main()
