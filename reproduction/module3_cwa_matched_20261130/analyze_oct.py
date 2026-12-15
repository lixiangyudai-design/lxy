"""Check whether the frozen OCT head benefits and whether route shifts explain results."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ei_dsmil_patch_interface_20261108'))
from median_readout import CenteredMedianEvidence


def analyze(pred, reference):
    y = pred['labels']
    frozen_route = pred['frozen_baseline_g']
    f = np.where(pred['m1_switched'][:, None], reference['rank_f'], reference['base_f'])
    counts, bounds = reference['counts'], reference['offsets']
    prior_oct = pred['frozen_baseline_mean_oct']
    prior_fused = pred['frozen_baseline_final']
    oct_ok = prior_oct.argmax(1) == y
    fusion_ok = prior_fused.argmax(1) == y
    indices = np.arange(len(y))
    labels = ('no_amd', 'dry_amd', 'pcv', 'wet_amd')

    def margin(z):
        scores = z.copy()
        scores[indices, y] = -np.inf
        return z[indices, y] - scores.max(1)

    rows = []
    for arm in ('frozen_baseline', 'aligned', 'shifted'):
        oct_logits = pred[arm+'_mean_oct']
        fusion = pred[arm+'_final']
        per_view = pred[arm+'_slice_scores']
        route = pred[arm+'_g']
        bags = [torch.from_numpy(per_view[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]
        corrected = CenteredMedianEvidence()(torch.from_numpy(oct_logits), bags).numpy()
        chosen = np.where((counts == 3)[:, None], oct_logits, corrected)
        modalities = np.stack((f, chosen), axis=1)
        assert np.array_equal((modalities * route[:, :, None]).sum(1), fusion)
        fixed = (modalities * frozen_route[:, :, None]).sum(1)
        oct_hit = oct_logits.argmax(1) == y
        hit = fusion.argmax(1) == y
        fix_hit = fixed.argmax(1) == y
        for label, mask in [('all', np.ones(len(y), dtype=bool)), *[(k, y == i) for i, k in enumerate(labels)]]:
            rows.append(dict(arm=arm, class_name=label, N=int(mask.sum()),
                             oct_correct=int((mask & oct_hit).sum()), oct_repairs=int((mask & ~oct_ok & oct_hit).sum()),
                             oct_harms=int((mask & oct_ok & ~oct_hit).sum()),
                             oct_correct_margin_change=float((margin(oct_logits) - margin(prior_oct))[mask].mean()),
                             final_correct=int((mask & hit).sum()), final_repairs=int((mask & ~fusion_ok & hit).sum()),
                             final_harms=int((mask & fusion_ok & ~hit).sum()), fixed_route_correct=int((mask & fix_hit).sum()),
                             average_oct_route_change=float((route[:, 1] - frozen_route[:, 1])[mask].mean())))
    return rows


if __name__ == '__main__':
    with np.load(HERE/'verified_remote/predictions.npz', allow_pickle=False) as pred, np.load(HERE/'development_reference.npz', allow_pickle=False) as ref:
        rows = analyze(dict(pred), dict(ref))
    with (HERE/'oct_and_route_diagnostics.csv').open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
