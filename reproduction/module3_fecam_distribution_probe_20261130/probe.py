"""Fixed cached readout study. No EI import or model forward."""

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
REPRODUCTION = HERE.parent
COHORT = REPRODUCTION / 'ei_correction_calibration_protocol_20261118'
HISTORY = REPRODUCTION / 'ei_m3_calibration97_pair_build_20261123'
sys.path.insert(0, str(REPRODUCTION / 'demo_metric_audit_20261022'))
from single_label_metrics import CLASS_NAMES, evaluate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save_csv(name, records):
    with (HERE / name).open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def load_verified():
    paths = [HERE / 'protocol.json', Path(__file__), Path(sys.modules['single_label_metrics'].__file__)]
    for path in ('split_execution.json', 'known_duplicates.json'):
        paths.append(COHORT / path)
    plan_path = HISTORY / 'protocol.json'
    data = HISTORY / 'server_results'
    completion = data / 'backbone_completed.json'
    adapter = data / 'training_completed.json'
    paths.extend([plan_path, completion, adapter])
    plan, receipts, msra = map(read, (plan_path, completion, adapter))
    split = read(COHORT / 'split_execution.json')
    assert digest(COHORT / 'split_execution.json') == plan['source_split_sha256']
    assert msra['unique_train_seen'] == 390 and msra['step'] == plan['MSRA_updates']
    assert msra['frozen_before_SHA256'] == msra['frozen_after_SHA256']
    fit_annotation = COHORT / 'collections/upstream_unique/anno.txt'
    for kind in ('CFP', 'OCT', 'EI'):
        path = COHORT / 'verified_download/stages' / kind / 'completed.json'
        receipt = read(path)
        assert receipt['checkpoint_SHA256'] == plan['stage_sha256'][kind]
        assert receipt['unique_seen'] == 390 and receipt['unique_train_ids_SHA256'] == digest(fit_annotation)
        paths.append(path)

    groups = []
    image_sets = []
    for role, file, key, count in [('upstream_unique', 'fit390.npz', 'upstream_ids', 390),
                                  ('calibration97', 'calibration97.npz', 'calibration_ids', 97)]:
        source = data / file
        annotation = COHORT / 'collections' / role / 'anno.txt'
        assert digest(source) == receipts['exports'][file]
        paths.extend([source, annotation])
        with np.load(source, allow_pickle=False) as archive:
            batch = dict(archive)
        records = [s.rsplit('\t', 1) for s in annotation.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
        assert batch['ids'].tolist() == split[key] == [a for a, _ in records]
        assert len(set(batch['ids'])) == count
        assert batch['labels'].tolist() == [CLASS_NAMES.index(b) for _, b in records]
        assert batch['cf'].shape == batch['oc'].shape == (count, 768)
        assert all(np.isfinite(v).all() for v in batch.values() if v.dtype.kind == 'f')
        assert np.array_equal((np.stack([batch['f'], batch['o']], axis=1) * batch['g'][:, :, None]).sum(1), batch['base'])
        groups.append(batch)
        image_sets.append({p for record in batch['ids'] for part in record.split(',') for p in part.split()})
    assert not set(groups[0]['ids']) & set(groups[1]['ids'])
    assert not image_sets[0] & image_sets[1]
    for duplicate in read(COHORT / 'known_duplicates.json'):
        assert not all(set(duplicate['paths']) & images for images in image_sets)
    return groups, paths, dict(ei_checkpoint=plan['stage_sha256']['EI'],
                              msra_checkpoint=msra['adapter_checkpoint_SHA256'])


def raw_features(data):
    return np.concatenate([data['cf'], data['oc']], axis=1).astype(np.float64)


def transform(fit, holdout):
    center, scale = fit.mean(0), fit.std(0)
    scale[scale <= 1e-12] = 1
    x = (fit - center) / scale
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    basis = vt[:8].T
    projected = x @ basis
    component_scale = projected.std(0)
    assert np.all(component_scale > 0)
    return projected / component_scale, (((holdout - center) / scale) @ basis) / component_scale


def distances(data, centers, covariances=None):
    gaps = data[:, None, :] - centers[None, :, :]
    if covariances is None:
        return -(gaps**2).sum(2)
    return -np.stack([(np.linalg.solve(np.linalg.cholesky(cov), delta.T)**2).sum(0)
                      for cov, delta in zip(covariances, gaps.transpose(1, 0, 2))], axis=1)


def run_readouts(x, y, holdout):
    classes, dim = len(CLASS_NAMES), x.shape[1]
    count = np.bincount(y, minlength=classes)
    assert min(count) > dim
    target = np.eye(classes)[y]
    design = np.column_stack((x, np.ones(len(x))))
    w = len(x) / (classes * count[y])
    penalty = np.diag([1.] * dim + [0.])
    coefs = np.linalg.solve(design.T @ (w[:, None] * design) + penalty,
                            design.T @ (w[:, None] * target))
    centers = np.stack([x[y == c].mean(0) for c in range(classes)])
    covs = np.stack([np.cov(x[y == c], rowvar=False, ddof=1) for c in range(classes)])
    df = count - 1
    shared = 0.95 * np.average(covs, axis=0, weights=df) + 0.05 * np.eye(dim)
    shrink = df / (df + 20.)
    shrunk = shrink[:, None, None] * covs + (1 - shrink[:, None, None]) * shared
    cov_shared = np.broadcast_to(shared, covs.shape)

    def score(a):
        return {'linear_ridge': np.column_stack((a, np.ones(len(a)))) @ coefs,
                'euclidean_prototype': distances(a, centers),
                'shared_covariance': distances(a, centers, cov_shared),
                'class_covariance': distances(a, centers, shrunk)}

    reference, predicted = score(x), score(holdout)
    scales = {name: float(np.sqrt(np.mean((z - z.mean(1, keepdims=True))**2))) for name, z in reference.items()}
    assert all(np.isfinite(v) and v > 0 for v in scales.values())
    logits = {name: z / scales[name] for name, z in predicted.items()}
    return logits, dict(training_class_counts=count.tolist(), covariance_class_weight=shrink.tolist(),
                        minimum_covariance_eigenvalue=np.linalg.eigvalsh(shrunk)[:, 0].tolist(),
                        head_training_score_scales=scales)


def main():
    (fit, holdout), paths, lineage = load_verified()
    with threadpool_limits(limits=1):
        x, t = transform(raw_features(fit), raw_features(holdout))
        logits, diagnostics = run_readouts(x, fit['labels'], t)
    logits = {'historical_reference': holdout['base'], **logits}
    y = holdout['labels']
    predicted = {name: z.argmax(1) for name, z in logits.items()}
    metrics, per_class, pairs = [], [], []
    for name, z in logits.items():
        result = evaluate(z, y)['metrics']
        m = result['softmax']
        metrics.append(dict(arm=name, N=len(y), correct=int((predicted[name] == y).sum()),
                            **{key: m[key] for key in ('accuracy', 'Precision', 'Recall', 'F1', 'mAP', 'mAUC', 'mS2')},
                            raw_mAP=result['raw']['mAP'], raw_mAUC=result['raw']['mAUC']))
        for c, label in enumerate(CLASS_NAMES):
            per_class.append(dict(arm=name, class_name=label, N=int((y == c).sum()),
                                  **{key: m[key][c] for key in ('recall', 'class_precision', 'class_F1', 'class_AP', 'class_AUC')},
                                  **{f'pred_{dst}': n for dst, n in zip(CLASS_NAMES, m['confusion_matrix'][c])}))
    target = predicted['class_covariance'] == y
    for name, pred in predicted.items():
        if name == 'class_covariance':
            continue
        correct = pred == y
        for label, mask in [('all', np.ones(len(y), dtype=bool)), *[(l, y == c) for c, l in enumerate(CLASS_NAMES)]]:
            pairs.append(dict(reference=name, class_name=label, N=int(mask.sum()),
                              corrected=int((~correct & target & mask).sum()), harmed=int((correct & ~target & mask).sum())))
    record_rows = [dict(record_id=rid, truth=CLASS_NAMES[cls],
                        **{name: CLASS_NAMES[pred[i]] for name, pred in predicted.items()},
                        **{f'{name}_{label}_logit': float(z[i, j]) for name, z in logits.items()
                           for j, label in enumerate(CLASS_NAMES)})
                   for i, (rid, cls) in enumerate(zip(holdout['ids'], y))]
    by_arm = {row['arm']: row for row in metrics}
    new = by_arm['class_covariance']
    comparators = ('linear_ridge', 'euclidean_prototype', 'shared_covariance')
    gate = {name: (new['correct'] > by_arm[name]['correct'] and all(new[key] >= by_arm[name][key]
                            for key in ('F1', 'mAP'))) for name in comparators}
    save_csv('metrics.csv', metrics)
    save_csv('per_class.csv', per_class)
    save_csv('paired_changes.csv', pairs)
    save_csv('per_record.csv', record_rows)
    receipt = dict(status='PASS' if all(gate.values()) else 'NO_GO', comparison_pass=gate,
                   fit=390, evaluated=97, fit_label_only=True, patient_independence='UNKNOWN',
                   reused_evaluation=True, current_M1_M2_evaluated=False, formal_test_read=False,
                   new_EI_forward=0, EI_updates=0, source_SHA256={str(q): digest(q) for q in paths},
                   lineage=lineage, **diagnostics)
    with (HERE / 'receipt.json').open('x', encoding='utf-8') as handle:
        json.dump(receipt, handle, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
