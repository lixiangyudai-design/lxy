"""Local saved-array verification only; never loads or runs a model."""
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def measure(scores, labels):
    assert scores.shape == (79, 4) and labels.shape == (79,)
    assert np.isfinite(scores).all()
    cm = np.zeros((4, 4), dtype=np.int64)
    np.add.at(cm, (labels, scores.argmax(1)), 1)
    tp = np.diag(cm)
    fn = cm.sum(1) - tp
    fp = cm.sum(0) - tp
    tn = cm.sum() - tp - fn - fp
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    s2 = 2 * recall * specificity / (recall + specificity)
    ap = [float(average_precision_score(labels == c, scores[:, c])) for c in range(4)]
    return dict(mAP=float(np.mean(ap)),
                mAUC=float(np.mean([roc_auc_score(labels == c, scores[:, c]) for c in range(4)])),
                mS2=float(s2.mean()), class_AP=ap, recall=recall.tolist(),
                confusion_matrix=cm.tolist(), accuracy=float(tp.sum()/79))


def main():
    archive = OUT / 'frozen_verified_small_results.zip'
    assert digest(archive.read_bytes()) == '042ff6341479fa5735c51b0240a21085951389c225f9f5c528052a5cf44a22cc'
    task_prefix = 'code/reproduction/innovation_seed0_smsa_frozen_repair_20261019/'
    contents = {}
    mapping = {}
    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read('MANIFEST.json'))
        assert len(set(z.namelist())) == len(z.namelist())
        assert set(z.namelist()) == set(manifest) | {'MANIFEST.json'}
        for name, sha in manifest.items():
            data = z.read(name)
            assert digest(data) == sha
            assert '..' not in PurePosixPath(name).parts
            compact = name[len(task_prefix):] if name.startswith(task_prefix) else 'dependencies/' + PurePosixPath(name).name
            target = OUT / 'frozen_verified_small' / compact
            target.parent.mkdir(parents=True, exist_ok=True)
            assert not target.exists() or target.read_bytes() == data
            target.write_bytes(data)
            contents[name] = data
            mapping[name] = str(target.relative_to(OUT))
    (OUT / 'frozen_verified_small/file_mapping.json').write_text(json.dumps(mapping, indent=2), encoding='utf-8')
    audit = json.loads(contents[task_prefix + 'frozen_server_completion_audit.json'])
    reference = audit['historical_reference']
    baseline_file = ROOT / 'mS2_audit_20261019/baseline_cosine_nll_seed0_val_raw.npz'
    assert digest(baseline_file.read_bytes()) == reference['raw_validation_array_sha256']
    with np.load(baseline_file, allow_pickle=False) as z:
        base_ids, base_labels, base_scores = z['ids'], z['labels'], z['fused_logits']
    baseline = measure(base_scores, base_labels)
    rows = []
    arrays = {}
    for step in range(0, 1471, 147):
        stem = task_prefix + f'screen/validation_step{step:04d}'
        with np.load(io.BytesIO(contents[stem + '.npz']), allow_pickle=False) as z:
            ids, labels, scores = z['ids'], z['labels'], z['scores']
        assert np.array_equal(ids, base_ids) and np.array_equal(labels, base_labels)
        metrics = measure(scores, labels)
        recorded = json.loads(contents[stem + '.json'])['metrics']
        for k in ['mAP', 'mAUC', 'mS2', 'recall', 'confusion_matrix', 'accuracy']:
            assert np.allclose(metrics[k], recorded[k], atol=1e-10, rtol=0), (step, k)
        rows.append(dict(iteration=step, metrics=metrics))
        arrays[step] = scores
    assert np.array_equal(arrays[0], base_scores), 'Step0 raw scores differ from original baseline'
    best = max(rows, key=lambda r: r['metrics']['mAP'])
    assert best['iteration'] == audit['best']['iteration'] == 147
    accepted = best['metrics']['mAP'] > baseline['mAP'] and best['metrics']['mS2'] >= baseline['mS2']
    assert accepted == audit['candidate_accepted']
    old_pred, new_pred = base_scores.argmax(1), arrays[147].argmax(1)
    changed = np.flatnonzero(old_pred != new_pred)
    report = dict(state='verified', manifest_files_verified=len(manifest), validation_points=rows,
                  initial_scores_exactly_equal=True, ids_labels_all_points_exactly_equal=True,
                  original_tensor_count_exactly_equal=audit['original_tensors_exactly_equal'],
                  baseline=baseline, best=best, final=rows[-1], candidate_accepted=accepted,
                  difference_pp={k:100*(best['metrics'][k]-baseline[k]) for k in ['mAP','mAUC','mS2']},
                  class_AP_difference_pp=(100*(np.array(best['metrics']['class_AP'])-baseline['class_AP'])).tolist(),
                  final_difference_pp={k:100*(rows[-1]['metrics'][k]-baseline[k]) for k in ['mAP','mAUC','mS2']},
                  changed_predictions=[dict(id=str(base_ids[i]), label=int(base_labels[i]), before=int(old_pred[i]), after=int(new_pred[i])) for i in changed],
                  wrong_to_correct=int(np.sum((old_pred!=base_labels)&(new_pred==base_labels))),
                  correct_to_wrong=int(np.sum((old_pred==base_labels)&(new_pred!=base_labels))),
                  new_test_evaluated=False, model_inference_performed=False)
    (OUT/'frozen_local_analysis_20261020.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['state','manifest_files_verified','original_tensor_count_exactly_equal','difference_pp','class_AP_difference_pp','final_difference_pp','wrong_to_correct','correct_to_wrong','changed_predictions']},ensure_ascii=True))


if __name__ == '__main__':
    main()
