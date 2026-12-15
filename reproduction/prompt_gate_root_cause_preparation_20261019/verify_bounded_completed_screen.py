"""Read-only CPU checks of this completed run; writes new audit records only."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
import zipfile

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

TASK = Path('/root/autodl-tmp/ei_reproduction_20261017')
OUT = TASK / 'code/reproduction/innovation_seed0_prompt_gate_bounded_20261019'
SCREEN = OUT / 'screen'


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        while data := f.read(8 * 1024 * 1024):
            h.update(data)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def measure(scores, labels):
    labels = np.asarray(labels)
    require(np.issubdtype(labels.dtype, np.integer), 'Noninteger labels')
    require(scores.shape == (79, 4) and labels.shape == (79,), 'Bad validation shapes')
    require(np.isfinite(scores).all(), 'Nonfinite validation scores')
    cm = confusion_matrix(labels, scores.argmax(axis=1), labels=[0, 1, 2, 3])
    recall, specificity, s2 = [], [], []
    for c in range(4):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        se, sp = float(tp / (tp + fn)), float(tn / (tn + fp))
        recall.append(se)
        specificity.append(sp)
        s2.append(2 * se * sp / (se + sp) if se + sp else 0.)
    ap = [average_precision_score(labels == c, scores[:, c]) for c in range(4)]
    auc = [roc_auc_score(labels == c, scores[:, c]) for c in range(4)]
    return {'mAP': float(np.mean(ap)), 'mAUC': float(np.mean(auc)), 'mS2': float(np.mean(s2)),
            'recall': recall, 'specificity': specificity, 'class_S2': s2,
            'confusion_matrix': cm.tolist(), 'accuracy': float(np.trace(cm) / cm.sum())}


def main():
    import torch
    require(not (OUT / 'server_completion_audit.json').exists(), 'Audit already exists; inspect it first')
    done, init, started = [read(SCREEN / n) for n in ['completed.json', 'initialization.json', 'started.json']]
    require(int((TASK / 'logs/prompt_gate_bounded_seed0_screen_20261019.exit').read_text()) == 0, 'Bad exit')
    require(not Path('/proc', str(started['pid'])).exists(), 'Training process still exists')
    require(not (SCREEN / 'failed.json').exists(), 'Failure record exists')
    require(done['state'] == 'completed' and done['seed'] == 0 and done['iterations'] == 1470, 'Incomplete run')
    require(done['gate_parameters_changed'] and done['source_inputs_unchanged'], 'Invalid completion integrity')
    require(done['test_evaluated'] is False and started['test_evaluated'] is False, 'Test boundary')
    require(init['new_parameters'] == 3074, 'Wrong parameter count')
    require(init['base_parameter_sha256'] == 'aaa6f359d0bbd13166db877422aac043b587af973b37bd21628381ba184f5c75', 'Initial base hash changed')
    require(init['same_seed0_unimodal_weights'] and init['preflight_initial_state_matches'], 'Initialization mismatch')
    require(sha(TASK / 'code/reproduction/early_prompt_gate_bounded.py') == '838501971bc6a8d45f2a08426c1234e8e69ce1b74bb68ea5d90bb137e7c3f66d', 'Gate source changed')
    require(sha(TASK / 'code/reproduction/prompt_gate_bounded_seed0_20261019.py') == 'ec44a738d9876712ae920063fea8ed2b7b777eb66fb6f9534df99caf29106b22', 'Training source changed')
    for p, h in init['source_input_sha256'].items():
        require(sha(Path(p)) == h, 'Changed source/input: ' + p)
    cp = Path(done['checkpoint'])
    require(cp.is_relative_to(OUT / 'outputs'), 'Unexpected checkpoint scope')
    require(sha(cp) == done['checkpoint_sha256'], 'Checkpoint hash mismatch')
    state = torch.load(cp, map_location='cpu', weights_only=True)
    gates = {k: v for k, v in state.items() if k.startswith('int_gates.')}
    require(sum(v.numel() for v in gates.values()) == 3074, 'Missing checkpoint gate parameters')
    require(all(v.device.type == 'cpu' and torch.isfinite(v).all() for v in gates.values()), 'Invalid gate tensors')
    require(any(torch.count_nonzero(v).item() for k, v in gates.items() if 'linear' in k), 'Selected gates unchanged from zero')
    gate_stats = {k: {'shape': list(v.shape), 'norm': float(v.float().norm()), 'nonzero': int(torch.count_nonzero(v))} for k, v in gates.items()}
    del state, gates
    validations = []
    identity = None
    for step in range(0, 1471, 147):
        p = SCREEN / f'validation_step{step:04d}'
        record = read(p.with_suffix('.json'))
        with np.load(p.with_suffix('.npz'), allow_pickle=False) as z:
            ids, labels, scores = z['ids'], z['labels'], z['scores']
        require(len(set(ids.tolist())) == 79, 'Duplicate validation cases')
        if identity is None:
            identity = (ids.copy(), labels.copy())
        require(np.array_equal(ids, identity[0]) and np.array_equal(labels, identity[1]), 'Validation cases/order changed')
        metrics = measure(scores, labels)
        require(record['iteration'] == step, 'Validation step mismatch')
        for k, v in metrics.items():
            require(np.allclose(v, record['metrics'][k], atol=1e-10, rtol=0), f'Metric mismatch {step} {k}')
        validations.append({'iteration': step, 'metrics': metrics, 'raw_sha256': sha(p.with_suffix('.npz'))})
    require(len(list(SCREEN.glob('validation_step*.npz'))) == 11, 'Unexpected validation count')
    best = max(validations, key=lambda row: row['metrics']['mAP'])
    require(best['iteration'] == done['best_by_original_validation_mAP']['iteration'], 'Wrong checkpoint-selection step')
    for k in ['mAP', 'mAUC', 'mS2']:
        require(abs(best['metrics'][k] - done['best_by_original_validation_mAP']['metrics'][k]) < 1e-10, 'Best metric mismatch')
    ref = read(OUT / 'baseline_seed0_validation_reference.json')
    require(ref['best_iteration'] == 441 and ref['validation_cases'] == 79, 'Invalid historical reference')
    b = ref['validation_metrics']
    differences = {k: 100 * (best['metrics'][k] - b[k]) for k in ['mAP', 'mAUC', 'mS2']}
    require(all(abs(differences[k] - done['difference_pp'][k]) < 1e-10 for k in differences), 'Difference mismatch')
    report = {'state': 'verified', 'time': datetime.now().astimezone().isoformat(), 'pipeline_exit': 0,
              'completed_time': done['time'], 'seed': 0, 'iterations': 1470,
              'checkpoint': str(cp), 'checkpoint_sha256': done['checkpoint_sha256'],
              'all_source_input_hashes_match': True, 'cpu_checkpoint_gate_stats': gate_stats,
              'validation_points_independently_verified': validations, 'best': best,
              'historical_reference': ref, 'difference_pp': differences,
              'recall_difference_pp': (100 * (np.array(best['metrics']['recall']) - b['recall'])).tolist(),
              'new_test_evaluated': False, 'gpu_inference_performed_by_audit': False,
              'limitations': ['One exploratory seed selected after viewing historical Test.',
                              'Historical validation reference, not a fresh paired baseline rerun.',
                              'Best selected by raw validation mAP; mS2 did not select checkpoint.',
                              'Validation effects do not establish Test effects, robustness or novelty.']}
    with (OUT / 'server_completion_audit.json').open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    package = OUT / 'verified_small_results.zip'
    files = [p for p in OUT.rglob('*') if p.is_file() and p.suffix in ['.json', '.npz', '.md'] and p.stat().st_size < 5 * 1024 * 1024]
    files += [TASK / 'code/reproduction/early_prompt_gate_bounded.py', TASK / 'code/reproduction/prompt_gate_bounded_seed0_20261019.py', Path(__file__)]
    files += [TASK / f'logs/prompt_gate_bounded_seed0_screen_20261019.{s}' for s in ['log', 'exit', 'pid']]
    manifest = {}
    with zipfile.ZipFile(package, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for p in files:
            name = str(p.relative_to(TASK))
            z.write(p, name)
            manifest[name] = sha(p)
        z.writestr('MANIFEST.json', json.dumps(manifest, indent=2))
    print(json.dumps({'state': 'verified', 'completed_time': done['time'], 'best': best, 'difference_pp': differences,
                      'recall_difference_pp': report['recall_difference_pp'], 'zip': str(package), 'zip_sha256': sha(package), 'zip_bytes': package.stat().st_size}))


if __name__ == '__main__':
    main()
