"""Read-only validation diagnosis of existing shared-gate checkpoints.

No optimizer, backward, training loader, test loader, checkpoint write or shutdown.
The selected-to-final intervals differ by seed; they are not matched trajectories.
"""
import argparse
import copy
import csv
from datetime import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'reproduction/shared_gate_20261019'
OUT = ROOT / 'reproduction/branch_diagnostic_20261019'
CLASSES = ['no_amd', 'dry_amd', 'pcv', 'wet_amd']
RUN_OWNS_OUTPUT = False


def now():
    return datetime.now().astimezone().isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while block := f.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write('\n')


def measure(scores, labels):
    """Independent implementation checked against the original metrics at run time."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores)
    assert scores.shape == (len(labels), 4) and np.isfinite(scores).all()
    cm = np.bincount(4 * labels + scores.argmax(1), minlength=16).reshape(4, 4)
    tp = cm.diagonal().astype(float)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(4), where=cm.sum(1) > 0)
    tn = cm.sum() - cm.sum(0) - cm.sum(1) + tp
    spec = tn / (cm.sum() - cm.sum(1))
    s2 = np.divide(2 * rec * spec, rec + spec, out=np.zeros(4), where=rec + spec > 0)
    onehot = np.eye(4)[labels]
    return dict(confusion_matrix=cm.tolist(), recall=rec.tolist(), specificity=spec.tolist(),
                class_S2=s2.tolist(), mS2=float(s2.mean()), accuracy=float(tp.sum() / len(labels)),
                mAP=float(average_precision_score(onehot, scores, average='macro')),
                mAUC=float(roc_auc_score(onehot, scores, average='macro')))


def margin(scores, labels):
    scores = scores.astype(np.float64)
    others = scores.copy()
    others[np.arange(len(labels)), labels] = -np.inf
    return scores[np.arange(len(labels)), labels] - others.max(1)


def comparison(early, final):
    assert np.array_equal(early['ids'], final['ids'])
    assert np.array_equal(early['labels'], final['labels'])
    y = early['labels'].astype(int)
    results = {}
    for key in ['cfp_first', 'oct_first', 'cfp_second', 'oct_second', 'fused', 'uniform_second']:
        a, b = early[key], final[key]
        ma, mb = measure(a, y), measure(b, y)
        results[key] = {'selected': ma, 'final': mb,
                        'mS2_change_pp': 100 * (mb['mS2'] - ma['mS2']),
                        'mAP_change_pp': 100 * (mb['mAP'] - ma['mAP']),
                        'recall_change_pp': (100 * (np.array(mb['recall']) - ma['recall'])).tolist(),
                        'class_margin_change_mean': {
                            CLASSES[c]: float((margin(b, y) - margin(a, y))[y == c].mean())
                            for c in range(4)}}
    pcv = y == 2
    a, b = early['fused'].argmax(1), final['fused'].argmax(1)
    results['pcv_fused_transition'] = {
        'correct_to_wrong': early['ids'][pcv & (a == y) & (b != y)].tolist(),
        'wrong_to_correct': early['ids'][pcv & (a != y) & (b == y)].tolist()}
    return results


def unit():
    # Known sensitivity/specificity values; S2 is not macro F1.
    y = np.repeat(np.arange(4), 3)
    pred = np.array([0, 0, 0, 1, 2, 3, 2, 2, 3, 1, 3, 3])
    scores = np.eye(4)[pred] * 3 + np.arange(4)[None, :] * .01
    m = measure(scores, y)
    rec, spec = np.array([1, 1/3, 2/3, 2/3]), np.array([1, 8/9, 8/9, 7/9])
    assert np.allclose(m['recall'], rec) and np.allclose(m['specificity'], spec)
    assert np.isclose(m['mS2'], np.mean(2 * rec * spec / (rec + spec)))
    d = {'ids': np.array([str(i) for i in range(12)]), 'labels': y}
    for k in ['cfp_first', 'oct_first', 'cfp_second', 'oct_second', 'fused', 'uniform_second']:
        d[k] = scores.copy()
    assert comparison(d, d)['fused']['mS2_change_pp'] == 0
    print(json.dumps({'passed': True, 'known_S2_formula': True, 'identical_checkpoint_difference_zero': True}))


def run():
    global RUN_OWNS_OUTPUT
    import torch
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from data import build_dataloader
    from nets import build_model
    from reproduce import seed_all
    from reproduction.shared_gate_control_20261019 import tensor_hash
    from reproduction.diagnose_s2_20261019 import metrics as reference_metrics

    if OUT.exists():
        raise RuntimeError('Output already exists; no overwrite or automatic retry')
    OUT.mkdir()
    RUN_OWNS_OUTPUT = True
    save(OUT / 'started.json', {'time': now(), 'pid': os.getpid(), 'no_training': True,
                              'validation_only': True, 'seed_order': [2, 0, 1]})
    if os.environ.get('EI_USE_SDPA') != '1':
        raise RuntimeError('Original SDPA backend required')
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(4)
    settings_path = ROOT / 'reproduction/settings.json'
    settings = read(settings_path)
    config_path = Path(settings['configs']['fusion'])
    config = read(config_path)
    assert settings['collections'][1] == 'mmc-amd_val'
    assert read(config['paths']['mapping_path']) == dict(zip(CLASSES, range(4)))
    assert config['training_params']['batch_size'] == 8
    os.environ['DINOV2_B_CKPT'] = settings['base_checkpoint']
    tracked = {str(settings_path): sha(settings_path), str(Path(__file__).resolve()): sha(__file__)}
    runs = []
    for seed in [2, 0, 1]:
        folder = SOURCE / f'seed{seed}'
        init_path, receipt_path = folder / 'initialization.json', folder / 'completed.json'
        init, receipt = read(init_path), read(receipt_path)
        assert receipt['state'] == 'completed' and receipt['steps'] == 1470
        expected = dict(init['same_seed_task_weights_and_config'])
        expected.update({str(ROOT / k): v for k, v in init['source_sha256'].items()})
        expected.update({str(init_path): sha(init_path), str(receipt_path): sha(receipt_path)})
        base_ref = init['base']
        expected[base_ref['path']] = base_ref['sha256']
        for p, h in expected.items():
            assert sha(p) == h, 'Changed dependency: ' + p
        tracked.update(expected)
        seed_all(seed)
        tp = copy.deepcopy(config['training_params'])
        tp['num_workers'] = 0  # Evaluation contains no random augmentation or shuffle.
        loader = build_dataloader(config['paths'], tp, config['augmentation_params'],
                                  settings['collections'][1], config['paths']['mapping_path'], False)
        assert len(loader.dataset) == 79 and not loader.dataset.train
        for row in loader.dataset.lst:
            for paths in loader.dataset.get_img_paths(row[0]).values():
                for p in paths:
                    tracked.setdefault(str(p), sha(p))
        processor = build_model(tp['net'], tp, False, 'mmc', seed)
        assert not hasattr(processor, 'opt'), 'Inference must not create an optimizer'
        model = processor.model
        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        for p in model.parameters():
            p.requires_grad_(False)
        model.to('cuda:0').eval()
        outputs, checkpoint_records = {}, {}
        selected = receipt['best_validation_mAP']['nll_010']['checkpoint']
        final = receipt['final_checkpoints']['nll_010']
        for tag, cp in [('selected', selected), ('final', final)]:
            assert sha(cp['path']) == cp['sha256']
            tracked[cp['path']] = cp['sha256']
            # "delta" files contain replacement parameter VALUES, not additive differences.
            base = torch.load(base_ref['path'], map_location='cpu')
            delta = torch.load(cp['path'], map_location='cpu')
            assert delta['format'] == 'trainable_parameter_delta_v1'
            assert delta['base_initial_checkpoint'] == base_ref and delta['step'] == cp['step']
            assert delta['arm'] == 'nll_010' and set(delta['state_dict']) == trainable
            base.update(delta['state_dict'])
            model.load_state_dict(base, strict=True)
            del base, delta
            gc.collect()
            branch_sha = tensor_hash((n, p) for n, p in model.named_parameters()
                                     if n in trainable and not n.startswith('route.'))
            assert branch_sha == cp['branch_trainable_sha256']
            state_before = tensor_hash(model.state_dict().items())
            arrays = {k: [] for k in ['ids', 'labels', 'fused', 'routes', 'cfp_first',
                                     'oct_first', 'cfp_second', 'oct_second']}
            with torch.inference_mode():
                for names, xs, labels in loader:
                    assert set(xs) == {0, 1}, 'Both modalities required'
                    xs = {k: v.float().to('cuda:0') for k, v in xs.items()}
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        fused, first, second, routes = model(xs)
                    arrays['ids'].extend(names)
                    arrays['labels'].append(labels.numpy())
                    tensors = {'fused': fused, 'routes': routes, 'cfp_first': first[0],
                               'oct_first': first[1], 'cfp_second': second[0], 'oct_second': second[1]}
                    for k, v in tensors.items():
                        arrays[k].append(v.float().cpu().numpy())
            arrays = {k: np.array(v) if k == 'ids' else np.concatenate(v) for k, v in arrays.items()}
            arrays['uniform_second'] = .5 * (arrays['cfp_second'] + arrays['oct_second'])
            assert len(set(arrays['ids'])) == 79
            assert all(p.grad is None and not p.requires_grad for p in model.parameters())
            assert tensor_hash(model.state_dict().items()) == state_before
            old_path = folder / f"validation_step{cp['step']:04d}.npz"
            tracked[str(old_path)] = sha(old_path)
            old = np.load(old_path, allow_pickle=False)
            replay = {'ids_equal': bool(np.array_equal(arrays['ids'], old['ids'])),
                      'labels_equal': bool(np.array_equal(arrays['labels'], old['labels'])),
                      'fused_exact': bool(np.array_equal(arrays['fused'], old['nll_010_scores'])),
                      'routes_exact': bool(np.array_equal(arrays['routes'], old['nll_010_routes'])),
                      'max_fused_absolute_difference': float(np.max(np.abs(arrays['fused'] - old['nll_010_scores'])))}
            dest = OUT / f'seed{seed}_{tag}'
            np.savez_compressed(str(dest) + '.npz', **arrays)
            save(str(dest) + '_replay.json', replay)
            assert all(replay[k] for k in ['ids_equal', 'labels_equal', 'fused_exact', 'routes_exact']), 'Original validation replay mismatch; stop diagnosis'
            result = {}
            y = arrays['labels'].astype(int)
            for k in ['cfp_first', 'oct_first', 'cfp_second', 'oct_second', 'fused', 'uniform_second']:
                result[k] = measure(arrays[k], y)
                ref = reference_metrics(arrays[k], y)
                assert np.array_equal(ref['confusion_matrix'], result[k]['confusion_matrix'])
                for field in ['mS2', 'mAP', 'mAUC', 'accuracy']:
                    assert abs(ref[field] - result[k][field]) < 1e-10
            result['class_mean_oct_gate'] = {CLASSES[c]: float(arrays['routes'][y == c, 1].mean()) for c in range(4)}
            pc, po, pf = [arrays[k].argmax(1) for k in ['cfp_second', 'oct_second', 'fused']]
            result['fused_wrong_with_at_least_one_second_branch_correct'] = int(np.sum((pf != y) & ((pc == y) | (po == y))))
            result['both_second_branches_wrong'] = int(np.sum((pc != y) & (po != y)))
            # These counts are descriptive; two wrong branches can sometimes mix correctly.
            fields = ['id', 'label', 'cfp_second_pred', 'oct_second_pred', 'fused_pred',
                      'oct_gate', 'cfp_true_margin', 'oct_true_margin', 'fused_true_margin']
            margins = [margin(arrays[k], y) for k in ['cfp_second', 'oct_second', 'fused']]
            with Path(str(dest) + '_cases.csv').open('x', encoding='utf-8-sig', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(fields)
                for i, name in enumerate(arrays['ids']):
                    writer.writerow([name, int(y[i]), int(pc[i]), int(po[i]), int(pf[i]),
                                     float(arrays['routes'][i, 1]), *[float(a[i]) for a in margins]])
            record = {'seed': seed, 'tag': tag, 'step': cp['step'], 'checkpoint': cp,
                      'base': base_ref, 'metrics': result, 'replay': replay,
                      'full_state_unchanged': True, 'independent_metrics_match': True}
            save(str(dest) + '.json', record)
            outputs[tag], checkpoint_records[tag] = arrays, record
            print(json.dumps({'seed': seed, 'tag': tag, 'step': cp['step'],
                              'mS2': {k: result[k]['mS2'] for k in ['cfp_second', 'oct_second', 'fused']}}), flush=True)
        diff = comparison(outputs['selected'], outputs['final'])
        seed_record = {'seed': seed, 'selected_step': selected['step'], 'final_step': final['step'],
                       'comparison': diff, 'records': checkpoint_records}
        save(OUT / f'seed{seed}_comparison.json', seed_record)
        runs.append(seed_record)
        del model, processor, loader, outputs, checkpoint_records
        gc.collect()
        torch.cuda.empty_cache()
    assert all(sha(p) == h for p, h in tracked.items()), 'An input file changed'
    save(OUT / 'summary.json', {'state': 'completed', 'finished_at': now(), 'runs': runs,
                              'input_sha256': tracked, 'input_files_unchanged': True,
                              'no_training': True, 'test_evaluated': False,
                              'precision': 'Original batch8,448,BF16/SDPA; num_workers0; exact replay required',
                              'scope': 'Selected nll_010 checkpoint versus final checkpoint; intervals differ by seed. Second branches contain cross-modal INT; first branches are not a separately trained unimodal benchmark. Uniform averaging is an arithmetic diagnostic, not a fitted method.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['unit', 'run'])
    args = parser.parse_args()
    if args.mode == 'unit':
        unit()
    else:
        try:
            run()
        except Exception:
            if RUN_OWNS_OUTPUT and not (OUT / 'failed.json').exists():
                save(OUT / 'failed.json', {'time': now(), 'traceback': traceback.format_exc(),
                                         'automatic_retry': False})
            raise
