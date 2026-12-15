"""Fixed CoRiM screen on existing validation outputs. CPU only, no model inference."""
import ast
import csv
import datetime
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SOURCE = PROJECT / 'reproduction/cross_domain_module_search_20261021/CoRiM'
CLASSES = ['no_amd', 'dry_amd', 'pcv', 'wet_amd']
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def softmax_np(x):
    a = np.asarray(x, dtype=np.float64)
    a = np.exp(a-a.max(axis=1, keepdims=True))
    return a/a.sum(axis=1, keepdims=True)


def metrics(scores, labels):
    scores = np.asarray(scores)
    assert scores.shape == (79, 4) and np.isfinite(scores).all()
    pred = scores.argmax(1)
    cm = confusion_matrix(labels, pred, labels=np.arange(4))
    tp = cm.diagonal()
    recall = tp/cm.sum(1)
    tn = cm.sum()-cm.sum(0)-cm.sum(1)+tp
    specificity = tn/(cm.sum()-cm.sum(1))
    s2 = np.divide(2*recall*specificity, recall+specificity,
                   out=np.zeros(4), where=(recall+specificity) > 0)
    onehot = np.eye(4)[labels]
    p, r, f1, _ = precision_recall_fscore_support(labels, pred, labels=np.arange(4), zero_division=0)
    prob = softmax_np(scores)
    return {'mAP': float(average_precision_score(onehot, scores, average='macro')),
            'mAUC': float(roc_auc_score(onehot, scores, average='macro')),
            'mS2': float(s2.mean()), 'Precision': float(p.mean()), 'Recall': float(r.mean()),
            'F1': float(f1.mean()), 'Accuracy': float(accuracy_score(labels, pred)),
            'correct': int((labels == pred).sum()), 'confusion_matrix': cm.tolist(),
            'class_AP': average_precision_score(onehot, scores, average=None).tolist(),
            'class_recall': recall.tolist(), 'class_specificity': specificity.tolist(),
            'softmax_mAP': float(average_precision_score(onehot, prob, average='macro')),
            'softmax_mAUC': float(roc_auc_score(onehot, prob, average='macro'))}


def main():
    assert not (HERE/'results.json').exists(), 'Keep existing screen; do not overwrite or tune.'
    protocol = read(HERE/'protocol.json')
    source_path = SOURCE/'src/models/latefusion_fw.py'
    assert sha(source_path) == 'c35c492d4adea703f3328379c294ac849b4114897daa1c249f6249fc6395633e'
    tree = ast.parse(source_path.read_text(encoding='utf-8'))
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                or isinstance(node, ast.ClassDef) and node.name == 'FWWeightOptimizer']
    ns = {'torch': torch, 'nn': nn, 'F': F}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source_path), 'exec'), ns)
    rule = protocol['fusion_rule']
    fw = ns['FWWeightOptimizer'](steps=rule['steps'], momentum=rule['momentum'], trust=rule['trust'])
    temps = rule['temperatures']
    coeff = [rule[k] for k in ['alpha', 'beta', 'gamma', 'delta']]
    manifest = {str(HERE/'protocol.json'): sha(HERE/'protocol.json'),
                str(source_path): sha(source_path), str(Path(__file__)): sha(__file__)}
    for p in [SOURCE/'train_fw.py', SOURCE/'shells/train_fw.sh', PROJECT/'nets/ei_fusion.py', PROJECT/'nets/processor.py']:
        manifest[str(p)] = sha(p)
    anchor = np.load(PROJECT/'reproduction/fusion_gradient_preparation_20261021/baseline_validation.npz', allow_pickle=False)
    datasets = []
    # Freeze all predictions/weights/probes before any metric or label-based comparison.
    for seed, rel in enumerate(protocol['inputs']):
        path = PROJECT/rel
        assert '_val_raw.npz' in path.name and 'test' not in path.name.lower()
        manifest[str(path)] = sha(path)
        data = np.load(path, allow_pickle=False)
        z = [torch.from_numpy(data[k].copy()).float() for k in ['cfp_second_logits', 'oct_second_logits']]
        assert all(x.shape == (79, 4) and torch.isfinite(x).all() for x in z)
        ids, y = data['ids'], data['labels'].astype(int)
        assert len(set(ids.tolist())) == 79 and np.array_equal(ids, anchor['ids']) and np.array_equal(y, anchor['labels'])
        original = data['fused_logits'].copy()
        gate = data['gate_weights'].copy()
        reconstructed = (gate[:, 0:1]*z[0].numpy()+gate[:, 1:2]*z[1].numpy())
        start = time.perf_counter()
        w = fw(z, temps, *coeff).detach()
        fused = sum(w[:, i:i+1]*x for i, x in enumerate(z)).detach()
        elapsed = time.perf_counter()-start
        assert torch.isfinite(fused).all() and w.min() >= 0 and torch.allclose(w.sum(1), torch.ones(79), atol=1e-6)
        singles = torch.cat([fw([x[i:i+1] for x in z], temps, *coeff).detach() for i in range(79)])
        swap = fw(z[::-1], temps[::-1], *coeff).detach().flip(1)
        with torch.no_grad():
            before = ns['compute_risk'](z, torch.full_like(w, .5), temps, *coeff).flatten()
            after = ns['compute_risk'](z, w, temps, *coeff).flatten()
        stress = {}
        no_energy = coeff.copy(); no_energy[-1] = 0.
        w_no = fw(z, temps, *no_energy).detach()
        centered = [x-x.mean(1, keepdim=True) for x in z]
        w_center = fw(centered, temps, *coeff).detach()
        for m in range(2):
            shifted = [x.clone() for x in z]; shifted[m] += 5.
            sw = fw(shifted, temps, *coeff).detach()
            sf = sum(sw[:, i:i+1]*x for i, x in enumerate(shifted)).detach()
            shifted_center = [x-x.mean(1, keepdim=True) for x in shifted]
            cw = fw(shifted_center, temps, *coeff).detach()
            nw = fw(shifted, temps, *no_energy).detach()
            stress[['CFP_plus5', 'OCT_plus5'][m]] = {
                'branch_softmax_max_difference': float((z[m].softmax(1)-shifted[m].softmax(1)).abs().max()),
                'weight_max_difference': float((w-sw).abs().max()),
                'cases_with_weight_change_gt_1e_5': int(((w-sw).abs().max(1).values > 1e-5).sum()),
                'fused_argmax_changes': int((fused.argmax(1) != sf.argmax(1)).sum()),
                'energy_off_weight_max_difference': float((w_no-nw).abs().max()),
                'row_centered_weight_max_difference': float((w_center-cw).abs().max())}
        risk_parts = {}
        for name, values in [('initial', torch.full_like(w, .5)), ('final', w)]:
            risk_parts[name] = {}
            for index, label in enumerate(['entropy', 'inverse_margin', 'JS', 'energy']):
                unit = [0., 0., 0., 0.]; unit[index] = 1.
                v = ns['compute_risk'](z, values, temps, *unit).detach().flatten()
                risk_parts[name][label] = {'mean': float(v.mean()), 'min': float(v.min()), 'max': float(v.max())}
        datasets.append({'seed': seed, 'ids': ids.copy(), 'labels': y.copy(), 'z': z,
                         'original': original, 'w': w.numpy(), 'fused': fused.numpy(),
                         'diagnostics': {'seconds_all79_CPU': elapsed,
                           'original_gate_float32_reconstruction_max_error': float(np.abs(reconstructed-original).max()),
                           'original_gate_reconstruction_argmax_differences': int((reconstructed.argmax(1) != original.argmax(1)).sum()),
                           'batch1_weight_max_difference': float((singles-w).abs().max()),
                           'modality_swap_weight_max_difference': float((swap-w).abs().max()),
                           'risk_before_mean': float(before.mean()), 'risk_after_mean': float(after.mean()),
                           'cases_with_risk_increase_gt_1e_6': int((after-before > 1e-6).sum()),
                           'OCT_weight_mean': float(w[:, 1].mean()), 'OCT_weight_min': float(w[:, 1].min()),
                           'OCT_weight_max': float(w[:, 1].max()),
                           'saved_EI_OCT_gate_mean': float(gate[:, 1].mean()),
                           'stress': stress, 'risk_components': risk_parts}})
    results = []
    metric_names = ['mAP', 'mAUC', 'mS2', 'Precision', 'Recall', 'F1', 'Accuracy']
    for d in datasets:
        seed, y, z = d['seed'], d['labels'], d['z']
        inputs = {'EI_original': d['original'], 'CoRiM_fixed': d['fused'],
                  'Uniform_second': ((z[0]+z[1])*.5).numpy(),
                  'CFP_second': z[0].numpy(), 'OCT_second': z[1].numpy()}
        measured = {name: metrics(scores, y) for name, scores in inputs.items()}
        reference_file = PROJECT/f'reproduction/mS2_audit_20261019/baseline_cosine_nll_seed{seed}.json'
        manifest[str(reference_file)] = sha(reference_file)
        reference = read(reference_file)['val']['raw_fused']
        for k in ['mAP', 'mAUC', 'mS2']:
            assert abs(measured['EI_original'][k]-reference[k]) < 1e-10
        a, b = inputs['EI_original'].argmax(1), inputs['CoRiM_fixed'].argmax(1)
        branch_correct = (z[0].argmax(1).numpy() == y) | (z[1].argmax(1).numpy() == y)
        disagreements = z[0].argmax(1).numpy() != z[1].argmax(1).numpy()
        weight_preference = d['w'].argmax(1)
        sole_correct = (z[0].argmax(1).numpy() == y) ^ (z[1].argmax(1).numpy() == y)
        preferred_correct = np.where(weight_preference == 0, z[0].argmax(1).numpy(), z[1].argmax(1).numpy()) == y
        primary, base = measured['CoRiM_fixed'], measured['EI_original']
        record = {'seed': seed, 'baseline_is_original_EI_not_MSRA': True,
                  'metrics': measured, 'diagnostics': d['diagnostics'],
                  'difference_vs_EI_pp': {k: 100*(primary[k]-base[k]) for k in metric_names},
                  'class_AP_difference_pp': (100*(np.array(primary['class_AP'])-base['class_AP'])).tolist(),
                  'class_recall_difference_pp': (100*(np.array(primary['class_recall'])-base['class_recall'])).tolist(),
                  'acceptance': primary['mAP'] > base['mAP']+1e-10 and primary['mS2'] >= base['mS2']-1e-10,
                  'outcome_decomposition': {
                      'original_wrong_to_CoRiM_correct': int(((a != y) & (b == y)).sum()),
                      'original_correct_to_CoRiM_wrong': int(((a == y) & (b != y)).sum()),
                      'original_wrong_with_some_branch_correct': int(((a != y) & branch_correct).sum()),
                      'both_branches_wrong': int((~branch_correct).sum()),
                      'branch_argmax_disagreements': int(disagreements.sum()),
                      'cases_exactly_one_branch_correct': int(sole_correct.sum()),
                      'CoRiM_higher_weight_on_correct_branch_when_exactly_one_correct': int((sole_correct & preferred_correct).sum())}}
        with (HERE/f'seed{seed}_case_comparison.csv').open('x', encoding='utf-8-sig', newline='') as f:
            fields = ['case_index', 'label', 'CFP_pred', 'OCT_pred', 'EI_pred', 'CoRiM_pred', 'CoRiM_OCT_weight', 'transition']
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
            for i in range(79):
                writer.writerow({'case_index': i, 'label': int(y[i]), 'CFP_pred': int(z[0][i].argmax()),
                    'OCT_pred': int(z[1][i].argmax()), 'EI_pred': int(a[i]), 'CoRiM_pred': int(b[i]),
                    'CoRiM_OCT_weight': float(d['w'][i, 1]),
                    'transition': 'fixed' if a[i] != y[i] and b[i] == y[i] else 'harmed' if a[i] == y[i] and b[i] != y[i] else 'other'})
        np.savez_compressed(HERE/f'seed{seed}_fixed_predictions.npz', ids=d['ids'], labels=y,
                            weights=d['w'], corim_logits=d['fused'], original_EI_logits=d['original'])
        results.append(record)
    # Check inference-mode incompatibility separately using synthetic tensors only.
    try:
        with torch.inference_mode():
            fw([torch.ones(2, 4), torch.zeros(2, 4)], temps, *coeff)
        inference_error = None
    except RuntimeError as exc:
        inference_error = str(exc)
    assert all(sha(p) == h for p, h in manifest.items()), 'Read-only inputs must remain unchanged'
    result = {'state': 'completed', 'time': datetime.datetime.now().astimezone().isoformat(),
              'classes': CLASSES, 'primary_seed': 0, 'no_new_model_inference': True,
              'CPU_only': True, 'no_training': True, 'no_Test_evaluation': True,
              'public_core_unmodified': True, 'source_commit': protocol['source_commit'],
              'no_MSRA_combination_result_available': True,
              'EI_inference_mode_error': inference_error, 'results': results,
              'input_sha256': manifest}
    with (HERE/'results.json').open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({'state': 'completed', 'results': [
        {'seed': x['seed'], 'EI': x['metrics']['EI_original'], 'CoRiM': x['metrics']['CoRiM_fixed'],
         'difference_pp': x['difference_vs_EI_pp'], 'acceptance': x['acceptance'],
         'diagnostics': x['diagnostics'], 'transitions': x['outcome_decomposition']} for x in results]}, ensure_ascii=False))


if __name__ == '__main__':
    main()
