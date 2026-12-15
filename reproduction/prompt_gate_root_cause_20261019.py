"""Frozen seed0 validation intervention; no fitting, Test or checkpoint mutation."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reproduction/prompt_gate_root_cause_20261019'
SOURCE = ROOT / 'reproduction/innovation_seed0_prompt_gate_20261019'
sys.path.insert(0, str(ROOT))


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        while b := f.read(8 * 1024 * 1024):
            h.update(b)
    return h.hexdigest()


def save(name, value):
    with (OUT / name).open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2)


def metrics(s, y):
    from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix
    cm = confusion_matrix(y, s.argmax(1), labels=range(4))
    tp = np.diag(cm).astype(float)
    se = tp / cm.sum(1)
    sp = (cm.sum() - cm.sum(0) - cm.sum(1) + tp) / (cm.sum() - cm.sum(1))
    cs = np.divide(2 * se * sp, se + sp, out=np.zeros(4), where=se + sp > 0)
    ap = [float(average_precision_score(y == c, s[:, c])) for c in range(4)]
    auc = [float(roc_auc_score(y == c, s[:, c])) for c in range(4)]
    return {'mAP': float(np.mean(ap)), 'mAUC': float(np.mean(auc)), 'mS2': float(cs.mean()),
            'AP': ap, 'AUC': auc, 'recall': se.tolist(), 'specificity': sp.tolist(),
            'class_S2': cs.tolist(), 'confusion_matrix': cm.tolist()}


def run():
    import torch
    from reproduce import seed_all
    from data import build_dataloader
    from reproduction.early_prompt_gate import gated_build_model
    from reproduction.shared_gate_control_20261019 import tensor_hash
    os.chdir(ROOT)
    assert os.environ.get('EI_USE_SDPA') == '1'
    assert not OUT.exists(), 'Existing diagnosis; do not automatically rerun'
    OUT.mkdir()
    save('started.json', {'time': datetime.now().astimezone().isoformat(), 'pid': os.getpid(),
                          'test_evaluated': False, 'training_performed': False,
                          'conditions_predefined': ['on', 'off_both', 'off_to_cfp', 'off_to_oct']})
    done = read(SOURCE / 'screen/completed.json')
    cp = Path(done['checkpoint'])
    assert sha(cp) == done['checkpoint_sha256']
    cfg = read(SOURCE / 'screen/fusion_seed0_prompt_gate.json')
    cfg['training_params']['num_workers'] = 0
    seed_all(0)
    torch.set_num_threads(4)
    proc = gated_build_model(model_name=cfg['training_params']['net'], training_params=cfg['training_params'],
                             training=False, dataset_type='mmc', run_num=0)
    state = torch.load(cp, map_location='cpu', weights_only=True)
    proc.model.load_state_dict(state, strict=True)
    del state
    model = proc.model.eval().requires_grad_(False)
    initial_state_hash = tensor_hash(model.state_dict().items())
    model.to('cuda:0')
    loader = build_dataloader(cfg['paths'], cfg['training_params'], cfg['augmentation_params'],
                              'mmc-amd_val', cfg['paths']['mapping_path'], False)
    assert len(loader.dataset) == 79
    recorded = np.load(SOURCE / 'screen/validation_step0735.npz', allow_pickle=False)
    outputs = {}
    for condition in ['on', 'off_both', 'off_to_cfp', 'off_to_oct']:
        handles, gain_batches = [], {k: [] for k in model.int_gates}
        disabled = {'on': [], 'off_both': ['0_1', '1_0'],
                    'off_to_cfp': ['0_1'], 'off_to_oct': ['1_0']}[condition]
        for key, gate in model.int_gates.items():
            if key in disabled:
                handles.append(gate.register_forward_hook(lambda m, a, out: a[0].float()))
            else:
                def capture(m, args, output, key=key):
                    gain_batches[key].append(m.gain(args[1], args[2]).detach().float().cpu().numpy().reshape(-1))
                handles.append(gate.register_forward_hook(capture))
        ids, labels = [], []
        values = {k: [] for k in ['fused', 'cfp_second', 'oct_second', 'route', 'cfp_first', 'oct_first']}
        with torch.inference_mode():
            for names, xs, y in loader:
                xs = {k: v.float().to('cuda:0') for k, v in xs.items()}
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    fused, first, second, route = model(xs)
                ids.extend(names)
                labels.append(y.numpy())
                for k, v in [('fused', fused), ('cfp_second', second[0]), ('oct_second', second[1]),
                             ('route', route), ('cfp_first', first[0]), ('oct_first', first[1])]:
                    values[k].append(v.float().cpu().numpy())
        for h in handles:
            h.remove()
        arrays = {k: np.concatenate(v) for k, v in values.items()}
        arrays.update(ids=np.array(ids), labels=np.concatenate(labels))
        for k, batches in gain_batches.items():
            arrays['gain_' + k] = np.concatenate(batches) if batches else np.ones(79, dtype=np.float32)
        assert np.array_equal(arrays['ids'], recorded['ids']) and np.array_equal(arrays['labels'], recorded['labels'])
        if condition == 'on':
            difference = float(np.max(np.abs(arrays['fused'] - recorded['scores'])))
            assert np.array_equal(arrays['fused'], recorded['scores']), 'Original validation replay differs: ' + str(difference)
        else:
            assert np.array_equal(arrays['cfp_first'], outputs['on']['cfp_first'])
            assert np.array_equal(arrays['oct_first'], outputs['on']['oct_first'])
        outputs[condition] = arrays
        np.savez_compressed(OUT / (condition + '.npz'), **arrays)
        save(condition + '.json', {'condition': condition,
                                   'metrics': {k: metrics(arrays[k], arrays['labels']) for k in ['fused', 'cfp_second', 'oct_second']},
                                   'route_oct_mean': float(arrays['route'][:, 1].mean()),
                                   'route_oct_by_class': [float(arrays['route'][arrays['labels'] == c, 1].mean()) for c in range(4)],
                                   'gains': {k: {'mean': float(arrays['gain_' + k].mean()),
                                                 'min': float(arrays['gain_' + k].min()),
                                                 'max': float(arrays['gain_' + k].max()),
                                                 'by_class_mean': [float(arrays['gain_' + k][arrays['labels'] == c].mean()) for c in range(4)]}
                                             for k in model.int_gates}})
        print(json.dumps({'condition_completed': condition, 'fused': metrics(arrays['fused'], arrays['labels'])}), flush=True)
    model.to('cpu')
    assert tensor_hash(model.state_dict().items()) == initial_state_hash
    assert sha(cp) == done['checkpoint_sha256']
    save('completed.json', {'state': 'completed', 'time': datetime.now().astimezone().isoformat(),
                            'checkpoint_sha256': done['checkpoint_sha256'], 'model_state_unchanged': True,
                            'checkpoint_unchanged': True, 'original_replay_exact': True,
                            'conditions': list(outputs), 'validation_cases': 79, 'test_evaluated': False,
                            'training_performed': False, 'new_hyperparameters_fitted': False,
                            'scope': 'Inference interventions at one fixed trained checkpoint; do not isolate the effect of gates during training.'})


if __name__ == '__main__':
    try:
        run()
    except Exception:
        if OUT.exists() and not (OUT / 'failed.json').exists():
            save('failed.json', {'traceback': traceback.format_exc(), 'automatic_retry': False})
        raise
