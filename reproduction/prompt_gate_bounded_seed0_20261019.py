"""Seed0 bounded residual INT-gate candidate; original Trainer, bounded at 1470.

Only train/validation collections are built. Original formal results are preserved.
"""
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproduction.branch_diagnostic_20261019 import read, sha, save, now, measure
from reproduction.early_prompt_gate_bounded import attach_prompt_gates, gated_build_model, unit

OUT = ROOT / 'reproduction/innovation_seed0_prompt_gate_bounded_20261019'
LIMIT = 1470
OWNS_PHASE = False


def context():
    import torch
    from reproduce import seed_all
    os.chdir(ROOT)
    assert os.environ.get('EI_USE_SDPA') == '1'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(4)
    settings = read(ROOT / 'reproduction/settings.json')
    cfg = read(settings['configs']['fusion'])
    os.environ['DINOV2_B_CKPT'] = settings['base_checkpoint']
    assert settings['collections'][:2] == ['mmc-amd_train_balance', 'mmc-amd_val']
    p = cfg['training_params']
    assert p['batch_size'] == 8 and p['lr_schedule'] == 'CosineWithWarmup'
    assert p['route_sup_loss_weight'] == .1 and p.get('route_loss_impl', 'nll') == 'nll'
    assert p['prior_gaps'] == [1, .001] and p['first_single_loss_weight'] == .3
    init = read(ROOT / 'reproduction/shared_gate_20261019/seed0/initialization.json')
    files = dict(init['same_seed_task_weights_and_config'])
    files.update({str(ROOT / k): v for k, v in init['source_sha256'].items()})
    for f in ['trainer.py', 'predictor.py', 'reproduction/early_prompt_gate.py', 'reproduction/early_prompt_gate_bounded.py',
              'reproduction/prompt_gate_bounded_seed0_20261019.py', 'reproduction/branch_diagnostic_20261019.py']:
        files[str(ROOT / f)] = sha(ROOT / f)
    reference_path = OUT / 'baseline_seed0_validation_reference.json'
    files[str(reference_path)] = sha(reference_path)
    for path, digest in files.items():
        assert sha(path) == digest, path
    seed_all(0)
    return settings, cfg, files


def preflight():
    global OWNS_PHASE
    import torch
    import torch.nn.functional as F
    from data import build_dataloader
    from nets import build_model
    from nets.processor import route_supervision_loss
    from reproduction.shared_gate_control_20261019 import tensor_hash
    dest = OUT / 'preflight'
    if dest.exists():
        raise RuntimeError('Preflight already exists; no automatic retry')
    dest.mkdir(parents=True)
    OWNS_PHASE = True
    save(dest / 'started.json', {'time': now(), 'pid': os.getpid()})
    settings, cfg, files = context()
    tp = copy.deepcopy(cfg['training_params'])
    tp['num_workers'] = 0
    loader = build_dataloader(cfg['paths'], tp, cfg['augmentation_params'], 'mmc-amd_train',
                              cfg['paths']['mapping_path'], False)
    names = ['no_amd', 'dry_amd', 'pcv', 'wet_amd']
    picks = [next(i for i, row in enumerate(loader.dataset.lst) if row[1] == c) for c in names]
    rows = [loader.dataset[i] for i in picks]
    xs = {k: torch.from_numpy(np.stack([r[1][k] for r in rows])).float().to('cuda:0') for k in [0, 1]}
    y = torch.tensor([r[2] for r in rows], device='cuda:0')
    assert y.tolist() == [0, 1, 2, 3]
    proc = build_model(tp['net'], tp, False, 'mmc', 0)
    model = proc.model
    original_hash = tensor_hash(model.state_dict().items())
    attach_prompt_gates(model)
    assert tensor_hash((n, p) for n, p in model.state_dict().items() if not n.startswith('int_gates.')) == original_hash
    model.to('cuda:0').eval()
    def forward():
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return model(xs)
    model._int_gate_enabled = False
    with torch.inference_mode():
        original = forward()
    model._int_gate_enabled = True
    with torch.inference_mode():
        gated = forward()
    assert torch.equal(original[0], gated[0]) and torch.equal(original[3], gated[3])
    assert all(torch.equal(original[i][k], gated[i][k]) for i in [1, 2] for k in [0, 1])
    assert not model._int_gate_features
    del original, gated
    def loss_and_score():
        fused, first, second, route = forward()
        target = (torch.stack([F.cross_entropy(second[k].float().detach(), y, reduction='none')
                               for k in [0, 1]], 1) * torch.tensor([1., .001], device=y.device)).argmin(1)
        loss = F.cross_entropy(fused.float(), y) + .1 * route_supervision_loss(route.float(), target)
        loss = loss + sum(.3 * F.cross_entropy(first[k].float(), y)
                          + F.cross_entropy(second[k].float(), y) for k in [0, 1])
        return loss, fused
    # Real model gradient graph and optimizer coverage; every trainable tensor.
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.001,
                          momentum=.95, weight_decay=0)
    trace = []
    for step in range(1, 201):
        opt.zero_grad(set_to_none=True)
        loss, score = loss_and_score()
        assert torch.isfinite(loss)
        loss.backward()
        missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, missing
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
        if step == 1:
            gate_grad = {n: float(p.grad.norm()) for n, p in model.int_gates.named_parameters()}
            assert all(v > 0 for v in gate_grad.values())
        opt.step()
        if step == 1 or step % 20 == 0:
            row = {'step': step, 'total_loss': float(loss.detach()),
                   'classification_CE': float(F.cross_entropy(score.float(), y).detach()),
                   'accuracy': float((score.argmax(1) == y).float().mean())}
            trace.append(row)
            print(json.dumps({'preflight': row}), flush=True)
        del loss, score
    with torch.inference_mode():
        score = forward()[0].float()
        final = {'classification_CE': float(F.cross_entropy(score, y)),
                 'accuracy': float((score.argmax(1) == y).float().mean())}
    assert final['accuracy'] == 1. and final['classification_CE'] < .05, final
    assert all(sha(p) == h for p, h in files.items())
    save(dest / 'passed.json', {'time': now(), 'state': 'passed', 'unit': unit(),
                              'initial_original_parameter_sha256': original_hash,
                              'initial_all_outputs_exact': True, 'all_trainable_gradients_present_finite': True,
                              'gate_step1_gradient_norms': gate_grad, 'trace': trace, 'final': final,
                              'input_shapes': {str(k): list(v.shape) for k, v in xs.items()},
                              'source_input_sha256': files, 'no_test': True,
                              'no_augmentation_dropout_weight_decay_EMA': True,
                              'formal_model_initialization_not_updated': True})


def train():
    global OWNS_PHASE
    import torch
    import trainer as upstream
    from reproduction.shared_gate_control_20261019 import tensor_hash
    settings, cfg, files = context()
    pre = read(OUT / 'preflight/passed.json')
    assert pre['state'] == 'passed'
    for p, h in pre['source_input_sha256'].items():
        assert sha(p) == h, 'Preflight source changed: ' + p
    dest = OUT / 'screen'
    if dest.exists():
        raise RuntimeError('Screen already exists; no automatic retry')
    dest.mkdir()
    OWNS_PHASE = True
    save(dest / 'started.json', {'time': now(), 'pid': os.getpid(), 'seed': 0,
                               'max_updates': LIMIT, 'test_evaluated': False})
    cfg_path = dest / 'fusion_seed0_prompt_gate.json'
    cfg['paths']['output_root'] = str(OUT / 'outputs')
    save(cfg_path, cfg)
    paths = copy.deepcopy(cfg['paths'])
    paths.update(train_collection=settings['collections'][0], val_collection=settings['collections'][1],
                 config_path=str(cfg_path))
    capture = {}
    init = {}
    def build(**kw):
        processor = gated_build_model(**kw)
        model = processor.model
        init.update(base_parameter_sha256=tensor_hash((n, p) for n, p in model.state_dict().items()
                                                     if not n.startswith('int_gates.')),
                    gate_parameter_sha256=tensor_hash(model.int_gates.state_dict().items()))
        assert init['base_parameter_sha256'] == pre['initial_original_parameter_sha256']
        assert {id(p) for g in processor.opt.optim.param_groups for p in g['params']} == {id(p) for p in model.parameters()}
        assert sum(p.numel() for p in model.int_gates.parameters()) == 3074
        return processor
    original_predict = upstream.Predictor.predict
    def audited_predict(self, device):
        result = original_predict(self, device)
        capture['validation'] = result
        return result
    upstream.build_model = build
    upstream.Predictor.predict = audited_predict
    class ScreenTrainer(upstream.Trainer):
        def validate(self):
            super().validate()  # Original unrounded mAP checkpoint selection.
            names, scores, labels = capture.pop('validation')
            assert len(names) == len(set(names)) == 79
            metrics = measure(scores, labels)
            record = {'iteration': self.iteration, 'time': now(), 'metrics': metrics,
                      'best_validation_mAP': float(self.metric), 'no_improve': self.no_improve}
            save(dest / f'validation_step{self.iteration:04d}.json', record)
            np.savez_compressed(dest / f'validation_step{self.iteration:04d}.npz',
                                ids=np.array(names), labels=labels, scores=scores)
            print(json.dumps({'validation': record}), flush=True)
            if self.iteration >= LIMIT:
                self.end = True
    t = ScreenTrainer(paths, copy.deepcopy(cfg['training_params']), cfg['augmentation_params'], '-1')
    assert t.run_num == 0 and t.inter_val == 147 and t.accelerator.mixed_precision == 'bf16'
    save(dest / 'initialization.json', {**init, 'new_parameters': 3074, 'source_input_sha256': files,
                                       'same_seed0_unimodal_weights': True, 'preflight_initial_state_matches': True,
                                       'original_Trainer_and_Accelerate': True, 'train_rows': 1168,
                                       'validation_cases': 79})
    t.train()
    cp = Path(t.out) / 'best_model.pkl'
    assert cp.exists() and t.iteration <= LIMIT
    raw = t.accelerator.unwrap_model(t.model.model)
    assert tensor_hash(raw.int_gates.state_dict().items()) != init['gate_parameter_sha256']
    assert all(sha(p) == h for p, h in files.items())
    validations = [read(p) for p in sorted(dest.glob('validation_step*.json'))]
    best = max(validations, key=lambda v: v['metrics']['mAP'])
    assert abs(best['metrics']['mAP'] - t.metric) < 1e-10
    reference = read(OUT / 'baseline_seed0_validation_reference.json')
    baseline = reference['validation_metrics']
    completed = {'state': 'completed', 'time': now(), 'seed': 0, 'iterations': t.iteration,
                 'budget_cap': LIMIT, 'best_by_original_validation_mAP': best,
                 'checkpoint': str(cp), 'checkpoint_sha256': sha(cp),
                 'gate_parameters_changed': True, 'source_inputs_unchanged': True,
                 'baseline_seed0_best_validation': baseline,
                 'difference_pp': {k: 100 * (best['metrics'][k] - baseline[k]) for k in ['mAP', 'mAUC', 'mS2']},
                 'test_evaluated': False, 'baseline_best_step': 441,
                 'scope': 'Seed0 1470-update screening, original Trainer/Accelerate protocol except INT gate and explicit budget cap. Historical baseline best lies within same budget; not a new paired rerun or final three-seed result.'}
    save(dest / 'completed.json', completed)
    print(json.dumps(completed), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['unit', 'preflight', 'train'])
    args = parser.parse_args()
    if args.mode == 'unit':
        print(json.dumps(unit()))
    else:
        try:
            preflight() if args.mode == 'preflight' else train()
        except Exception:
            # Task-owned log only; never modify original checkpoints or restart.
            folder = OUT / ('preflight' if args.mode == 'preflight' else 'screen')
            if OWNS_PHASE and not (folder / 'failed.json').exists():
                save(folder / 'failed.json', {'time': now(), 'traceback': traceback.format_exc(),
                                            'automatic_retry': False})
            raise
