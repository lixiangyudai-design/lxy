"""Frozen-original-EI spatial-uniform MSRA control; exploratory additional1470-update cap.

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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from reproduction.branch_diagnostic_20261019 import read, sha, save, now, measure
from reproduction.msra_spatial_uniform_control_20261031.control_helper import attach_frozen_adapters, repair_build_model, load_frozen_baseline, unit

OUT = ROOT / 'reproduction/msra_spatial_uniform_control_20261031'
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
    locked = read(OUT / 'protocol.json')
    assert cfg['training_params'] == locked['training_params']
    assert cfg['augmentation_params'] == locked['augmentation_params']
    os.environ['DINOV2_B_CKPT'] = settings['base_checkpoint']
    assert settings['collections'][:2] == ['mmc-amd_train_balance','mmc-amd_val']
    historical = read(OUT / 'historical_initialization.json')
    files = dict(historical['source_input_sha256'])
    for path,digest in files.items():
        assert sha(path) == digest, 'Historical input changed: ' + path
    for path in [Path(__file__), OUT/'spatial_uniform_adapter.py', OUT/'control_helper.py',
                 OUT/'protocol.json', OUT/'baseline_seed0_validation_reference.json',
                 OUT/'historical_start_val.npz', OUT/'historical_initialization.json']:
        files[str(path)] = sha(path)
    seed_all(0)
    return settings,cfg,files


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
    model = load_frozen_baseline(proc.model)
    original_hash = tensor_hash(model.state_dict().items())
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state().clone()
    attach_frozen_adapters(model)
    assert torch.equal(cpu_rng, torch.get_rng_state())
    assert torch.equal(cuda_rng, torch.cuda.get_rng_state())
    assert tensor_hash((n, p) for n, p in model.state_dict().items() if not n.startswith('smsa_adapters.')) == original_hash
    assert tensor_hash(model.smsa_adapters.state_dict().items()) == read(OUT/'historical_initialization.json')['adapter_parameter_sha256']
    model.to('cuda:0').eval()
    model._smsa_capture = True
    def forward(inputs):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return model(inputs)
    model._smsa_enabled = False
    with torch.inference_mode():
        original = forward(xs)
    model._smsa_enabled = True
    with torch.inference_mode():
        adapted = forward(xs)
    assert torch.equal(original[0], adapted[0]) and torch.equal(original[3], adapted[3])
    assert all(torch.equal(original[i][k], adapted[i][k]) for i in [1, 2] for k in [0, 1])
    layout = copy.deepcopy(model._smsa_layout)
    assert len(layout) == 2 and all(v['patch_tokens'] == 1024 and v['prompt_tokens'] == 1 for v in layout.values())
    model._smsa_capture = False
    del original, adapted
    def loss_and_score(inputs, labels):
        fused, first, second, route = forward(inputs)
        target = (torch.stack([F.cross_entropy(second[k].float().detach(), labels, reduction='none')
                               for k in [0, 1]], 1) * torch.tensor([1., .001], device=labels.device)).argmin(1)
        loss = F.cross_entropy(fused.float(), labels) + .1 * route_supervision_loss(route.float(), target)
        loss = loss + sum(.3 * F.cross_entropy(first[k].float(), labels)
                          + F.cross_entropy(second[k].float(), labels) for k in [0, 1])
        return loss, fused, second
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.001,
                          momentum=.95, weight_decay=0)
    trace, gradient_probes = [], []
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, 33):
        opt.zero_grad(set_to_none=True)
        loss, score, second = loss_and_score(xs, y)
        assert torch.isfinite(loss)
        if step == 1:
            uppers = [a.up.weight for a in model.smsa_adapters.values()]
            assert not F.cross_entropy(score.float(), y).requires_grad
            fused_grads = [None for p in uppers]
            aux = sum(F.cross_entropy(second[k].float(), y) for k in [0, 1])
            aux_grads = torch.autograd.grad(aux, uppers, retain_graph=True)
            aux_norms = [float(g.norm()) for g in aux_grads]
            assert all(v > 0 for v in aux_norms)
            del fused_grads, aux_grads, aux
        loss.backward()
        missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, missing
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
        if step in [1, 2]:
            probe = {n: float(p.grad.norm()) for n, p in model.smsa_adapters.named_parameters()}
            for key in model.smsa_adapters:
                assert probe[key + '.up.weight'] > 0
                if step == 2:
                    assert all(v > 0 for n,v in probe.items() if n.startswith(key+'.')), probe
            gradient_probes.append({'step': step, 'norms': probe})
        opt.step()
        if step == 1 or step % 20 == 0 or step == 32:
            row = {'step': step, 'total_loss': float(loss.detach()),
                   'classification_CE': float(F.cross_entropy(score.float(), y).detach()),
                   'accuracy': float((score.argmax(1) == y).float().mean())}
            trace.append(row)
            save(dest / f'status_step{step:04d}.json', {'state': 'running', 'time': now(), **row})
            print(json.dumps({'preflight': row}), flush=True)
        del loss, score, second
    with torch.inference_mode():
        score = forward(xs)[0].float()
        final = {'classification_CE': float(F.cross_entropy(score, y)),
                 'accuracy': float((score.argmax(1) == y).float().mean())}
    assert np.isfinite(final['classification_CE'])
    assert tensor_hash((n,p) for n,p in model.state_dict().items() if not n.startswith('smsa_adapters.')) == original_hash
    del score
    # Batch8 training memory check. Preflight state is never used for formal initialization.
    opt.zero_grad(set_to_none=True)
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    xs8 = {k: v.repeat(2, 1, 1, 1, 1) for k, v in xs.items()}
    y8 = y.repeat(2)
    loss, score, second = loss_and_score(xs8, y8)
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    memory = {'batch': 8, 'max_allocated_bytes': torch.cuda.max_memory_allocated(),
              'max_reserved_bytes': torch.cuda.max_memory_reserved(),
              'total_bytes': torch.cuda.get_device_properties(0).total_memory,
              'batch_is_repeated_four_case_train_probe': True}
    del loss, score, second
    assert all(sha(p) == h for p, h in files.items())
    save(dest / 'passed.json', {'time': now(), 'state': 'passed', 'unit': unit(),
                              'initial_original_parameter_sha256': original_hash,
                              'cpu_and_cuda_rng_preserved_on_attach': True,
                              'frozen_state_unchanged': True, 'probe_steps': 32,
                              'probe_scope': 'short gradient and immutable-baseline check; not a new200-step overfit claim',
                              'initial_all_outputs_exact': True, 'all_trainable_gradients_present_finite': True,
                              'adapter_gradient_probes': gradient_probes, 'aux_up_gradient_norms': aux_norms,
                              'fused_loss_to_adapters_is_detached': True, 'token_layout': layout,
                              'trace': trace, 'final': final, 'batch8_memory_probe': memory,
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
    cfg_path = dest / 'fusion_seed0_spatial_uniform_control.json'
    cfg['paths']['output_root'] = str(OUT / 'outputs')
    save(cfg_path, cfg)
    paths = copy.deepcopy(cfg['paths'])
    paths.update(train_collection=settings['collections'][0], val_collection=settings['collections'][1],
                 config_path=str(cfg_path))
    capture = {}
    init = {}
    def build(**kw):
        processor = repair_build_model(**kw)
        model = processor.model
        init.update(base_parameter_sha256=tensor_hash((n, p) for n, p in model.state_dict().items()
                                                     if not n.startswith('smsa_adapters.')),
                    adapter_parameter_sha256=tensor_hash(model.smsa_adapters.state_dict().items()))
        assert init['base_parameter_sha256'] == pre['initial_original_parameter_sha256']
        assert init['adapter_parameter_sha256'] == read(OUT/'historical_initialization.json')['adapter_parameter_sha256']
        assert {id(p) for g in processor.opt.optim.param_groups for p in g['params']} == {id(p) for p in model.parameters() if p.requires_grad}
        assert sum(p.numel() for p in model.smsa_adapters.parameters()) == 198016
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
            from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate
            canonical = evaluate(scores, labels)['metrics']['softmax']
            if self.iteration == 0:
                reference = read(OUT / 'baseline_seed0_validation_reference.json')['validation_metrics']
                assert all(abs(metrics[k]-reference[k])<1e-10 for k in ['mAP','mAUC','mS2'])
                historical = np.load(OUT/'historical_start_val.npz',allow_pickle=False)
                assert np.array_equal(names,historical['ids'])
                assert np.array_equal(labels,historical['labels'])
                assert np.array_equal(scores,historical['scores']), 'Step0 historical EI output differs'
            record = {'iteration': self.iteration, 'time': now(), 'metrics': metrics,
                      'canonical_softmax_metrics': canonical, 'best_validation_mAP': float(self.metric), 'no_improve': self.no_improve}
            save(dest / f'validation_step{self.iteration:04d}.json', record)
            np.savez_compressed(dest / f'validation_step{self.iteration:04d}.npz',
                                ids=np.array(names), labels=labels, scores=scores)
            print(json.dumps({'validation': record}), flush=True)
            if self.iteration >= LIMIT:
                self.end = True
    t = ScreenTrainer(paths, copy.deepcopy(cfg['training_params']), cfg['augmentation_params'], '-1')
    assert t.run_num == 0 and t.inter_val == 147 and t.accelerator.mixed_precision == 'bf16'
    save(dest / 'initialization.json', {**init, 'new_parameters': 198016, 'source_input_sha256': files,
                                       'start_from_original_EI_best441': True, 'same_seed0_unimodal_source_dependencies': True, 'preflight_initial_state_matches': True,
                                       'original_Trainer_and_Accelerate': True, 'train_rows': 1168,
                                       'validation_cases': 79})
    t.train()
    cp = Path(t.out) / 'best_model.pkl'
    assert cp.exists() and t.iteration <= LIMIT
    raw = t.accelerator.unwrap_model(t.model.model)
    assert tensor_hash(raw.smsa_adapters.state_dict().items()) != init['adapter_parameter_sha256']
    assert tensor_hash((n,p) for n,p in raw.state_dict().items() if not n.startswith('smsa_adapters.')) == init['base_parameter_sha256']
    assert all(sha(p) == h for p, h in files.items())
    validations = [read(p) for p in sorted(dest.glob('validation_step*.json'))]
    best = max(validations, key=lambda v: v['metrics']['mAP'])
    assert abs(best['metrics']['mAP'] - t.metric) < 1e-10
    reference = read(OUT / 'baseline_seed0_validation_reference.json')
    baseline = reference['validation_metrics']
    completed = {'state': 'completed', 'time': now(), 'seed': 0, 'iterations': t.iteration,
                 'budget_cap': LIMIT, 'best_by_original_validation_mAP': best,
                 'checkpoint': str(cp), 'checkpoint_sha256': sha(cp),
                 'adapter_parameters_changed': True, 'source_inputs_unchanged': True, 'frozen_state_unchanged': True,
                 'baseline_seed0_best_validation': baseline,
                 'difference_pp': {k: 100 * (best['metrics'][k] - baseline[k]) for k in ['mAP', 'mAUC', 'mS2']},
                 'test_evaluated': False, 'baseline_best_step': 441,
                 'scope': 'Exploratory refinement of selected original EI seed0 best441; original parameters and route frozen, only198016 spatial-uniform MSRA adapter parameters trained; extra1470-update budget, not matched cold-start reproduction.',
                 'beats_original_EI_historical_rule_only': bool(best['metrics']['mAP'] > baseline['mAP'] + 1e-10 and best['metrics']['mS2'] >= baseline['mS2'] - 1e-10),
                 'fallback_checkpoint': reference['original_checkpoint']}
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
