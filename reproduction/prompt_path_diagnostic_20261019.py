"""Frozen-checkpoint prompt-path and OCT head diagnosis; validation only.

All hypotheses are evaluated, no fitting, label-dependent routing or retries.
Cross-checkpoint hybrids are local probes of co-adaptation, not deployable methods.
"""
import argparse
import copy
import gc
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproduction.branch_diagnostic_20261019 import read, sha, save, now, measure

OUT = ROOT / 'reproduction/prompt_path_diagnostic_20261019'
SOURCE = ROOT / 'reproduction/shared_gate_20261019'
OWNS_OUTPUT = False


def oct_forward(model, image, prompt):
    """Original EIFusion second-OCT operations, retaining the prompt token."""
    B, I, C, H, W = image.shape
    assert I == 1 and prompt.shape == (B, 1, model.proj_dim)
    net = model.second_backbones['1']
    name = model.backbone_names['1']
    x = model.forward_pre_blocks(image.reshape(B * I, C, H, W), net.backbone, name)
    x = x.reshape(B, I, -1, model.proj_dim)
    p = prompt.unsqueeze(1).expand(-1, I, -1, -1)
    x = model.forward_blocks(x, net.backbone, name, p)
    _, _, L, D = x.shape
    x = model.forward_post_blocks(x.reshape(B * I, L, D), net.backbone, name)
    features = x.reshape(B, I, L, D).mean(1)[:, 0]
    return net.fc(features), features


def check_exact(a, b, name):
    assert a.shape == b.shape and np.array_equal(a, b), name + ' differs from saved original output'


def unit():
    import torch
    # An explicitly constructed prompt-sensitive toy detects omitted prompt,
    # wrong image dimension and classifier-feature handling in oct_forward.
    class FakeNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Identity()
            self.fc = torch.nn.Identity()
    class FakeModel:
        proj_dim = 4
        backbone_names = {'1': 'toy'}
        second_backbones = {'1': FakeNet()}
        def forward_pre_blocks(self, image, backbone, name):
            return image.mean((1, 2, 3))[:, None, None].expand(-1, 2, 4).clone()
        def forward_blocks(self, x, backbone, name, prompt):
            return x + prompt
        def forward_post_blocks(self, x, backbone, name):
            return x
    image = torch.ones(2, 1, 3, 4, 4)
    p = torch.arange(8.).reshape(2, 1, 4)
    with torch.inference_mode():
        score, feature = oct_forward(FakeModel(), image, p)
    assert torch.equal(score, p[:, 0] + 1) and torch.equal(score, feature)
    assert score.shape == (2, 4) and not score.requires_grad
    print(json.dumps({'passed': True, 'prompt_sensitive_OCT_shape_probe': True}))


def run():
    global OWNS_OUTPUT
    import torch
    from data import build_dataloader
    from nets import build_model
    from reproduce import seed_all
    from reproduction.shared_gate_control_20261019 import tensor_hash
    os.chdir(ROOT)
    if OUT.exists():
        raise RuntimeError('No overwrite or automatic retry')
    OUT.mkdir()
    OWNS_OUTPUT = True
    save(OUT / 'started.json', {'time': now(), 'pid': os.getpid(), 'validation_only': True,
                              'seed_order': [2, 0, 1], 'no_training': True})
    assert os.environ.get('EI_USE_SDPA') == '1'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(4)
    settings_path = ROOT / 'reproduction/settings.json'
    settings = read(settings_path)
    config_path = Path(settings['configs']['fusion'])
    cfg = read(config_path)
    tp = copy.deepcopy(cfg['training_params'])
    assert tp['batch_size'] == 8 and settings['collections'][1] == 'mmc-amd_val'
    assert tp['modality_idx'] == [0, 1]
    assert all(a['size_h'] == a['size_w'] == 448 for a in cfg['augmentation_params'])
    prior_summary_path = ROOT / 'reproduction/branch_diagnostic_20261019/summary.json'
    previous = read(prior_summary_path)
    helper = ROOT / 'reproduction/branch_diagnostic_20261019.py'
    assert previous['state'] == 'completed' and sha(helper) == previous['input_sha256'][str(helper)]
    tp['num_workers'] = 0
    os.environ['DINOV2_B_CKPT'] = settings['base_checkpoint']
    seed_all(2)
    loader = build_dataloader(cfg['paths'], tp, cfg['augmentation_params'],
                              settings['collections'][1], cfg['paths']['mapping_path'], False)
    assert len(loader.dataset) == 79 and not loader.dataset.train
    tracked = {str(settings_path): sha(settings_path), str(Path(__file__).resolve()): sha(__file__),
               str(helper): sha(helper), str(prior_summary_path): sha(prior_summary_path)}
    for row in loader.dataset.lst:
        for paths in loader.dataset.get_img_paths(row[0]).values():
            for p in paths:
                tracked[str(p)] = sha(p)
    batches = []
    for names, xs, y in loader:
        assert set(xs) == {0, 1}
        batches.append((list(names), {k: v.float().cpu() for k, v in xs.items()}, y.numpy()))
    ids = np.array([name for names, _, _ in batches for name in names])
    labels = np.concatenate([y for _, _, y in batches])
    assert len(set(ids)) == 79
    input_hash = tensor_hash((f'{i}_{k}', x) for i, (_, xs, _) in enumerate(batches) for k, x in xs.items())
    results = []
    for seed in [2, 0, 1]:
        seed_all(seed)
        folder = SOURCE / f'seed{seed}'
        init_path, receipt_path = folder / 'initialization.json', folder / 'completed.json'
        init, receipt = read(init_path), read(receipt_path)
        assert receipt['state'] == 'completed' and receipt['steps'] == 1470
        expected = dict(init['same_seed_task_weights_and_config'])
        expected.update({str(ROOT / k): v for k, v in init['source_sha256'].items()})
        expected.update({str(init_path): sha(init_path), str(receipt_path): sha(receipt_path)})
        expected[init['base']['path']] = init['base']['sha256']
        for p, h in expected.items():
            assert sha(p) == h, 'Changed input ' + p
        tracked.update(expected)
        processor = build_model(tp['net'], copy.deepcopy(tp), False, 'mmc', seed)
        assert not hasattr(processor, 'opt')
        model = processor.model
        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        model.requires_grad_(False)
        model.to('cuda:0').eval()
        assert set(model.projs_cls) == {'0_1', '1_0'}
        states, copies = {}, {}
        cps = {'selected': receipt['best_validation_mAP']['nll_010']['checkpoint'],
               'final': receipt['final_checkpoints']['nll_010']}
        for tag, cp in cps.items():
            assert sha(cp['path']) == cp['sha256']
            tracked[cp['path']] = cp['sha256']
            base = torch.load(init['base']['path'], map_location='cpu')
            delta = torch.load(cp['path'], map_location='cpu')
            assert delta['base_initial_checkpoint'] == init['base'] and delta['step'] == cp['step']
            assert delta['format'] == 'trainable_parameter_delta_v1' and delta['arm'] == 'nll_010'
            assert set(delta['state_dict']) == trainable
            base.update(delta['state_dict'])  # Replacement values, not additive differences.
            model.load_state_dict(base, strict=True)
            del base, delta
            gc.collect()
            assert tensor_hash((n, p) for n, p in model.named_parameters()
                               if n in trainable and not n.startswith('route.')) == cp['branch_trainable_sha256']
            state_hash = tensor_hash(model.state_dict().items())
            capture, raw, before_projection, before_head = {}, {}, [], []
            def capture_cls(module, args):
                capture['cfp_cls'] = args[0].detach().cpu().clone()
            def capture_head(module, args):
                capture['oct_features'] = args[0].detach().cpu().clone()
            hooks = [model.projs_cls['1_0'].register_forward_pre_hook(capture_cls),
                     model.second_backbones['1'].fc.register_forward_pre_hook(capture_head)]
            try:
                with torch.inference_mode():
                    for _, xs_cpu, _ in batches:
                        xs = {k: v.to('cuda:0') for k, v in xs_cpu.items()}
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            fused, first, second, gates = model(xs)
                        for key, value in {'fused': fused, 'routes': gates, 'cfp_first': first[0],
                                           'oct_first': first[1], 'cfp_second': second[0], 'oct_second': second[1]}.items():
                            raw.setdefault(key, []).append(value.float().cpu().numpy())
                        before_projection.append(capture.pop('cfp_cls'))
                        before_head.append(capture.pop('oct_features'))
            finally:
                for hook in hooks:
                    hook.remove()
            raw = {k: np.concatenate(v) for k, v in raw.items()}
            old_path = ROOT / f'reproduction/branch_diagnostic_20261019/seed{seed}_{tag}.npz'
            tracked[str(old_path)] = sha(old_path)
            old = np.load(old_path, allow_pickle=False)
            check_exact(ids, old['ids'], 'Case order')
            check_exact(labels, old['labels'], 'Labels')
            for k, value in raw.items():
                check_exact(value, old[k], f'{seed}/{tag}/{k}')
            assert tensor_hash(model.state_dict().items()) == state_hash
            states[tag] = {'raw': raw, 'cfp_cls': before_projection, 'oct_features': before_head}
            copies[tag] = {'projection': copy.deepcopy(model.projs_cls['1_0']).eval(),
                           'head': copy.deepcopy(model.second_backbones['1'].fc).eval()}
            arrays = dict(ids=ids, labels=labels, **raw)
            arrays['cfp_cls'] = torch.cat(before_projection).float().numpy()
            arrays['oct_features'] = torch.cat(before_head).float().numpy()
            np.savez_compressed(OUT / f'seed{seed}_{tag}_original.npz', **arrays)
        # Model now holds the final checkpoint. All OCT backbone/head and the
        # unused reverse-direction path stay fixed for the following probes.
        final_model_hash = tensor_hash(model.state_dict().items())
        arm_scores, arm_features = {}, {}
        with torch.inference_mode():
            for source_tag, projection_tag in [('final', 'final'), ('selected', 'final'),
                                                ('final', 'selected'), ('selected', 'selected')]:
                name = f'cfp_{source_tag}__projection_{projection_tag}'
                scores, features = [], []
                for i, (_, xs, _) in enumerate(batches):
                    cfp_cls = states[source_tag]['cfp_cls'][i].to('cuda:0')
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        prompt = copies[projection_tag]['projection'](cfp_cls)
                        score, feature = oct_forward(model, xs[1].to('cuda:0'), prompt)
                    scores.append(score.float().cpu().numpy())
                    features.append(feature.float().cpu().numpy())
                arm_scores[name], arm_features[name] = np.concatenate(scores), np.concatenate(features)
            check_exact(arm_scores['cfp_final__projection_final'], states['final']['raw']['oct_second'], 'Manual final OCT replay')
            check_exact(arm_features['cfp_final__projection_final'], torch.cat(states['final']['oct_features']).float().numpy(), 'Manual final feature replay')
            head_scores = {}
            for features_tag in ['selected', 'final']:
                for head_tag in ['selected', 'final']:
                    name = f'features_{features_tag}__head_{head_tag}'
                    scores = []
                    for feature in states[features_tag]['oct_features']:
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            score = copies[head_tag]['head'](feature.to('cuda:0'))
                        scores.append(score.float().cpu().numpy())
                    head_scores[name] = np.concatenate(scores)
                    if features_tag == head_tag:
                        check_exact(head_scores[name], states[features_tag]['raw']['oct_second'], 'Original classifier replay')
        assert tensor_hash(model.state_dict().items()) == final_model_hash
        assert all(p.grad is None and not p.requires_grad for p in model.parameters())
        for modules in copies.values():
            assert all(not p.requires_grad and p.grad is None for module in modules.values() for p in module.parameters())
        assert tensor_hash((f'{i}_{k}', x) for i, (_, xs, _) in enumerate(batches) for k, x in xs.items()) == input_hash
        record = {'seed': seed, 'checkpoints': cps, 'original_replay_exact': True,
                  'manual_OCT_replay_exact': True, 'original_classifier_replays_exact': True,
                  'model_state_unchanged': True, 'normalized_inputs_unchanged': True,
                  'original': {tag: measure(value['raw']['oct_second'], labels) for tag, value in states.items()},
                  'prompt_path': {k: measure(v, labels) for k, v in arm_scores.items()},
                  'classifier_cross': {k: measure(v, labels) for k, v in head_scores.items()}}
        save(OUT / f'seed{seed}_completed.json', record)
        np.savez_compressed(OUT / f'seed{seed}_prompt_path.npz', ids=ids, labels=labels, **arm_scores)
        np.savez_compressed(OUT / f'seed{seed}_classifier_cross.npz', ids=ids, labels=labels, **head_scores)
        print(json.dumps(record), flush=True)
        results.append(record)
        del model, processor, states, copies, arm_scores, arm_features, head_scores
        gc.collect()
        torch.cuda.empty_cache()
    assert all(sha(p) == h for p, h in tracked.items()), 'Original input file changed'
    save(OUT / 'summary.json', {'state': 'completed', 'finished_at': now(), 'seeds': results,
                              'input_sha256': tracked, 'input_files_unchanged': True, 'test_evaluated': False,
                              'no_training': True, 'normalized_input_sha256': input_hash,
                              'scope': 'Post-hoc checkpoint hybrids on same 79 validation cases. Selected steps differ by seed. Cross-checkpoint co-adaptation can affect compatibility; no isolated general causal or clinical claim. Prompt arms fix final OCT trunk/head. Classifier arms use original native feature tensors. No hyperparameter fitting.'})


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
            if OWNS_OUTPUT and not (OUT / 'failed.json').exists():
                save(OUT / 'failed.json', {'time': now(), 'traceback': traceback.format_exc(),
                                         'automatic_retry': False})
            raise
