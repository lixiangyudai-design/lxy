"""Fixed-budget paired DeMo/control screen; immutable accepted EI+MSRA features."""
import argparse
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT))
from reproduction.branch_diagnostic_20261019 import read, save, sha, now, measure

OWNED = None
ARMS = ['plain', 'demo']
CLASSES = ['no_amd', 'dry_amd', 'pcv', 'wet_amd']


def jobs():
    s = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
                       check=True, capture_output=True, text=True).stdout
    return [int(x.strip()) for x in s.splitlines() if x.strip()]


def context():
    import torch
    from reproduce import seed_all
    assert not [p for p in jobs() if p != os.getpid()], 'Other GPU computation exists'
    assert os.environ.get('EI_USE_SDPA') == '1' and torch.cuda.is_bf16_supported()
    os.chdir(ROOT); torch.set_num_threads(4); seed_all(0)
    protocol = read(OUT/'protocol.json')
    settings = read(ROOT/'reproduction/settings.json'); cfg = read(settings['configs']['fusion'])
    os.environ['DINOV2_B_CKPT'] = settings['base_checkpoint']
    ref = read(ROOT/protocol['baseline_reference']); pre = read(ROOT/protocol['preflight_receipt'])
    assert pre['state'] == 'passed' and pre['baseline79_exact'] and pre['all_initial_real_gradients_nonzero']
    assert ref['checkpoint_sha256'] == protocol['starting_checkpoint_sha256']
    assert sha(ref['checkpoint']) == ref['checkpoint_sha256']
    assert sha(ref['validation_npz']) == ref['validation_npz_sha256']
    files = {str(ROOT/p): sha(ROOT/p) for p in ['nets/ei_fusion.py','nets/processor.py','nets/base_net.py',
        'data/dataloader.py','data/dataset.py','data/augmentation.py','reproduction/ccf_residual_20261021.py',
        'reproduction/smsa_patch_adapter.py','reproduction/demo_bimodal_interface_20261021/bimodal_demo.py',
        'reproduction/demo_bimodal_interface_20261021/ei_feature_tap.py',
        'reproduction/demo_bimodal_interface_20261021/untrained_bimodal_initial_state.pt']}
    for path in [OUT/'screen.py', OUT/'screen_heads.py', OUT/'run_phase.py', OUT/'protocol.json', Path(ref['checkpoint']),
                 Path(ref['validation_npz']), ROOT/'reproduction/settings.json', Path(settings['configs']['fusion']),
                 Path(cfg['paths']['mapping_path']), Path(cfg['paths']['collection_root'])/'mmc-amd_train_balance/anno.txt',
                 Path(cfg['paths']['collection_root'])/'mmc-amd_val/anno.txt']:
        files[str(path)] = sha(path)
    initial = ROOT/'reproduction/demo_bimodal_interface_20261021/untrained_bimodal_initial_state.pt'
    return protocol, cfg, ref, files, initial


def full_metrics(scores, labels):
    import numpy as np
    from sklearn.metrics import average_precision_score, precision_recall_fscore_support
    result = measure(scores, labels)
    p, r, f, _ = precision_recall_fscore_support(labels, scores.argmax(1), labels=range(4), zero_division=0)
    result.update(Precision=float(p.mean()), Recall=float(r.mean()), F1=float(f.mean()),
                  class_AP=average_precision_score(np.eye(4)[labels], scores, average=None).tolist())
    return result


def prepare():
    global OWNED
    import numpy as np
    import torch
    from data import build_dataloader
    from nets import build_model
    from reproduction.ccf_residual_20261021 import load_msra_baseline
    from reproduction.shared_gate_control_20261019 import tensor_hash
    from reproduction.demo_bimodal_interface_20261021.ei_feature_tap import EIFeatureTap
    from screen_heads import heads, arguments
    dest = OUT/'prepare'; dest.mkdir(); OWNED = dest
    save(dest/'started.json', {'time': now(), 'pid': os.getpid(), 'stage': 'cache_and_preflight'})
    protocol, cfg, ref, files, initial = context()
    save(dest/'source_manifest.json', files)
    tp = copy.deepcopy(cfg['training_params']); tp['num_workers'] = 0
    train = build_dataloader(cfg['paths'], tp, cfg['augmentation_params'], 'mmc-amd_train_balance', cfg['paths']['mapping_path'], False)
    balanced = list(train.dataset.lst); unique = {}
    for row in balanced:
        assert row[0] not in unique or unique[row[0]] == row
        unique[row[0]] = row
    train.dataset.lst = list(unique.values())
    val = build_dataloader(cfg['paths'], tp, cfg['augmentation_params'], 'mmc-amd_val', cfg['paths']['mapping_path'], False)
    assert len(balanced) == 1168 and len(train.dataset) == 610 and len(val.dataset) == 79
    assert not set(unique) & {row[0] for row in val.dataset.lst}
    required = (610+79)*2*1025*768*4
    assert shutil.disk_usage(OUT).free > required*1.2+2*1024**3, 'Insufficient feature-cache space; nothing deleted'
    image_paths = set()
    for loader in [train, val]:
        for row in loader.dataset.lst:
            for images in loader.dataset.get_img_paths(row[0]).values():
                assert len(images) == 1
                image_paths.update(images)
    image_manifest = {str(p): sha(p) for p in sorted(image_paths)}
    save(dest/'image_manifest.json', image_manifest)
    base = load_msra_baseline(build_model(tp['net'], tp, False, 'mmc', 0).model, ref).cuda().eval()
    frozen_hash = tensor_hash(base.state_dict().items())
    cache_dir = OUT/'cache'; cache_dir.mkdir()
    meta = {}; cache_hashes = {}
    for split, loader in [('train', train), ('val', val)]:
        file = cache_dir/f'{split}_tokens.npy'
        mm = np.lib.format.open_memmap(file, mode='w+', dtype=np.float32, shape=(len(loader.dataset), 2, 1025, 768))
        ids_all, ys_all, base_all, row_hashes = [], [], [], []
        for batch_number, (ids, xs, y) in enumerate(loader):
            xg = {m: x.float().cuda() for m, x in xs.items()}
            with EIFeatureTap(base, len(ids)) as tap:
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    result = base(xg)
                f = tap.materialize()
                tokens = torch.stack([torch.cat([f[k]['cls'].unsqueeze(1), f[k]['patches']], 1) for k in ['0', '1']], 1).float().cpu().numpy()
            offset = len(ids_all); mm[offset:offset+len(ids)] = tokens
            row_hashes.extend(hashlib.sha256(t.tobytes()).hexdigest() for t in tokens)
            ids_all.extend(ids); ys_all.extend(y.tolist()); base_all.append(result[0].float().cpu().numpy())
            if batch_number % 10 == 0 or len(ids_all) == len(loader.dataset):
                status = {'time': now(), 'stage': 'extract', 'split': split, 'cases': len(ids_all), 'total': len(loader.dataset)}
                save(dest/f'{split}_cases{len(ids_all):04d}.json', status); print(json.dumps(status), flush=True)
            del f, tokens, result, xg
        mm.flush(); del mm
        scores = np.concatenate(base_all)
        meta[split] = {'ids': ids_all, 'labels': torch.tensor(ys_all), 'row_sha256': row_hashes}
        if split == 'val':
            expected = np.load(ref['validation_npz'], allow_pickle=False)
            assert np.array_equal(np.array(ids_all), expected['ids']) and np.array_equal(np.array(ys_all), expected['labels'])
            assert np.array_equal(scores, expected['scores']), 'Accepted baseline no longer exactly reproduces'
            np.savez_compressed(dest/'baseline_validation.npz', ids=np.array(ids_all), labels=ys_all, scores=scores)
        cache_hashes[str(file)] = sha(file)
    assert tensor_hash(base.state_dict().items()) == frozen_hash
    assert all(p.grad is None for p in base.parameters())
    del base; gc.collect(); torch.cuda.empty_cache()
    index = {v: i for i, v in enumerate(meta['train']['ids'])}
    meta['balanced_index'] = torch.tensor([index[row[0]] for row in balanced])
    assert torch.bincount(meta['train']['labels'][meta['balanced_index']], minlength=4).tolist() == [292]*4
    torch.save(meta, cache_dir/'metadata.pt'); cache_hashes[str(cache_dir/'metadata.pt')] = sha(cache_dir/'metadata.pt')
    save(dest/'cache_manifest.json', cache_hashes)
    models = heads(initial)
    init_meta = {}
    for arm, head in models.items():
        file = OUT/f'initial_{arm}.pt'
        state = head.state_dict()
        torch.save({'state_dict': state, 'arm': arm, 'trained': False}, file)
        init_meta[arm] = {'parameters': sum(p.numel() for p in head.parameters()),
                         'trainable': sum(p.numel() for p in head.parameters() if p.requires_grad),
                         'state_sha256': tensor_hash(state.items()), 'file_sha256': sha(file)}
    save(dest/'initialization.json', init_meta)
    mm = np.load(cache_dir/'train_tokens.npy', mmap_mode='r', allow_pickle=False)
    ix = [next(i for i, label in enumerate(meta['train']['labels'].tolist()) if label == c) for c in range(4)]
    tokens = torch.from_numpy(np.array(mm[ix], copy=True)).cuda()
    token_hash = tensor_hash([('inputs', tokens)])
    checks = {}
    for arm, head in models.items():
        head.cuda().train(); opt = torch.optim.SGD([p for p in head.parameters() if p.requires_grad], lr=.01, momentum=.9)
        norms = []
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                s = head(*arguments(tokens)); loss = torch.nn.functional.cross_entropy(s, torch.arange(4, device='cuda'))
            loss.backward()
            assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters() if p.requires_grad)
            norms.append({n: float(p.grad.norm()) for n, p in head.named_parameters() if p.requires_grad})
            opt.step()
        assert tensor_hash([('inputs', tokens)]) == token_hash
        checks[arm] = {'steps': 2, 'finite_gradients': True, 'initial_grad_norms': norms[0], 'input_not_mutated': True,
                       'preflight_state_not_reused': True}
    assert all(sha(p) == h for p, h in files.items()) and all(sha(p) == h for p, h in image_manifest.items())
    save(dest/'passed.json', {'state': 'passed', 'time': now(), 'frozen_base_state_sha256': frozen_hash,
        'frozen_base_unchanged': True, 'source_images_unchanged': True, 'baseline79_exact': True,
        'unique_train_records': 610, 'balanced_rows': 1168, 'validation_records': 79,
        'train_class_support_unique': torch.bincount(meta['train']['labels'], minlength=4).tolist(),
        'cache_bytes': required, 'heads': init_meta, 'checks': checks, 'no_Test': True, 'formal_updates_started': False})
    os.sync()


def run():
    global OWNED
    import numpy as np
    import torch
    from reproduction.shared_gate_control_20261019 import tensor_hash
    from screen_heads import heads, arguments
    dest = OUT/'run'; dest.mkdir(); OWNED = dest
    save(dest/'started.json', {'time': now(), 'pid': os.getpid(), 'seed': 0, 'updates_each_arm': 1470})
    protocol, cfg, ref, files, initial = context()
    prep = read(OUT/'prepare/passed.json'); assert prep['state'] == 'passed'
    assert read(OUT/'formal_launch_review.json')['state'] == 'passed'
    assert files == read(OUT/'prepare/source_manifest.json')
    cache_hashes = read(OUT/'prepare/cache_manifest.json')
    assert all(sha(p) == h for p, h in cache_hashes.items())
    meta = torch.load(OUT/'cache/metadata.pt', map_location='cpu', weights_only=True)
    train_mm = np.load(OUT/'cache/train_tokens.npy', mmap_mode='r', allow_pickle=False)
    val_mm = np.load(OUT/'cache/val_tokens.npy', mmap_mode='r', allow_pickle=False)
    models = heads(initial); optimizers = {}; rng_states = {}
    for arm, head in models.items():
        init = torch.load(OUT/f'initial_{arm}.pt', map_location='cpu', weights_only=True)
        assert init['trained'] is False and sha(OUT/f'initial_{arm}.pt') == prep['heads'][arm]['file_sha256']
        head.load_state_dict(init['state_dict'], strict=True)
        assert tensor_hash(head.state_dict().items()) == prep['heads'][arm]['state_sha256']
        head.cuda().train(); (dest/arm).mkdir()
        optimizers[arm] = torch.optim.SGD([p for p in head.parameters() if p.requires_grad], lr=.01, momentum=.9, weight_decay=.0001)
        assert {id(p) for p in head.parameters() if p.requires_grad} == {id(p) for group in optimizers[arm].param_groups for p in group['params']}
        rng_states[arm] = torch.cuda.get_rng_state().clone()
    best = {}; validation_rows = {a: [] for a in ARMS}
    def validate(step):
        with torch.random.fork_rng(devices=[0]):
            for arm, head in models.items():
                head.eval(); scores = []
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    for i in range(0, 79, 8):
                        x = torch.from_numpy(np.array(val_mm[i:i+8], copy=True)).cuda()
                        scores.append(head(*arguments(x)).float().cpu().numpy())
                s = np.concatenate(scores); m = full_metrics(s, meta['val']['labels'].numpy())
                state_hash = tensor_hash(head.state_dict().items())
                row = {'iteration': step, 'time': now(), 'metrics': m, 'head_state_sha256': state_hash}
                folder = dest/arm
                save(folder/f'validation_step{step:04d}.json', row)
                np.savez_compressed(folder/f'validation_step{step:04d}.npz', ids=np.array(meta['val']['ids']), labels=meta['val']['labels'].numpy(), scores=s)
                validation_rows[arm].append(row)
                if arm not in best or m['mAP'] > best[arm]['metrics']['mAP']:
                    best[arm] = row
                    torch.save({'state_dict': {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                                'iteration': step, 'arm': arm, 'base_checkpoint_sha256': ref['checkpoint_sha256']}, folder/'best_head.pt')
                head.train()
                print(json.dumps({'stage': 'validation', 'arm': arm, 'iteration': step, 'mAP': m['mAP'], 'mS2': m['mS2']}), flush=True)
    validate(0)
    generator = torch.Generator().manual_seed(0)
    balanced = meta['balanced_index']; permutation = balanced[torch.randperm(len(balanced), generator=generator)]; cursor = 0
    with (dest/'paired_training.jsonl').open('x', encoding='utf8') as log:
        for step in range(1, 1471):
            if cursor >= len(permutation):
                permutation = balanced[torch.randperm(len(balanced), generator=generator)]; cursor = 0
            ix = permutation[cursor:cursor+8]; cursor += 8
            assert len(ix) == 8
            x = torch.from_numpy(np.array(train_mm[ix.numpy()], copy=True)).cuda()
            y = meta['train']['labels'][ix].cuda()
            digest = hashlib.sha256(''.join(meta['train']['row_sha256'][i] for i in ix.tolist()).encode()).hexdigest()
            lr = .01*step/147 if step <= 147 else 1e-6+(.01-1e-6)*.5*(1+math.cos(math.pi*(step-147)/(1470-147)))
            values = {}
            for arm, head in models.items():
                torch.cuda.set_rng_state(rng_states[arm])
                opt = optimizers[arm]; opt.param_groups[0]['lr'] = lr; opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    prediction = head(*arguments(x)); loss = torch.nn.functional.cross_entropy(prediction, y)
                loss.backward()
                assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters() if p.requires_grad), arm
                opt.step(); values[arm] = float(loss.detach()); rng_states[arm] = torch.cuda.get_rng_state().clone()
            row = {'iteration': step, 'indices': ix.tolist(), 'ordered_row_sha256': digest, 'labels': y.cpu().tolist(),
                   'lr': lr, 'CE': values, 'same_input_tensor_for_both_heads': True}
            if step == 1 or step % 147 == 0:
                row['actual_full_input_sha256'] = tensor_hash([('tokens', x)])
            log.write(json.dumps(row)+'\n')
            if step % 20 == 0:
                log.flush(); save(dest/f'status_step{step:04d}.json', {'time': now(), **row})
            if step % 147 == 0:
                log.flush(); validate(step)
    assert abs(lr-1e-6) < 1e-12
    completed = {'state': 'completed', 'time': now(), 'seed': 0, 'iterations_each': 1470,
                 'source_inputs_unchanged': True, 'cache_unchanged': True, 'images_unchanged': True,
                 'frozen_base_unchanged': True, 'frozen_base_state_sha256': prep['frozen_base_state_sha256'],
                 'no_Test': True, 'server_kept_on': True, 'arms': {}}
    for arm, head in models.items():
        folder = dest/arm
        torch.save({'state_dict': {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                    'iteration': 1470, 'arm': arm}, folder/'final_head.pt')
        payload = torch.load(folder/'best_head.pt', map_location='cpu', weights_only=True)
        assert best[arm] == max(validation_rows[arm], key=lambda z: z['metrics']['mAP'])
        assert payload['iteration'] == best[arm]['iteration']
        assert tensor_hash(payload['state_dict'].items()) == best[arm]['head_state_sha256']
        completed['arms'][arm] = {'best': best[arm], 'final': validation_rows[arm][-1],
                                  'parameters': prep['heads'][arm]['parameters'], 'trainable': prep['heads'][arm]['trainable'],
                                  'best_checkpoint': str(folder/'best_head.pt'), 'best_checkpoint_sha256': sha(folder/'best_head.pt'),
                                  'final_checkpoint_sha256': sha(folder/'final_head.pt')}
    assert all(sha(p) == h for p, h in files.items())
    assert all(sha(p) == h for p, h in cache_hashes.items())
    assert all(sha(p) == h for p, h in read(OUT/'prepare/image_manifest.json').items())
    b = protocol['baseline']; d = best['demo']['metrics']; c = best['plain']['metrics']; tol = 1e-10
    completed['accepted'] = bool(d['mAP'] > b['mAP']+tol and d['mS2'] >= b['mS2']-tol and d['mAP'] > c['mAP']+tol and d['mS2'] >= c['mS2']-tol)
    completed['acceptance_rule'] = protocol['acceptance']
    save(dest/'completed.json', completed); save(OUT/'summary.json', completed); os.sync()
    print(json.dumps({'state': 'completed', 'accepted': completed['accepted'], 'best': {a: best[a] for a in ARMS}}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('phase', choices=['prepare', 'run']); args = parser.parse_args()
    try:
        prepare() if args.phase == 'prepare' else run()
    except Exception as exc:
        if OWNED is not None:
            save(OWNED/'failed.json', {'state': 'failed', 'time': now(), 'error': str(exc), 'type': type(exc).__name__,
                                     'traceback': traceback.format_exc(), 'no_automatic_retry': True})
            os.sync()
        raise
