"""Authorized bounded real-checkpoint preflight; no formal train command exists."""
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from reproduction.branch_diagnostic_20261019 import read, save, sha, now


def tensor_hash(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def gpu_jobs():
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
                         check=True, capture_output=True, text=True).stdout
    return [int(x.strip()) for x in out.splitlines() if x.strip()]


def main(dest):
    import numpy as np
    import torch
    from torch.nn import functional as F
    from data import build_dataloader
    from nets import build_model
    from reproduce import seed_all
    from reproduction.ccf_residual_20261021 import load_msra_baseline
    from bimodal_demo import BimodalDeMo
    from ei_feature_tap import EIFeatureTap

    os.chdir(ROOT)
    assert not [pid for pid in gpu_jobs() if pid != os.getpid()], 'Other GPU computation exists; preflight not launched'
    assert os.environ.get('EI_USE_SDPA') == '1'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(4)
    protocol = read(HERE/'real_preflight_protocol.json')
    reference = read(ROOT/protocol['baseline_reference'])
    assert reference['checkpoint_sha256'] == protocol['baseline_checkpoint_sha256']
    assert sha(reference['checkpoint']) == reference['checkpoint_sha256']
    assert reference['validation_npz_sha256'] == protocol['baseline_validation_npz_sha256']
    assert sha(reference['validation_npz']) == reference['validation_npz_sha256']
    settings = read(ROOT/'reproduction/settings.json')
    os.environ['DINOV2_B_CKPT'] = settings['base_checkpoint']
    cfg = read(settings['configs']['fusion']); tp = copy.deepcopy(cfg['training_params'])
    tp['num_workers'] = 0
    assert tp['batch_size'] == 8 and tp['n_class'] == 4
    files = {str(p): sha(p) for p in [HERE/'bimodal_demo.py', HERE/'ei_feature_tap.py',
        HERE/'run_real_preflight.py', HERE/'real_preflight_protocol.json', HERE/'untrained_bimodal_initial_state.pt',
        ROOT/'nets/ei_fusion.py', ROOT/'nets/processor.py', ROOT/'nets/base_net.py',
        ROOT/'reproduction/smsa_patch_adapter.py', ROOT/'reproduction/ccf_residual_20261021.py',
        ROOT/'data/dataset.py', ROOT/'data/dataloader.py', ROOT/'data/augmentation.py',
        ROOT/'reproduction/settings.json', Path(settings['configs']['fusion']),
        Path(reference['checkpoint']), Path(reference['validation_npz']),
        Path(cfg['paths']['collection_root'])/'mmc-amd_train/anno.txt',
        Path(cfg['paths']['collection_root'])/'mmc-amd_val/anno.txt', Path(cfg['paths']['mapping_path'])]}
    save(dest/'source_input_manifest.json', files)
    seed_all(0)
    validation = build_dataloader(cfg['paths'], tp, cfg['augmentation_params'], 'mmc-amd_val', cfg['paths']['mapping_path'], False)
    training = build_dataloader(cfg['paths'], tp, cfg['augmentation_params'], 'mmc-amd_train', cfg['paths']['mapping_path'], False)
    classes = ['no_amd', 'dry_amd', 'pcv', 'wet_amd']
    indices = [next(i for i, row in enumerate(training.dataset.lst) if row[1] == c) for c in classes]
    rows = [training.dataset[i] for i in indices]
    image_paths = set()
    for dataset, chosen in [(validation.dataset, list(range(len(validation.dataset)))), (training.dataset, indices)]:
        for i in chosen:
            for paths in dataset.get_img_paths(dataset.lst[i][0]).values():
                image_paths.update(paths)
    image_manifest = {str(p): sha(p) for p in sorted(image_paths)}
    save(dest/'used_image_manifest.json', image_manifest)
    base = load_msra_baseline(build_model(tp['net'], tp, False, 'mmc', 0).model, reference)
    base.requires_grad_(False).cuda().eval()
    base._smsa_capture = True
    frozen_hash = tensor_hash(base)
    payload = torch.load(HERE/'untrained_bimodal_initial_state.pt', map_location='cpu', weights_only=True)
    assert payload['trained'] is False
    cpu_rng = torch.get_rng_state().clone(); cuda_rng = torch.cuda.get_rng_state().clone()
    head = BimodalDeMo()
    head.load_state_dict(payload['state_dict'], strict=True)
    assert tensor_hash(head) == payload['initial_tensor_sha256']
    head.cuda()
    assert torch.equal(cpu_rng, torch.get_rng_state()) and torch.equal(cuda_rng, torch.cuda.get_rng_state())
    assert sum(p.numel() for p in head.parameters()) == 183232
    assert sum(p.numel() for p in head.parameters() if p.requires_grad) == 183040
    save(dest/'initialization.json', {'time': now(), 'base_state_sha256': frozen_hash,
        'base_checkpoint_sha256': reference['checkpoint_sha256'], 'new_initial_sha256': payload['initial_tensor_sha256'],
        'constructor_and_load_preserve_CPU_CUDA_RNG': True, 'new_parameters': 183232,
        'trainable_parameters': 183040, 'new_head_not_identity': True, 'formal_training_started': False})

    expected = np.load(reference['validation_npz'], allow_pickle=False)
    arrays = {k: [] for k in ['ids', 'labels', 'scores', 'routes', 'cfp_second', 'oct_second']}
    cls_seen = {}
    def cls_hook(key):
        def capture(module, args):
            cls_seen[key] = args[0].detach().clone()
        return capture
    handles = [base.second_backbones[k].fc.register_forward_pre_hook(cls_hook(k)) for k in ['0', '1']]
    try:
        for step, (ids, xs, y) in enumerate(validation):
            xg = {m: x.float().cuda() for m, x in xs.items()}
            with EIFeatureTap(base, len(ids)) as tap:
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    result = base(xg)
                features = tap.materialize()
                for k in ['0', '1']:
                    assert torch.equal(features[k]['cls'], cls_seen[k]), 'Captured CLS differs from actual EI classifier input'
                    assert features[k]['patches'].shape == (len(ids), 1024, 768)
            arrays['ids'].extend(ids); arrays['labels'].append(y.numpy())
            for k, tensor in [('scores', result[0]), ('routes', result[3]), ('cfp_second', result[2][0]), ('oct_second', result[2][1])]:
                arrays[k].append(tensor.float().cpu().numpy())
            print(json.dumps({'time': now(), 'stage': 'baseline_replay', 'cases': len(arrays['ids']), 'total': 79}), flush=True)
            del features, result, xg
        arrays = {k: np.array(v) if k == 'ids' else np.concatenate(v) for k, v in arrays.items()}
        assert np.array_equal(arrays['ids'], expected['ids']) and np.array_equal(arrays['labels'], expected['labels'])
        assert np.array_equal(arrays['scores'], expected['scores']), 'Accepted baseline scores do not reproduce exactly'
        np.savez_compressed(dest/'accepted_baseline_replay.npz', **arrays)
    finally:
        for h in handles:
            h.remove()
        cls_seen.clear()

    xs4 = {m: torch.from_numpy(np.stack([row[1][m] for row in rows])).float().cuda() for m in [0, 1]}
    y4 = torch.tensor([row[2] for row in rows], device='cuda')
    with EIFeatureTap(base, 4) as tap:
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            base(xs4)
        features4 = tap.materialize()
    assert all(not t.is_inference() and not t.requires_grad for d in features4.values() for t in [d['patches'], d['cls']])
    optimizer = torch.optim.SGD([p for p in head.parameters() if p.requires_grad], lr=.01, momentum=.9)
    assert {id(p) for p in head.parameters() if p.requires_grad} == {id(p) for g in optimizer.param_groups for p in g['params']}
    head.train(); initial_head_hash = tensor_hash(head)
    losses, first_gradients = [], None
    with (dest/'four_case_probe.jsonl').open('x', encoding='utf8') as log:
        for step in range(1, protocol['head_gradient_steps']+1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                prediction = head(features4['0']['patches'], features4['1']['patches'], features4['0']['cls'], features4['1']['cls'])
                loss = F.cross_entropy(prediction, y4)
            loss.backward()
            assert torch.isfinite(loss)
            assert all(p.grad is None for p in base.parameters())
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters() if p.requires_grad)
            gradients = {name: float(p.grad.float().norm()) for name, p in head.named_parameters() if p.requires_grad}
            assert len(gradients) == 39
            if step == 1:
                assert all(g > 0 for g in gradients.values()), 'Initial real4-case head gradient contains a zero tensor'
                first_gradients = gradients
            optimizer.step()
            record = {'step': step, 'CE': float(loss.detach()), 'fit_accuracy': float((prediction.argmax(1) == y4).float().mean()),
                      'all_trainable_gradients_finite': True, 'base_gradients_None': True}
            losses.append(record)
            log.write(json.dumps(record)+'\n'); log.flush()
    assert tensor_hash(head) != initial_head_hash
    del features4, prediction, loss
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    xs8 = {m: v.repeat(2, 1, 1, 1, 1) for m, v in xs4.items()}
    optimizer.zero_grad(set_to_none=True)
    with EIFeatureTap(base, 8) as tap:
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            base(xs8)
        f8 = tap.materialize()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        pred8 = head(f8['0']['patches'], f8['1']['patches'], f8['0']['cls'], f8['1']['cls'])
        loss8 = F.cross_entropy(pred8, y4.repeat(2))
    loss8.backward()
    assert torch.isfinite(loss8) and torch.isfinite(pred8).all()
    assert all(p.grad is None for p in base.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters() if p.requires_grad)
    memory = {'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
              'total_device_bytes': torch.cuda.get_device_properties(0).total_memory}
    assert memory['peak_reserved_bytes'] < memory['total_device_bytes']
    assert tensor_hash(base) == frozen_hash
    assert all(sha(p) == h for p, h in files.items())
    assert all(sha(p) == h for p, h in image_manifest.items())
    save(dest/'passed.json', {'state': 'passed', 'time': now(), 'baseline79_exact': True,
        'accepted_checkpoint_sha256': reference['checkpoint_sha256'], 'base_state_sha256': frozen_hash,
        'frozen_parameters_and_buffers_unchanged': True, 'source_inputs_unchanged': True,
        'CLS_tap_equals_real_second_classifier_input': True, 'token_layout': base._smsa_layout,
        'trainable_tensors': 39, 'all_initial_real_gradients_nonzero': True,
        'first_gradient_norms': first_gradients, 'probe_steps': len(losses),
        'first_CE': losses[0]['CE'], 'last_CE': losses[-1]['CE'],
        'last_training_fit_accuracy': losses[-1]['fit_accuracy'],
        'scope': '32-step4-training-case head gradient/fit probe, not200-step overfit or val gain',
        'batch8_unique_cases': 4, 'batch8_finite_forward_backward': True, 'memory': memory,
        'preflight_state_not_reused': True, 'formal_training_started': False, 'Test_evaluated': False,
        'server_remains_on': True})
    os.sync()


if __name__ == '__main__':
    dest = HERE/'real_preflight'
    dest.mkdir(exist_ok=False)
    save(dest/'started.json', {'time': now(), 'pid': os.getpid(), 'scope': 'bounded real preflight only'})
    try:
        main(dest)
    except Exception as exc:
        save(dest/'failed.json', {'state': 'failed', 'time': now(), 'error_type': type(exc).__name__,
                                 'message': str(exc), 'traceback': traceback.format_exc(),
                                 'formal_training_started': False, 'no_automatic_retry': True})
        os.sync()
        raise
