"""Two training batches, original EI/MSRA, no optimizer or parameter update."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPRO = ROOT / 'reproduction'
PRIOR = REPRO / 'supcon_msra_gradient_precheck_20261101'
ARM = REPRO / 'msra_scale_condition_control_20261031' / 'A_MSRA'
CACHE = REPRO / 'ei_current_three_module_ablation_sdpa_fixed_20261116/verified_download'
sys.path.insert(0, str(ROOT))
PCV, WET = 2, 3


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f'SHA256 mismatch: {path}')
    return path


def write(path, data):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)


def state_hash(items):
    digest = hashlib.sha256()
    for name, tensor in sorted(items):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def fixed_cohort():
    runtime = read(PRIOR / 'runtime_v1/runtime_manifest.json')
    protocol = read(check(PRIOR / 'fixed_probe_protocol.json',
                          runtime['probe_SHA256']['fixed_probe_protocol.json']))
    annotation = check(ROOT / 'datasplit/mmc-amd_train_balance/anno.txt',
                       runtime['source_SHA256']['datasplit/mmc-amd_train_balance/anno.txt'])
    mapping = read(check(ROOT / 'datasplit/mapping_mmc-amd.json',
                         runtime['source_SHA256']['datasplit/mapping_mmc-amd.json']))
    assert mapping == {'no_amd': 0, 'dry_amd': 1, 'pcv': PCV, 'wet_amd': WET}
    truth = {}
    for line in annotation.read_text(encoding='utf-8-sig').splitlines():
        rid, label = line.rsplit('\t', 1)
        assert truth.setdefault(rid, mapping[label]) == mapping[label]
    assert len(truth) == 610
    ordering = sorted(protocol['batches'], key=lambda b: b['historical_step'])
    batches = [b for b in ordering if PCV in b['labels'] and WET in b['labels']][:2]
    assert [b['historical_step'] for b in batches] == [3, 4]
    for batch in batches:
        ids, labels = batch['record_ids'], batch['labels']
        assert len(ids) == len(labels) == 8
        assert [truth[rid] for rid in ids] == labels
    return runtime, protocol, batches


def objective(logits, labels, record_ids):
    first_by_id = {}
    for index, rid in enumerate(record_ids):
        first_by_id.setdefault(rid, index)
    kept = list(first_by_id.values())
    label = labels[kept]
    margin = (logits[:, WET] - logits[:, PCV])[kept]
    pcv = margin[label == PCV]
    wet = margin[label == WET]
    if pcv.numel() == 0 or wet.numel() == 0:
        raise ValueError('The fixed batch has no eligible cross-class pair')
    return F.softplus(pcv[None, :] - wet[:, None]).mean(), pcv, wet


def check_cached(batches):
    import numpy as np

    cache = check(CACHE / 'MSRA_ON_train610.npz',
                  read(CACHE / 'export_completed.json')['outputs']['MSRA_ON']['SHA256'])
    results = []
    with np.load(cache, allow_pickle=False) as data:
        index = {rid: i for i, rid in enumerate(data['ids'])}
        assert len(index) == 610 and data['single_OCT_logits'].shape == (610, 4)
        for batch in batches:
            ids = batch['record_ids']
            rows = [index[rid] for rid in ids]
            labels = torch.tensor(batch['labels'])
            assert data['labels'][rows].tolist() == labels.tolist()
            z = torch.tensor(data['single_OCT_logits'][rows], dtype=torch.float64,
                             requires_grad=True)
            loss, pcv, wet = objective(z, labels, ids)
            dz, = torch.autograd.grad(loss, z)
            shifted = z.detach().clone()
            shifted[:, WET] += 0.75
            shifted_loss, _, _ = objective(shifted, labels, ids)
            assert torch.equal(shifted_loss, loss.detach())
            assert torch.isfinite(dz).all() and dz.norm() > 0
            assert abs(float(dz[:, WET].sum())) < 1e-12
            results.append(dict(historical_step=batch['historical_step'], records=len(ids),
                                PCV=pcv.numel(), wet_AMD=wet.numel(), pairs=pcv.numel()*wet.numel(),
                                ranking_loss=float(loss.detach()), logit_gradient_l2=float(dz.norm()),
                                common_shift_loss_delta=float(shifted_loss-loss.detach()),
                                native_MSRA_parameter_gradient='NOT_RUN'))
    return dict(state='CACHED_SCORE_CHECK_PASSED', batches=results, cache_SHA256=sha(cache),
                optimizer_instances=0, parameter_updates=0, native_model_forward_calls=0,
                validation_access=0, test_access=0)


def directional_metrics(gradient, other, pcv_axis, wet_axis):
    norm = float(gradient.double().norm())
    other_norm = float(other.double().norm())
    if not norm or not other_norm:
        raise ValueError('Unexpected zero vector')
    unit = gradient.double() / norm
    pcv_move = -float(pcv_axis.double() @ unit)
    wet_move = -float(wet_axis.double() @ unit)
    return dict(norm=norm, cosine_to_CE=float(other.double() @ unit / other_norm),
                directional_mean_pcv_margin_change=pcv_move,
                directional_mean_wet_margin_change=wet_move,
                directional_separation_change=wet_move-pcv_move)


def native(runtime, protocol, batches):
    t0 = time.monotonic()
    for relative, expected in runtime['source_SHA256'].items():
        check(ROOT / relative, expected)
    config = read(check(ARM / 'fusion_control.json', runtime['config_SHA256']))
    base = check(Path(protocol['base_checkpoint']), protocol['base_checkpoint_sha256'])
    adapter = check(Path(protocol['adapter_remote']), protocol['adapter_sha256'])
    if not torch.cuda.is_available():
        raise RuntimeError('Original CUDA BF16 path unavailable')
    if torch.cuda.mem_get_info()[0] < 5 * 1024**3:
        raise RuntimeError('Insufficient free CUDA memory for the original gradient probe')

    from types import SimpleNamespace

    import numpy as np
    from data.augmentation import OurAug
    from data.dataset import BaseDataset, read_rgb_image
    from reproduction.msra_scale_condition_control_20261031.model_control import build_control

    params = config['training_params']
    os.environ['DINOV2_B_CKPT'] = params['dinov2_b_ckpt']
    torch.manual_seed(0)
    proc = build_control('A_MSRA', params['net'], params, False, 'mmc', 0)
    assert not hasattr(proc, 'opt')
    model = proc.model
    compact = torch.load(adapter, map_location='cpu', weights_only=True)
    assert compact['arm'] == 'A_MSRA'
    assert compact['base_checkpoint_sha256'] == protocol['base_checkpoint_sha256']
    model.smsa_adapters.load_state_dict(compact['adapter_state'], strict=True)
    assert all(p.requires_grad == n.startswith('smsa_adapters.')
               for n, p in model.named_parameters())
    assert sum(p.numel() for p in model.smsa_adapters.parameters()) == 198016
    base_hash = state_hash((n, p) for n, p in model.state_dict().items()
                           if not n.startswith('smsa_adapters.'))
    assert base_hash == 'b3c16dd016cbcefcc24ae6d3bf3916d289b28e8214afd41511903959ed6217a5'
    before = state_hash(model.state_dict().items())
    model.cuda().eval()
    assert all(not module.training for module in model.modules())

    named = list(model.smsa_adapters.named_parameters())
    variables = [p for _, p in named]
    data_helper = SimpleNamespace(augs={m: OurAug({'size_h': 448, 'size_w': 448})
                                        for m in (0, 1)})
    image_root = Path(config['paths']['image_root']).resolve()
    results = []
    torch.cuda.reset_peak_memory_stats()
    for batch in batches:
        ids = batch['record_ids']
        labels = torch.tensor(batch['labels'], device='cuda')
        images = {0: [], 1: []}
        input_hashes = {}
        for rid in ids:
            sources = rid.split(',', 1)
            for modality in images:
                path = (image_root / sorted(sources[modality].split())[0]).resolve()
                assert path.is_relative_to(image_root)
                if str(path) not in input_hashes:
                    input_hashes[str(path)] = sha(path)
                image = BaseDataset.aug_img(data_helper, read_rgb_image(path), modality)
                images[modality].append(image[None])
        xs = {m: torch.from_numpy(np.stack(group)).float().contiguous().cuda()
              for m, group in images.items()}
        with torch.autocast('cuda', dtype=torch.bfloat16):
            result = model(xs)
        z = result[2][1].float()
        assert z.requires_grad and not result[0].requires_grad
        assert torch.isfinite(z).all()
        rank, pcv, wet = objective(z, labels, ids)
        ce = F.cross_entropy(z, labels)
        stats = {}
        for i, (name, loss) in enumerate({'rank': rank, 'CE': ce,
                                           'PCV_axis': pcv.mean(), 'wet_axis': wet.mean()}.items()):
            assert math.isfinite(float(loss.detach()))
            grads = torch.autograd.grad(loss, variables, allow_unused=True, retain_graph=i<3)
            vectors = []
            groups = {key: 0.0 for key in ('down', 'smsa', 'up')}
            for (param_name, _), grad in zip(named, grads):
                branch, group, _ = param_name.split('.', 2)
                if branch == '0':
                    assert grad is None, param_name
                    continue
                assert grad is not None and torch.isfinite(grad).all(), param_name
                flat = grad.detach().float().cpu().flatten()
                vectors.append(flat)
                groups[group] += float(flat.double().square().sum())
            assert all(v > 0 for v in groups.values())
            stats[name] = (torch.cat(vectors), {k: math.sqrt(v) for k, v in groups.items()})
        assert all(param.grad is None for param in model.parameters())
        rank_vec, ce_vec = (stats[k][0] for k in ('rank', 'CE'))
        axes = [stats[k][0] for k in ('PCV_axis', 'wet_axis')]
        results.append(dict(historical_step=batch['historical_step'], ids=ids,
                            pairs=pcv.numel()*wet.numel(), image_SHA256=input_hashes,
                            rank_loss=float(rank.detach()), CE_loss=float(ce.detach()),
                            rank=directional_metrics(rank_vec, ce_vec, *axes),
                            CE=directional_metrics(ce_vec, ce_vec, *axes),
                            rank_group_norms=stats['rank'][1], CE_group_norms=stats['CE'][1]))
        del xs, result, z, rank, ce, pcv, wet, stats, grads
    assert all(p.grad is None for p in model.parameters())
    assert all(not module.training for module in model.modules())
    after = state_hash(model.state_dict().items())
    assert before == after
    for relative, expected in runtime['source_SHA256'].items():
        check(ROOT / relative, expected)
    check(base, protocol['base_checkpoint_sha256'])
    check(adapter, protocol['adapter_sha256'])
    return dict(state='NATIVE_CUDA_BF16_GRADIENT_CHECK_PASSED',
                state_before=before, state_after=after, batches=results,
                optimizer_instances=0, parameter_updates=0, validation_access=0, test_access=0,
                gpu=torch.cuda.get_device_name(), cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                seconds=time.monotonic()-t0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('cached', 'native'))
    args = parser.parse_args()
    runtime, protocol, batches = fixed_cohort()
    if args.mode == 'cached':
        receipt = check_cached(batches)
    else:
        os.environ['EI_USE_SDPA'] = '1'
        receipt = native(runtime, protocol, batches)
    write(HERE / f'{args.mode}_receipt.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
