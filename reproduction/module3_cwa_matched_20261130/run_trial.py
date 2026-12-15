"""Run one matched CWA experiment on the official train and development sets."""
import csv
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time
import traceback

import numpy as np
import torch
from torch.nn import functional as F

from gate import GuidedGate, structural_guide

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPRO = HERE.parent
M1 = REPRO / 'msra_extra_oct_selector_formal_20261128'
sys.path[:0] = [str(M1), str(ROOT)]
import export_frozen as upstream
from cache_engine import ReplayEngine
from median_readout import CenteredMedianEvidence
from reproduction.demo_metric_audit_20261022.single_label_metrics import CLASS_NAMES, evaluate


def save(name, value):
    with (HERE / name).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)


def progress(stage, **fields):
    value = dict(stage=stage, **fields)
    pending = HERE / 'progress.pending'
    pending.write_text(json.dumps(value), encoding='utf-8')
    pending.replace(HERE / 'progress.json')
    print(json.dumps(value), flush=True)


def require_equal(value, expected, name):
    if not np.array_equal(value, expected):
        error = float(np.max(np.abs(value.astype(float) - expected.astype(float)))) if value.dtype.kind == 'f' and value.shape == expected.shape else None
        raise ValueError(f'{name} differs, shapes {value.shape} and {expected.shape}, maximum delta {error}')


def cpu(tensor):
    return tensor.detach().float().cpu().numpy()


def aggregate(oct_mean, per_view, cfp, route, counts):
    offsets = np.r_[0, np.cumsum(counts)]
    bags = [torch.from_numpy(per_view[a:b]) for a, b in zip(offsets[:-1], offsets[1:])]
    with torch.inference_mode():
        mean = torch.from_numpy(oct_mean)
        corrected = CenteredMedianEvidence()(mean, bags)
        used = torch.where(torch.from_numpy(counts == 3)[:, None], mean, corrected)
        return (torch.stack((torch.from_numpy(cfp), used), dim=1) * torch.from_numpy(route).unsqueeze(-1)).sum(1).numpy()


@torch.inference_mode()
def capture_mode(model, loader, ids, images, regions_required):
    guides = []
    engine = ReplayEngine(model, None)
    def guide_hook(module, args):
        guides.append(cpu(structural_guide(args[0])))
    hook = model.second_backbones['1'].backbone.patch_embed.register_forward_pre_hook(guide_hook)
    try:
        rows, paths, _ = engine.capture(loader, ids, images)
    finally:
        hook.remove()
        engine.close()
    assert len(guides) == len(rows) and all(guide.shape == (len(ids), 2, 32, 32) for guide in guides)
    first = rows[0]
    single = engine.pooled(first['clsF'], first['clsO'], first['normF'], first['normO'])['mean']
    pooled = torch.stack([torch.stack([rows[k]['clsO'][j] for k in range(len(path))]).mean(0)
                          for j, path in enumerate(paths)])
    output = engine.pooled(first['clsF'], pooled, first['normF'], first['normO'])
    counts = np.asarray([len(bag) for bag in paths], dtype=np.int64)
    flattened = [(j, k) for j, count in enumerate(counts) for k in range(count)]
    view = np.stack([cpu(rows[k]['scoreO'][j]) for j, k in flattened])
    tokens = np.stack([cpu(rows[k]['O'][j]) for j, k in flattened])
    guide = np.stack([guides[k][j] for j, k in flattened])
    region_grid = [upstream.regions(row['normO']).cpu().numpy() for row in rows] if regions_required else None
    regions = np.stack([region_grid[k][j] for j, k in flattened]) if regions_required else None
    assert tokens.shape == (int(counts.sum()), 1030, 768) and np.isfinite(guide).all()
    return dict(counts=counts, single=cpu(single), f=cpu(output['CFP']), g=cpu(output['route']),
                mean_oct=cpu(output['OCT']), slice_scores=view, tokens=tokens, guides=guide,
                cfp_cls=cpu(first['clsF']), regions=regions)


def cache_role(folder, role, model, loader, roster, states, coeff, reference=None):
    ids = [r for r, _ in roster]
    labels = np.asarray([CLASS_NAMES.index(y) for _, y in roster], dtype=np.int64)
    assert len(set(ids)) == len(ids)
    counts = np.asarray([len(record.split(',')[1].split()) for record in ids], dtype=np.int64)
    assert counts.min() > 0
    offsets = np.r_[0, np.cumsum(counts)]
    size = int(offsets[-1])
    minimum_space = size * (1030 * 768 + 2 * 32 * 32) * 4 + 512 * 1024 ** 2
    assert shutil.disk_usage(folder).free > minimum_space, (role, minimum_space)
    tokens = np.lib.format.open_memmap(folder / (role + '_tokens.npy'), mode='w+', dtype='float32',
                                      shape=(size, 1030, 768))
    guides = np.lib.format.open_memmap(folder / (role + '_guides.npy'), mode='w+', dtype='float32',
                                      shape=(size, 2, 32, 32))
    data = {'ids': np.asarray(ids), 'labels': labels, 'counts': counts, 'offsets': offsets}
    columns = ('single', 'f', 'g', 'mean_oct', 'cfp_cls', 'slice_scores', 'switched')
    lists = {key: [] for key in columns}
    start = 0
    for records, images, truth in loader:
        end = start + len(records)
        assert list(records) == ids[start:end] and truth.tolist() == labels[start:end].tolist()
        modes = []
        for mode in ('base', 'rank'):
            model.smsa_adapters.load_state_dict(states[mode], strict=True)
            out = capture_mode(model, loader, records, images, mode == 'base')
            require_equal(out['counts'], counts[start:end], role + ' per-record OCT count')
            if reference is not None:
                a, b = offsets[start], offsets[end]
                for k in ('single', 'f', 'g', 'mean_oct', 'slice_scores'):
                    ix = slice(a, b) if k == 'slice_scores' else slice(start, end)
                    require_equal(out[k], reference[f'{mode}_{k}'][ix], f'{mode} {k} on archived development')
                if mode == 'base':
                    require_equal(out['regions'], reference['base_regions'][a:b], 'base selector input')
            modes.append(out)
        base, rank = modes
        unit = counts[start:end]
        selected, _, switched, _ = upstream.select(coeff, base['single'], rank['single'], base['slice_scores'],
                                                    base['regions'], unit, np.r_[0, np.cumsum(unit)])
        if reference is not None:
            require_equal(switched, reference['m1_switched'][start:end], 'M1 switch mask')
            require_equal(selected, reference['m1_single'][start:end], 'M1 logits')
        lists['switched'].append(switched)
        for key in ('single', 'f', 'g', 'mean_oct', 'cfp_cls'):
            lists[key].append(np.where(switched[:, None], rank[key], base[key]))
        mask = np.repeat(switched, unit)
        a, b = offsets[start], offsets[end]
        lists['slice_scores'].append(np.where(mask[:, None], rank['slice_scores'], base['slice_scores']))
        for key, store in [('tokens', tokens), ('guides', guides)]:
            store[a:b] = np.where(mask[:, None, None] if key == 'tokens' else mask[:, None, None, None], rank[key], base[key])
        start = end
        if start % 32 == 0 or start == len(ids):
            progress('cache', role=role, rows=start, total=len(ids))
    assert start == len(ids)
    tokens.flush()
    guides.flush()
    data.update({key: np.concatenate(parts) for key, parts in lists.items()})
    data['final'] = aggregate(data['mean_oct'], data['slice_scores'], data['f'], data['g'], counts)
    model.smsa_adapters.load_state_dict(states['base'], strict=True)
    return data, tokens, guides


def evaluate_tail(model, gate, cache, indices, full):
    data, tokens, guides = cache
    counts = data['counts'][indices]
    n = int(counts.max())
    view_cls, view_scores = [], []
    oct_net = model.second_backbones['1']
    backbone = oct_net.backbone
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for slot in range(n):
            addresses = data['offsets'][indices] + np.where(counts > slot, slot, 0)
            z = torch.from_numpy(tokens[addresses]).cuda()
            s = torch.from_numpy(guides[addresses]).cuda()
            if gate is not None:
                z = gate(z, s)
            h = backbone.norm(backbone.blocks[-1](z))[:, 0]
            view_cls.append(h)
            if full:
                view_scores.append(oct_net.fc(h))
        pooled = torch.stack([torch.stack([view_cls[k][j] for k in range(count)]).mean(0)
                              for j, count in enumerate(counts)])
        oct_mean = oct_net.fc(pooled)
        if not full:
            return oct_mean
        cfp_cls = torch.from_numpy(data['cfp_cls'][indices]).cuda()
        route = model.route(torch.cat((cfp_cls, pooled), dim=1).detach()).softmax(1)
    per_view = torch.stack([view_scores[k][j] for j, count in enumerate(counts) for k in range(count)])
    m, v, g = cpu(oct_mean), cpu(per_view), cpu(route)
    return dict(mean_oct=m, slice_scores=v, g=g, final=aggregate(m, v, data['f'][indices], g, counts))


@torch.inference_mode()
def screen(model, gate, cache, batch_size, require_identity=False):
    data = cache[0]
    parts = []
    for start in range(0, len(data['ids']), batch_size):
        ix = np.arange(start, min(start + batch_size, len(data['ids'])))
        parts.append(evaluate_tail(model, gate, cache, ix, True))
    result = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    if require_identity:
        for name, value in result.items():
            require_equal(value, data[name], 'zero-state frozen tail ' + name)
    return result


def schedule(train, balanced, p):
    lookup = {rid: i for i, rid in enumerate(train['ids'])}
    assert set(lookup) == {r for r, _ in balanced}
    ids = []
    for rid, label in balanced:
        i = lookup[rid]
        assert CLASS_NAMES[train['labels'][i]] == label
        ids.append(i)
    assert len(set(np.bincount(train['labels'][ids], minlength=4))) == 1
    rng = torch.Generator().manual_seed(p['seed'])
    result = []
    while len(result) < p['updates_per_arm']:
        order = torch.randperm(len(ids), generator=rng).tolist()
        for start in range(0, len(order), p['batch_size']):
            result.append(np.asarray([ids[i] for i in order[start:start+p['batch_size']]], dtype=np.int64))
    return result[:p['updates_per_arm']]


def fit(model, gate, initial, cache, batches, p, name, writer, handle):
    gate.load_state_dict(initial)
    options = p['optimizer']
    opt = torch.optim.SGD(gate.parameters(), lr=options['lr'], momentum=options['momentum'], weight_decay=options['weight_decay'])
    observed = {'depthwise': False, 'project': False}
    begin = time.monotonic()
    for step, ix in enumerate(batches, 1):
        opt.zero_grad(set_to_none=True)
        logits = evaluate_tail(model, gate, cache, ix, False)
        y = torch.from_numpy(cache[0]['labels'][ix]).cuda()
        loss = F.cross_entropy(logits.float(), y)
        assert torch.isfinite(loss)
        loss.backward()
        gradients = []
        for group in observed:
            gradient = getattr(gate, group).weight.grad
            assert gradient is not None and torch.isfinite(gradient).all()
            norm = float(gradient.float().norm())
            observed[group] |= norm > 0
            gradients.append(norm)
        assert all(v.grad is None and not v.requires_grad for v in model.parameters())
        if step == 1:
            assert gradients[0] == 0 and gradients[1] > 0
        if step == 10:
            assert all(observed.values()), observed
        opt.step()
        assert all(torch.isfinite(q).all() for q in gate.parameters())
        writer.writerow((name, step, len(ix), float(loss.detach()), *gradients))
        if step == 1 or step % 25 == 0 or step == len(batches):
            handle.flush()
            progress('training', arm=name, step=step, total=len(batches), seconds=time.monotonic()-begin)
    gate.zero_grad(set_to_none=True)
    return dict(updates=len(batches), gradients_observed=observed, seconds=time.monotonic()-begin)


def table(name, rows):
    with (HERE / name).open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(results, dev):
    y = dev['labels']
    wins = {arm: v['final'].argmax(1) == y for arm, v in results.items()}
    base = wins['frozen_baseline']
    metrics, details = {}, []
    evals = {}
    for arm, values in results.items():
        result = evaluate(values['final'], y)['metrics']['softmax']
        evals[arm] = result
        ok = wins[arm]
        metrics[arm] = dict(arm=arm, N=len(y), correct=int(ok.sum()), repaired=int((ok & ~base).sum()),
                            harmed=int((~ok & base).sum()), **{key: result[key] for key in ('accuracy', 'Precision', 'Recall', 'F1', 'mAP', 'mAUC', 'mS2')})
        for c, label in enumerate(CLASS_NAMES):
            cls = y == c
            details.append(dict(arm=arm, class_name=label, support=int(cls.sum()),
                                repaired=int((cls & ok & ~base).sum()), harmed=int((cls & ~ok & base).sum()),
                                aligned_vs_shifted_repaired=int((cls & wins['aligned'] & ~wins['shifted']).sum()) if arm == 'aligned' else '',
                                aligned_vs_shifted_harmed=int((cls & ~wins['aligned'] & wins['shifted']).sum()) if arm == 'aligned' else '',
                                **{k: result[k][c] for k in ('recall', 'class_precision', 'class_F1', 'class_AP', 'class_AUC')},
                                **{f'pred_{name}': n for name, n in zip(CLASS_NAMES, result['confusion_matrix'][c])}))
    aligned, shifted, frozen = (metrics[k] for k in ('aligned', 'shifted', 'frozen_baseline'))
    r = evals['aligned']['recall']
    r0 = evals['frozen_baseline']['recall']
    checklist = dict(correctness=aligned['correct'] > max(shifted['correct'], frozen['correct']),
                     macro_f1=aligned['F1'] >= max(shifted['F1'], frozen['F1']),
                     map=aligned['mAP'] >= max(shifted['mAP'], frozen['mAP']),
                     dry_or_wet_gain=r[1] > r0[1] or r[3] > r0[3], pcv_wet_protected=r[2] >= r0[2] and r[3] >= r0[3])
    table('metrics.csv', list(metrics.values()))
    table('per_class.csv', details)
    payload = {f'{arm}_{k}': v for arm, values in results.items() for k, v in values.items()}
    np.savez_compressed(HERE / 'predictions.npz', ids=dev['ids'], labels=y, m1_switched=dev['switched'], **payload)
    return dict(comparisons=checklist, decision='PASS_DEVELOPMENT_SCREEN' if all(checklist.values()) else 'NO_GO')


def main():
    from data import build_dataloader
    from reproduce import seed_all
    from reproduction.msra_scale_condition_control_20261031.model_control import build_control

    begin = time.monotonic()
    p = upstream.read(HERE / 'protocol.json')
    plan = upstream.read(M1 / 'test_protocol.json', p['module1_protocol_SHA256'])
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported() and os.environ['EI_USE_SDPA'] == '1'
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_all(p['seed'])
    for name, value in plan['code_SHA256'].items():
        upstream.pin(ROOT / name, value)
    source = upstream.read(upstream.I / 'protocol.json')
    cfg = upstream.read(source['configuration'])
    ref = upstream.read(source['resume_reference'])
    upstream.pin(ref['base_checkpoint'], plan['base_checkpoint_SHA256'])
    base = upstream.pin(ref['current_adapter_reference']['path'], plan['adapter_SHA256'])
    rank = upstream.pin(REPRO / 'msra_oct_pairwise_matched_20261128_bf16/CE_SUPCON/endpoint147_adapter.pt', plan['rank_adapter_SHA256'])
    states = {}
    for name, path in [('base', base), ('rank', rank)]:
        d = torch.load(path, map_location='cpu', weights_only=True)
        assert d['base_checkpoint_sha256'] == plan['base_checkpoint_SHA256']
        states[name] = d['adapter_state']
    coeff_file = upstream.pin(M1 / 'coefficients.npz', plan['inputs_SHA256']['coefficients.npz'])
    with np.load(coeff_file, allow_pickle=False) as f:
        coeff = dict(f)
    archived_dev = upstream.pin(HERE / 'development_reference.npz', p['development_reference_SHA256'])
    with np.load(archived_dev, allow_pickle=False) as f:
        reference = {k: f[k] for k in f.files if not k.endswith('_maps')}

    annotations = Path(cfg['paths']['collection_root'])
    groups = [('mmc-amd_val', 'val'), ('mmc-amd_train', 'train')]
    dev_rows, train_rows = [upstream.annotation(annotations / folder / 'anno.txt', plan['annotation_SHA256'][key]) for folder, key in groups]
    assert len(dev_rows) == 79 and len(train_rows) == 610
    assert not upstream.pathset(dev_rows) & upstream.pathset(train_rows)
    balanced = upstream.annotation(annotations / 'mmc-amd_train_balance/anno.txt', p['train_balanced_annotation_SHA256'])
    assert upstream.read(cfg['paths']['mapping_path']) == dict(zip(CLASS_NAMES, range(4)))
    assert reference['ids'].tolist() == [r for r, _ in dev_rows]
    assert reference['labels'].tolist() == [CLASS_NAMES.index(y) for _, y in dev_rows]
    os.chdir(ROOT)
    tp = dict(cfg['training_params'], batch_size=p['batch_size'], num_workers=0)
    os.environ['DINOV2_B_CKPT'] = tp['dinov2_b_ckpt']
    proc = build_control('A_MSRA', tp['net'], tp, False, 'mmc', 0)
    assert not hasattr(proc, 'opt')
    model = proc.model.cuda().eval().requires_grad_(False)
    model.smsa_adapters.load_state_dict(states['base'], strict=True)
    frozen = upstream.state(model)
    assert frozen == source['original_model_state']
    loaders = [build_dataloader(cfg['paths'], tp, cfg['augmentation_params'], name,
                                cfg['paths']['mapping_path'], False) for name, _ in groups]
    torch.cuda.reset_peak_memory_stats()
    gates = {arm: GuidedGate(arm == 'shifted').cuda().eval() for arm in ('aligned', 'shifted')}
    initial = gates['aligned'].state_dict()
    initial = {key: value.detach().clone() for key, value in initial.items()}
    for gate in gates.values():
        assert sum(v.numel() for v in gate.parameters()) == p['parameters']
        gate.load_state_dict(initial)
    stages = {}
    with TemporaryDirectory(prefix='current_tokens_', dir=HERE) as directory:
        folder = Path(directory)
        dev = cache_role(folder, 'development79', model, loaders[0], dev_rows, states, coeff, reference)
        baseline = screen(model, None, dev, p['batch_size'], True)
        assert int((baseline['final'].argmax(1) == dev[0]['labels']).sum()) == 68
        for gate in gates.values():
            screen(model, gate, dev, p['batch_size'], True)
        assert upstream.state(model) == frozen
        save('zero_equivalence.json', dict(status='PASS', development_rows=79, baseline_correct=68,
                                           native_and_zero_cwa_max_abs_difference=0, updates=0))
        progress('baseline_verified', development_rows=79, correct=68)
        train = cache_role(folder, 'train610', model, loaders[1], train_rows, states, coeff)
        batches = schedule(train[0], balanced, p)
        results = {'frozen_baseline': baseline}
        with (HERE / 'training.csv').open('x', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(('arm', 'step', 'batch_size', 'OCT_CE', 'DW_gradient_norm', 'projection_gradient_norm'))
            for name, gate in gates.items():
                stages[name] = fit(model, gate, initial, train, batches, p, name, writer, handle)
                results[name] = screen(model, gate, dev, p['batch_size'])
                assert upstream.state(model) == frozen and all(not layer.training for layer in model.modules())
                assert any(not torch.equal(v, initial[k]) for k, v in gate.state_dict().items())
                torch.save(gate.state_dict(), HERE / f'{name}.pt')
        outcome = report(results, dev[0])
    assert all(upstream.sha(path) == digest for path, digest in upstream.READ.items())
    save('completed.json', dict(**outcome, stages=stages, frozen_state_SHA256=frozen, input_SHA256=upstream.READ,
                                current_M1_M2=True, formal_test_read=False, patient_independence='UNKNOWN',
                                seconds=time.monotonic()-begin, peak_allocated=torch.cuda.max_memory_allocated()))
    progress('completed', **outcome)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        save('failure.json', dict(traceback=traceback.format_exc()))
        raise
