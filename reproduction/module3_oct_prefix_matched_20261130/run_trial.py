"""One matched block 10/12 OCT prefix experiment, sharing the verified CWA harness."""
import copy
import csv
import hashlib
import importlib.util
import json
import os
from contextlib import nullcontext
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import traceback

import numpy as np
import torch
from torch.nn import functional as F

from prefix import OCTPrefix

HERE = Path(__file__).resolve().parent


def shared_trial(plan):
    path = HERE.parent / 'module3_cwa_matched_20261130' / 'run_trial.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == plan['shared_runner_SHA256']
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location('verified_cwa_runner', path)
        trial = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(trial)
    finally:
        sys.path.remove(str(path.parent))
    trial.HERE = HERE
    trial.upstream.pin(path, plan['shared_runner_SHA256'])
    trial.upstream.pin(path.parent / 'gate.py', '659edc014ca1797eab8bd58a76e8aaf6d831e9a811537bedbd5f2df31cff026b')
    trial.upstream.pin(HERE / 'prefix.py', plan['prefix_SHA256'])
    trial.upstream.pin(Path(__file__).resolve())
    trial.upstream.pin(HERE / 'protocol.json')
    return trial


def setup(trial, plan):
    from data import build_dataloader
    from reproduction.msra_scale_condition_control_20261031.model_control import build_control
    from reproduce import seed_all

    u = trial.upstream
    locked = u.read(trial.M1 / 'test_protocol.json', plan['module1_protocol_SHA256'])
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported() and os.environ['EI_USE_SDPA'] == '1'
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_all(plan['seed'])
    for file, digest in locked['code_SHA256'].items():
        u.pin(trial.ROOT / file, digest)
    source = u.read(u.I / 'protocol.json')
    cfg = u.read(source['configuration'])
    ref = u.read(source['resume_reference'])
    u.pin(ref['base_checkpoint'], locked['base_checkpoint_SHA256'])
    paths = {'base': u.pin(ref['current_adapter_reference']['path'], locked['adapter_SHA256']),
             'rank': u.pin(trial.REPRO/'msra_oct_pairwise_matched_20261128_bf16/CE_SUPCON/endpoint147_adapter.pt',
                           locked['rank_adapter_SHA256'])}
    adapters = {}
    for name, path in paths.items():
        state = torch.load(path, map_location='cpu', weights_only=True)
        assert state['base_checkpoint_sha256'] == locked['base_checkpoint_SHA256']
        adapters[name] = state['adapter_state']
    coeff = u.pin(trial.M1 / 'coefficients.npz', locked['inputs_SHA256']['coefficients.npz'])
    with np.load(coeff, allow_pickle=False) as data:
        coeff = dict(data)
    path = u.pin(HERE / 'development_reference.npz', plan['development_reference_SHA256'])
    with np.load(path, allow_pickle=False) as data:
        reference = {k: data[k] for k in data.files if not k.endswith('_maps')}
    source_dir = Path(cfg['paths']['collection_root'])
    groups = ('mmc-amd_val', 'mmc-amd_train')
    dev, fit = [u.annotation(source_dir / group / 'anno.txt', locked['annotation_SHA256'][key])
                for group, key in zip(groups, ('val', 'train'))]
    assert len(dev) == 79 and len(fit) == 610 and not (u.pathset(dev) & u.pathset(fit))
    balanced = u.annotation(source_dir/'mmc-amd_train_balance/anno.txt', plan['train_balanced_annotation_SHA256'])
    assert u.read(cfg['paths']['mapping_path']) == dict(zip(trial.CLASS_NAMES, range(4)))
    assert reference['ids'].tolist() == [r for r, _ in dev]
    assert reference['labels'].tolist() == [trial.CLASS_NAMES.index(y) for _, y in dev]
    os.chdir(trial.ROOT)
    tp = dict(cfg['training_params'], batch_size=plan['batch_size'], num_workers=0)
    os.environ['DINOV2_B_CKPT'] = tp['dinov2_b_ckpt']
    proc = build_control('A_MSRA', tp['net'], tp, False, 'mmc', 0)
    assert not hasattr(proc, 'opt')
    model = proc.model.cuda().eval().requires_grad_(False)
    model.smsa_adapters.load_state_dict(adapters['base'], strict=True)
    assert len(model.second_backbones['1'].backbone.blocks) == 12
    frozen = u.state(model)
    assert frozen == source['original_model_state']
    loaders = [build_dataloader(cfg['paths'], tp, cfg['augmentation_params'], group,
                               cfg['paths']['mapping_path'], False) for group in groups]
    rank = copy.deepcopy(model.smsa_adapters['1']).eval().requires_grad_(False)
    rank.load_state_dict({k[2:]: v for k, v in adapters['rank'].items() if k.startswith('1.')}, strict=True)
    return model, rank, frozen, loaders, (dev, fit), balanced, adapters, coeff, reference


def capture_earlier(trial):
    capture = trial.capture_mode

    def run(model, loader, ids, images, regions_required):
        snapshots = []
        block = model.second_backbones['1'].backbone.blocks[9]
        def save_tokens(_, args):
            assert args[0].dtype == torch.float32 and args[0].shape == (len(ids), 1030, 768)
            snapshots.append(args[0].detach().cpu().numpy().copy())
        hook = block.register_forward_pre_hook(save_tokens)
        try:
            out = capture(model, loader, ids, images, regions_required)
        finally:
            hook.remove()
        assert len(snapshots) == int(out['counts'].max())
        out['tokens'] = np.stack([snapshots[k][j] for j, count in enumerate(out['counts']) for k in range(count)])
        return out
    trial.capture_mode = run


class Tail:
    def __init__(self, trial, model, rank):
        self.trial = trial
        self.model = model
        self.rank = rank

    def run(self, model, placement, cache, indices, full):
        assert model is self.model
        data, tokens, _ = cache
        counts = data['counts'][indices]
        use_rank = data['switched'][indices]
        rank_mask = torch.from_numpy(use_rank).cuda()[:, None, None] if use_rank.any() and not use_rank.all() else None
        oct_net = model.second_backbones['1']
        blocks = oct_net.backbone.blocks
        handle = nullcontext() if placement is None else blocks[placement[0] - 1].attn.register_forward_hook(placement[1].hook)
        view_cls, view_scores = [], []
        with handle, torch.autocast('cuda', dtype=torch.bfloat16):
            for slot in range(int(counts.max())):
                address = data['offsets'][indices] + np.where(counts > slot, slot, 0)
                z = torch.from_numpy(tokens[address]).cuda()
                z = blocks[10](blocks[9](z))
                patches = z[:, 5:1029]
                if rank_mask is not None:
                    patches = torch.where(rank_mask, self.rank(patches), model.smsa_adapters['1'](patches))
                elif use_rank.any():
                    patches = self.rank(patches)
                else:
                    patches = model.smsa_adapters['1'](patches)
                z = torch.cat((z[:, :5], patches, z[:, 1029:]), dim=1)
                h = oct_net.backbone.norm(blocks[11](z))[:, 0]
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
        mean, view, g = map(self.trial.cpu, (oct_mean, per_view, route))
        final = self.trial.aggregate(mean, view, data['f'][indices], g, counts)
        return dict(mean_oct=mean, slice_scores=view, g=g, final=final)


def fit(trial, model, rank, gate, block, cache, batches, plan, writer, handle):
    params = plan['optimizer']
    opt = torch.optim.SGD(gate.parameters(), lr=params['lr'], momentum=params['momentum'], weight_decay=params['weight_decay'])
    begin = time.monotonic()
    first_prefix_gradient = None
    for step, ix in enumerate(batches, 1):
        opt.zero_grad(set_to_none=True)
        logits = trial.evaluate_tail(model, (block, gate), cache, ix, False)
        labels = torch.from_numpy(cache[0]['labels'][ix]).cuda()
        loss = F.cross_entropy(logits.float(), labels)
        assert torch.isfinite(loss)
        loss.backward()
        gradients = (gate.prefix.grad, gate.gate.grad)
        assert all(g is not None and torch.isfinite(g).all() for g in gradients)
        prefix_norm, gate_norm = (float(g.float().norm()) for g in gradients)
        if step == 1:
            assert prefix_norm == 0 and gate_norm > 0
        elif prefix_norm > 0 and first_prefix_gradient is None:
            first_prefix_gradient = step
        if step == 10:
            assert first_prefix_gradient is not None, 'prefix gradients remain zero'
        assert all(p.grad is None and not p.requires_grad for layer in (model, rank) for p in layer.parameters())
        opt.step()
        assert all(torch.isfinite(p).all() for p in gate.parameters())
        writer.writerow((block, step, len(ix), float(loss.detach()), prefix_norm, gate_norm))
        if step == 1 or step % 25 == 0 or step == len(batches):
            handle.flush()
            trial.progress('training', arm=f'block{block}', step=step, total=len(batches), seconds=time.monotonic() - begin)
    gate.zero_grad(set_to_none=True)
    return dict(updates=len(batches), first_prefix_gradient=first_prefix_gradient, seconds=time.monotonic()-begin)


def report(trial, results, dev):
    labels = dev['labels']
    baseline = results['frozen_baseline']['final'].argmax(1) == labels
    all_metrics, totals, by_class = {}, [], []
    for arm, values in results.items():
        scores = values['final']
        m = trial.evaluate(scores, labels)['metrics']['softmax']
        ok = scores.argmax(1) == labels
        totals.append(dict(arm=arm, N=len(labels), correct=int(ok.sum()), repaired=int((ok & ~baseline).sum()),
                           harmed=int((~ok & baseline).sum()), **{k: m[k] for k in ('accuracy','Precision','Recall','F1','mAP','mAUC','mS2')}))
        all_metrics[arm] = m
        for c, cls in enumerate(trial.CLASS_NAMES):
            mask = labels == c
            by_class.append(dict(arm=arm, class_name=cls, support=int(mask.sum()),
                                 repaired=int((mask & ok & ~baseline).sum()), harmed=int((mask & ~ok & baseline).sum()),
                                 **{k: m[k][c] for k in ('recall','class_precision','class_F1','class_AP','class_AUC')},
                                 **{f'pred_{name}': v for name, v in zip(trial.CLASS_NAMES,m['confusion_matrix'][c])}))
    trial.table('metrics.csv', totals)
    trial.table('per_class.csv', by_class)
    payload = {f'{arm}_{k}': v for arm, values in results.items() for k, v in values.items()}
    np.savez_compressed(HERE/'predictions.npz', ids=dev['ids'], labels=labels, m1_switched=dev['switched'], **payload)
    early = all_metrics['block10']
    late = all_metrics['block12']
    base = all_metrics['frozen_baseline']
    r, r0 = early['recall'], base['recall']
    checks = dict(correctness=early['accuracy'] > max(base['accuracy'],late['accuracy']),
                  macro_f1=early['F1'] >= max(base['F1'],late['F1']), map=early['mAP'] >= max(base['mAP'],late['mAP']),
                  dry_or_wet_gain=r[1] > r0[1] or r[3] > r0[3], pcv_wet_protected=r[2] >= r0[2] and r[3] >= r0[3])
    return dict(comparisons=checks, decision='PASS_DEVELOPMENT_SCREEN' if all(checks.values()) else 'NO_GO')


def main():
    begin = time.monotonic()
    plan = json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    trial = shared_trial(plan)
    model, rank, frozen, loaders, rosters, balanced, adapters, coeff, reference = setup(trial, plan)
    capture_earlier(trial)
    trial.evaluate_tail = Tail(trial, model, rank).run
    rank_state = trial.upstream.state(rank)
    early, late = OCTPrefix().cuda().eval(), OCTPrefix().cuda().eval()
    late.load_state_dict(early.state_dict())
    gates = {10: early, 12: late}
    assert all(sum(p.numel() for p in g.parameters()) == plan['parameters'] for g in gates.values())
    torch.cuda.reset_peak_memory_stats()
    stages = {}
    with TemporaryDirectory(prefix='prefix_tokens_', dir=HERE) as folder:
        dev = trial.cache_role(Path(folder), 'development79', model, loaders[0], rosters[0], adapters, coeff, reference)
        baseline = trial.screen(model, None, dev, plan['batch_size'], True)
        assert int((baseline['final'].argmax(1) == dev[0]['labels']).sum()) == 68
        for block, gate in gates.items():
            trial.screen(model, (block, gate), dev, plan['batch_size'], True)
        assert trial.upstream.state(model) == frozen and trial.upstream.state(rank) == rank_state
        trial.save('zero_equivalence.json', dict(status='PASS', development_rows=79, baseline_correct=68,
                                                 native_and_zero_cwa_max_abs_difference=0, blocks=[10,12], updates=0))
        trial.progress('baseline_verified', development_rows=79, correct=68)
        train = trial.cache_role(Path(folder), 'train610', model, loaders[1], rosters[1], adapters, coeff)
        batches = trial.schedule(train[0], balanced, plan)
        results = {'frozen_baseline': baseline}
        with (HERE/'training.csv').open('x',encoding='utf-8',newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(('block','step','batch_size','OCT_CE','prefix_gradient_norm','gate_gradient_norm'))
            for block, gate in gates.items():
                key = f'block{block}'
                stages[key] = fit(trial, model, rank, gate, block, train, batches, plan, writer, handle)
                results[key] = trial.screen(model, (block, gate), dev, plan['batch_size'])
                assert trial.upstream.state(model) == frozen and trial.upstream.state(rank) == rank_state
                assert all(not module.training for layer in (model,rank) for module in layer.modules())
                torch.save(gate.state_dict(), HERE/f'{key}.pt')
        outcome = report(trial, results, dev[0])
    assert all(trial.upstream.sha(path) == digest for path, digest in trial.upstream.READ.items())
    trial.save('completed.json', dict(**outcome, stages=stages, frozen_state_SHA256=frozen, rank_state_SHA256=rank_state,
                                      input_SHA256=trial.upstream.READ, current_M1_M2=True, formal_test_read=False,
                                      patient_independence='UNKNOWN', seconds=time.monotonic()-begin,
                                      peak_allocated=torch.cuda.max_memory_allocated()))
    trial.progress('completed', **outcome)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        with (HERE/'failure.json').open('x',encoding='utf-8') as f:
            json.dump(dict(traceback=traceback.format_exc()), f)
        raise
