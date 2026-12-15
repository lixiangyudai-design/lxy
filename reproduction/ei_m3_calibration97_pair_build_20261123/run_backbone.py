"""Fixed 390-only MSRA fit and two frozen score exports."""
from pathlib import Path
import copy
import csv
import json
import os
import sys
import time
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHAIN = HERE.parent / 'ei_correction_calibration_protocol_20261118'
sys.path.insert(0, str(CHAIN))
from run_chain import config, checkpoint, emit, read, rows, seed, sha, state_hash


def write(name, obj):
    with (HERE / name).open('x', encoding='utf8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def main():
    import numpy as np
    import torch
    from data import build_dataloader
    from data.dataset import read_rgb_image
    from nets import build_model
    from nets.processor import ProcessorEI
    from reproduction.smsa_patch_adapter import attach_smsa_adapters

    helpers = ROOT / 'reproduction/ei_dsmil_patch_interface_20261108'
    sys.path.insert(0, str(helpers))
    from integration_helpers import controlled_readout, frozen_forward
    from median_readout import CenteredMedianEvidence

    started = time.monotonic()
    protocol = read(HERE / 'protocol.json')
    lock = read(CHAIN/'execution_lock.json')
    runtime = read(CHAIN/'runtime_verified.json')
    assert runtime['execution_lock_SHA256'] == sha(CHAIN/'execution_lock.json')
    for path,digest in lock['source_SHA256'].items():
        assert sha(ROOT/path) == digest, path
    for path,digest in lock['payload_SHA256'].items():
        if not path.startswith('collections/') or path in {
            'collections/upstream_balance/anno.txt', 'collections/upstream_unique/anno.txt',
            'collections/calibration97/anno.txt',
        }:
            assert sha(CHAIN/path) == digest, path
    split_path = CHAIN / 'split_execution.json'
    assert sha(split_path) == protocol['source_split_sha256']
    split = read(split_path)
    fit = set(split['upstream_ids'])
    calibration = set(split['calibration_ids'])
    excluded = set(split['development_ids'] + split['quarantine_ids'])
    assert len(fit) == 390 and len(calibration) == 97 and not (fit & calibration)
    assert not ((fit | calibration) & excluded)
    fit_anno = CHAIN / 'collections/upstream_unique/anno.txt'
    fit_hash = sha(fit_anno)
    original_sources = {}
    for stage, digest in protocol['stage_sha256'].items():
        receipt_path = CHAIN / f'stages/{stage}/completed.json'
        receipt = read(receipt_path)
        assert receipt['unique_seen'] == 390 and receipt['unique_train_ids_SHA256'] == fit_hash
        assert sha(checkpoint(stage)) == digest == receipt['checkpoint_SHA256']
        original_sources[stage] = dict(checkpoint=str(checkpoint(stage)), checkpoint_sha256=digest,
                                       receipt=str(receipt_path), receipt_sha256=sha(receipt_path))

    seed()
    cfg = config('EI', runtime)
    tp = copy.deepcopy(cfg['training_params'])
    loader = build_dataloader(cfg['paths'], tp, cfg['augmentation_params'], 'upstream_balance',
                              str(CHAIN / 'mapping.json'), True)
    assert len(loader) == 94 and len(loader.dataset) == 748
    assert {rid for rid, _ in loader.dataset.lst} == fit
    expected_counts = dict(upstream_unique=[99,12,92,187], calibration97=[25,3,22,47])
    mapping = read(CHAIN/'mapping.json')
    assert mapping == dict(no_amd=0,dry_amd=1,pcv=2,wet_amd=3)
    tables = {}
    for role, ids in [('upstream_unique', split['upstream_ids']), ('calibration97', split['calibration_ids'])]:
        anno = CHAIN / f'collections/{role}/anno.txt'
        table = rows(anno)
        assert [rid for rid, _ in table] == ids
        assert np.bincount([mapping[y] for _, y in table], minlength=4).tolist() == expected_counts[role]
        tables[role] = (table, sha(anno))

    base = build_model(tp['net'], tp, False, 'mmc', 0)
    base.load_model(str(checkpoint('EI')))
    base.model.requires_grad_(False)
    model = attach_smsa_adapters(base.model)
    class FrozenProcessor(ProcessorEI):
        def set_mode(self, mode):
            self.model.eval()
            self.model.smsa_adapters.train(mode == 'train')

    proc = FrozenProcessor(model, tp, True)
    proc.set_device([0])
    proc.set_mode('train')
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert sum(p.numel() for name, p in model.named_parameters() if name in trainable) == 198016
    assert all(p.requires_grad == name.startswith('smsa_adapters.') for name,p in model.named_parameters())
    for group in proc.opt.optim.param_groups:
        group['params'] = [p for p in group['params'] if p.requires_grad]
    frozen = set(model.state_dict()) - trainable
    frozen_before = state_hash(model, lambda n: n in frozen)
    assert frozen_before == read(CHAIN/'stages/EI/completed.json')['final_state_SHA256']
    initial_adapter = state_hash(model, lambda n: n in trainable)
    assert proc.opt.lr_schedule is not None
    write('precheck.json', dict(sources=original_sources, source_split_SHA256=sha(split_path),
                               split_sizes={role:len(tab) for role,(tab,_) in tables.items()},
                               split_SHA256={role:h for role,(_,h) in tables.items()},
                               fit_balance_SHA256=sha(CHAIN/'collections/upstream_balance/anno.txt'),
                               helper_SHA256={name:sha(helpers/name) for name in ('integration_helpers.py','median_readout.py')},
                               adapter_source_SHA256=sha(ROOT/'reproduction/smsa_patch_adapter.py'),
                               frozen_initial_SHA256=frozen_before, adapter_initial_SHA256=initial_adapter,
                               optimizer=tp, budget=147, permitted_roles=list(tables)))
    emit(dict(stage='precheck', passed=True, seconds=time.monotonic()-started))
    original_backward = proc._backward
    def checked_backward(loss):
        assert torch.isfinite(loss).all(), 'Nonfinite loss before update'
        original_backward(loss)
        for name,p in model.named_parameters():
            if not p.requires_grad:
                assert p.grad is None, name
            else:
                assert p.grad is not None and torch.isfinite(p.grad).all(), name

    proc._backward = checked_backward
    torch.cuda.reset_peak_memory_stats()
    steps = 0
    seen = set()
    inner_nonzero = False
    with (HERE/'training_loss.csv').open('x', encoding='utf8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['step','epoch','loss','lr_before','gradient_norm','elapsed_seconds'])
        for epoch in (1, 2):
            for ids, xs, y in loader:
                assert set(ids) <= fit
                seen.update(ids)
                lr = proc.opt.get_lr()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    scores, loss = proc.fit(xs, y, [0])
                steps += 1
                assert torch.isfinite(loss).all() and torch.isfinite(scores).all()
                norms = {n:float(p.grad.float().norm()) for n,p in model.named_parameters() if p.requires_grad}
                assert sum(norms.values()) > 0
                inner_nonzero |= any(norm > 0 for n,norm in norms.items() if not n.endswith('up.weight'))
                assert steps < 20 or inner_nonzero
                assert all(not m.training for n,m in model.named_modules() if n and not n.startswith('smsa_adapters'))
                writer.writerow([steps,epoch,float(loss.detach()),lr,sum(v*v for v in norms.values())**.5,time.monotonic()-started])
                if steps in (1, 40, 80, 120, 147):
                    f.flush()
                    emit(dict(stage='MSRA', step=steps, cap=147, loss=float(loss.detach()), seconds=time.monotonic()-started))
                if steps == 147:
                    break
    assert steps == 147 and seen == fit
    assert state_hash(model, lambda n:n in frozen) == frozen_before
    final_adapter = state_hash(model, lambda n:n in trainable)
    assert final_adapter != initial_adapter
    adapter_file = HERE/'msra_adapter_step0147.pt'
    with adapter_file.open('xb') as f:
        torch.save({n: p.detach().cpu() for n,p in model.state_dict().items() if n.startswith('smsa_adapters.')}, f)
    write('training_completed.json', dict(step=steps, unique_train_seen=len(seen), frozen_before_SHA256=frozen_before,
          frozen_after_SHA256=state_hash(model,lambda n:n in frozen), adapter_after_SHA256=final_adapter,
          adapter_checkpoint_SHA256=sha(adapter_file), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
          seconds=time.monotonic()-started, selector_trained=False))
    model.zero_grad(set_to_none=True)
    model.eval().requires_grad_(False)
    corrector = CenteredMedianEvidence().cuda().eval()
    before = state_hash(model)
    export_files = {}
    for role, name in [('upstream_unique','fit390.npz'),('calibration97','calibration97.npz')]:
        tp['num_workers'] = 0
        loader = build_dataloader(cfg['paths'], tp, cfg['augmentation_params'], role, str(CHAIN/'mapping.json'), False)
        table, _ = tables[role]
        assert list(loader.dataset.lst) == table
        items = {key:[] for key in ('ids','labels','counts','f','o','g','cf','oc','base')}
        with torch.inference_mode(), controlled_readout(model) as ctx:
            for ids, xs, y in loader:
                x = {k:v.float().contiguous().cuda() for k,v in xs.items()}
                first, first_cls, prompts = frozen_forward(model,x,ctx)
                paths = [sorted(i.split(',')[1].split()) for i in ids]
                features = [[first_cls['1'][i].clone()] for i in range(len(ids))]
                logits = [[first[2][1][i].float().clone()] for i in range(len(ids))]
                for slot in range(1,max(map(len,paths))):
                    views = [loader.dataset.aug_img(read_rgb_image(
                        Path(loader.dataset.img_root)/(v[slot] if slot<len(v) else v[0])),1)[None] for v in paths]
                    view = torch.from_numpy(np.stack(views)).float().contiguous().cuda()
                    assert view.stride() == x[1].stride()
                    extra, cls, pr = frozen_forward(model,{0:x[0],1:view},ctx,anchor=x[1])
                    assert all(torch.equal(pr[k],prompts[k]) for k in pr)
                    assert torch.equal(cls['0'],first_cls['0']) and torch.equal(extra[2][0],first[2][0])
                    assert all(torch.equal(extra[1][k],first[1][k]) for k in (0,1))
                    for i,v in enumerate(paths):
                        if slot < len(v):
                            features[i].append(cls['1'][i].clone())
                            logits[i].append(extra[2][1][i].float().clone())
                pooled = torch.stack([torch.stack(v).mean(0) for v in features])
                mean, cls, pr = frozen_forward(model,x,ctx,pooled=pooled)
                assert torch.equal(cls['1'],pooled) and torch.equal(cls['0'],first_cls['0'])
                assert torch.equal(mean[2][0],first[2][0]) and all(torch.equal(pr[k],prompts[k]) for k in pr)
                corrected = corrector(mean[2][1],[torch.stack(v) for v in logits])
                scores = (torch.stack((mean[2][0].float(),corrected),1)*mean[3].unsqueeze(-1)).sum(1)
                for i,v in enumerate(paths):
                    if len(v) == 1:
                        assert torch.equal(mean[0][i],first[0][i])
                        assert torch.equal(corrected[i],mean[2][1][i].float())
                values = dict(f=mean[2][0],o=corrected,g=mean[3],cf=cls['0'],oc=pooled,base=scores)
                items['ids'].extend(ids)
                items['labels'].extend(y.tolist())
                items['counts'].extend(map(len,paths))
                for key,value in values.items():
                    items[key].extend(value.float().cpu().numpy())
                if len(items['ids']) % 80 == 0:
                    emit(dict(stage=role, records=len(items['ids']), seconds=time.monotonic()-started))
        output = {k:np.asarray(v) for k,v in items.items()}
        assert list(zip(output['ids'].tolist(),output['labels'].tolist())) == [(rid,mapping[y]) for rid,y in table]
        n = len(table)
        assert [output[k].shape for k in ('f','o','g','cf','oc','base')] == [(n,4),(n,4),(n,2),(n,768),(n,768),(n,4)]
        assert all(np.isfinite(v).all() for v in output.values() if v.dtype.kind == 'f')
        with (HERE/name).open('xb') as f:
            np.savez_compressed(f, **output)
        export_files[name] = sha(HERE/name)
        emit(dict(stage=role, records=n, complete=True, seconds=time.monotonic()-started))
    assert state_hash(model) == before
    assert all(not m.training for m in model.modules())
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    write('backbone_completed.json', dict(exports=export_files, frozen_export_SHA256=before, elapsed=time.monotonic()-started,
                                          excluded_subsets_evaluated=False, selector_trained=False))
    emit(dict(stage='COMPLETE', seconds=time.monotonic()-started))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        write('failure.json', dict(traceback=traceback.format_exc()))
        raise

