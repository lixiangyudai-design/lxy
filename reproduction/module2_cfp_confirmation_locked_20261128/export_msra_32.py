"""Export only the missing native frozen readouts for calibration97 dual-OCT records."""
from pathlib import Path
import json
import sys
import time
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPRO = HERE.parent
CHAIN = REPRO/'ei_correction_calibration_protocol_20261118'
PRIOR = REPRO/'ei_m3_calibration97_pair_build_20261123'
HELPERS = REPRO/'ei_dsmil_patch_interface_20261108'
for directory in (CHAIN,HELPERS):
    sys.path.insert(0,str(directory))
from run_chain import config, checkpoint, emit, read, seed, sha, state_hash


def write(name,obj):
    with (HERE/name).open('x',encoding='utf8') as stream:
        json.dump(obj,stream,indent=2,allow_nan=False)


def export():
    import numpy as np
    import torch
    from data import build_dataloader
    from data.dataset import read_rgb_image
    from integration_helpers import controlled_readout, frozen_forward
    from median_readout import CenteredMedianEvidence
    from nets import build_model
    from reproduction.smsa_patch_adapter import attach_smsa_adapters

    start = time.monotonic()
    prior_exports = PRIOR
    if not (prior_exports / 'precheck.json').is_file():
        prior_exports = PRIOR / 'server_results'
    before_fit = read(prior_exports/'precheck.json')
    complete = read(prior_exports/'backbone_completed.json')
    training = read(prior_exports/'training_completed.json')
    cp = checkpoint('EI')
    adapter = prior_exports/'msra_adapter_step0147.pt'
    assert sha(cp)==before_fit['sources']['EI']['checkpoint_sha256']
    assert sha(adapter)==training['adapter_checkpoint_SHA256']
    lock = read(CHAIN/'execution_lock.json')
    for source,digest in lock['source_SHA256'].items():
        assert sha(ROOT/source)==digest, source
    assert all(sha(HELPERS/name)==digest for name,digest in before_fit['helper_SHA256'].items())
    assert sha(REPRO/'smsa_patch_adapter.py')==before_fit['adapter_source_SHA256']
    assert sha(CHAIN/'split_execution.json')==before_fit['source_split_SHA256']

    seed()
    cfg = config('EI',read(CHAIN/'runtime_verified.json'))
    tp = cfg['training_params']
    tp['num_workers'] = 0
    base = build_model(tp['net'],tp,False,'mmc',0)
    base.load_model(str(cp))
    model = attach_smsa_adapters(base.model)
    adapter_state = torch.load(adapter,map_location='cpu',weights_only=True)
    missing,unexpected = model.load_state_dict(adapter_state,strict=False)
    assert not unexpected and all(not n.startswith('smsa_adapters.') for n in missing)
    assert set(adapter_state)=={n for n in model.state_dict() if n.startswith('smsa_adapters.')}
    model.cuda().eval().requires_grad_(False)
    before = state_hash(model)
    assert before==complete['frozen_export_SHA256']
    corrector = CenteredMedianEvidence().eval().cuda()

    from torch.utils.data import DataLoader, Subset

    pins = read(HERE / "remote_pins.json")
    assert sha(cp) == pins["checkpoint"] and sha(adapter) == pins["adapter"]
    assert before == pins["state"] and not hasattr(base, "opt")
    assert sha(HERE / "locked_protocol.json") == pins["protocol"]
    assert sha(HERE / "remote_expected.npz") == pins["expected"]
    assert read(CHAIN / "mapping.json") == dict(no_amd=0,dry_amd=1,pcv=2,wet_amd=3)
    assert sha(CHAIN / "collections/calibration97/anno.txt") == before_fit["split_SHA256"]["calibration97"]
    table = read(CHAIN / "split_execution.json")
    with np.load(HERE / "remote_expected.npz", allow_pickle=False) as f:
        ref = dict(f)
    assert ref["ids"].tolist() == table["calibration_ids"]
    assert not set(table["calibration_ids"]) & set(table["upstream_ids"] + table["development_ids"])
    loader = build_dataloader(cfg["paths"], tp, cfg["augmentation_params"], "calibration97", str(CHAIN / "mapping.json"), False)
    assert loader.batch_size == 8
    dataset = loader.dataset
    assert [r for r, _ in dataset.lst] == ref["ids"].tolist()
    root = Path(dataset.img_root).resolve()
    dual = np.flatnonzero(ref["counts"] == 2)
    assert len(dual) == 32
    computed = []
    with torch.inference_mode(), controlled_readout(model) as ctx:
        for batch in sorted(set(dual // 8)):
            first, end = int(batch * 8), min(int((batch + 1) * 8), len(dataset))
            indices = np.arange(first, end)
            idx = indices[ref["counts"][indices] == 2]
            loc = (idx - first).tolist()
            ids, xs, y = next(iter(DataLoader(Subset(dataset, indices.tolist()), batch_size=8)))
            assert list(ids) == ref["ids"][indices].tolist()
            assert y.tolist() == ref["labels"][indices].tolist()
            x = {m: v.float().contiguous().cuda() for m, v in xs.items()}
            anchor, cls0, prompt0 = frozen_forward(model, x, ctx)
            paths = [sorted(record.split(",")[1].split()) for record in ids]
            assert [len(ps) for ps in paths] == ref["counts"][indices].tolist()
            views = []
            for ps in paths:
                path = (root / ps[1 if len(ps) > 1 else 0]).resolve()
                assert path.is_relative_to(root / "oct")
                views.append(dataset.aug_img(read_rgb_image(path), 1)[None])
            view = torch.from_numpy(np.stack(views)).float().contiguous().cuda()
            assert view.stride() == x[1].stride()
            extra, cls1, p1 = frozen_forward(model,{0:x[0],1:view},ctx,anchor=x[1])
            assert torch.equal(cls0["0"],cls1["0"]) and torch.equal(anchor[2][0],extra[2][0])
            assert all(torch.equal(p1[k],v) for k,v in prompt0.items())
            pooled = cls0["1"].clone()
            for j in loc:
                pooled[j] = torch.stack([cls0["1"][j], cls1["1"][j]]).mean(0)
            mean, cls_mean, pm = frozen_forward(model, x, ctx, pooled=pooled)
            assert torch.equal(cls_mean["1"],pooled) and torch.equal(cls_mean["0"],cls0["0"])
            assert torch.equal(mean[2][0],anchor[2][0]) and all(torch.equal(pm[k],v) for k,v in prompt0.items())
            bags = [torch.stack([anchor[2][1][j],extra[2][1][j]]).float() for j in loc]
            flat = lambda t: t[loc].float().cpu().numpy()
            correct_oct = corrector(mean[2][1][loc], bags)
            reconstructed = (torch.stack((mean[2][0][loc].float(),correct_oct),dim=1)*mean[3][loc].unsqueeze(-1)).sum(1)
            assert torch.equal(mean[0][loc],reconstructed)
            off = ref["offsets"][idx]
            observations = {"first_view":flat(anchor[2][1]),"second_view":flat(extra[2][1]),
                            "cfp":flat(anchor[2][0]),"anchor":flat(anchor[0]),"mean":flat(mean[0])}
            exact = {"first_view":ref["slice_scores"][off],"second_view":ref["slice_scores"][off+1],
                     "cfp":ref["f"][idx],"mean":ref["base"][idx]}
            for k, prior in exact.items():
                assert np.array_equal(observations[k],prior), (k,int(batch),float(np.max(np.abs(observations[k]-prior))))
            assert np.array_equal(correct_oct.cpu().numpy(),ref["o"][idx])
            assert np.array_equal(flat(mean[3]),ref["g"][idx])
            computed.append(dict(indices=idx, ids=ref["ids"][idx], labels=ref["labels"][idx], **observations))
            print(json.dumps(dict(batch=int(batch), records=len(idx), exact_replay=True)),flush=True)
    output = {key:np.concatenate([batch[key] for batch in computed]) for key in computed[0]}
    assert np.array_equal(output["indices"],dual)
    assert all(np.isfinite(arr).all() for arr in output.values() if arr.dtype.kind=="f")
    assert state_hash(model)==before
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert all(not m.training for m in model.modules())
    assert sha(cp)==pins["checkpoint"] and sha(adapter)==pins["adapter"]
    dest = HERE / "msra_dual32_outputs.npz"
    with dest.open("xb") as f: np.savez_compressed(f,**output)
    write("completed.json",dict(state="COMPLETE",records=len(dual),output_SHA256=sha(dest),
        checkpoint_SHA256=sha(cp),adapter_SHA256=sha(adapter),frozen_state_SHA256=before,
        parity="per-view, CFP, pooled route, mean OCT scores and fused logits exact",test_read=False,
        training=False,updates=0,seconds=time.monotonic()-start))


if __name__ == "__main__":
    try:
        export()
    except Exception:
        write("failed.json",dict(traceback=traceback.format_exc(),test_read=False))
        raise
