"""Export the fixed EI scores on the 122 train-excluded records exactly once."""
from pathlib import Path
import os
os.environ.setdefault("EI_USE_SDPA","1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import copy
import json
import sys
import time

H = Path(__file__).resolve().parent
PREVIOUS = H.parent / "ei_fcanet_short_comparison_20261118"
sys.path.insert(0, str(PREVIOUS))
import run as ref

import numpy as np
import torch
from data import build_dataloader
from nets import build_model


def write(name, value):
    with (H / name).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def collect_bags_with_scores(model,loader,ids,x,ctx):
    """Same anchored stage1 / candidate ordering / contiguous layout as baseline."""
    from pathlib import Path
    import numpy as np
    from data.dataset import read_rgb_image
    base,c0,prompts=frozen_forward(model,x,ctx)
    paths=[sorted(rid.split(',')[1].split()) for rid in ids]
    assert all(paths)
    features=[[c0['1'][i].clone()] for i in range(len(ids))]
    logits=[[base[2][1][i].float().clone()] for i in range(len(ids))]
    for slot in range(1,max(map(len,paths))):
        views=[]
        for paths_i in paths:
            selected=paths_i[slot] if slot<len(paths_i) else paths_i[0]
            views.append(loader.dataset.aug_img(read_rgb_image(Path(loader.dataset.img_root)/selected),1)[None])
        view=torch.from_numpy(np.stack(views)).float().contiguous().to(x[1].device)
        assert view.stride()==x[1].stride()
        extra,cls,pr=frozen_forward(model,{0:x[0],1:view},ctx,anchor=x[1])
        assert torch.equal(extra[2][0],base[2][0]) and torch.equal(cls['0'],c0['0'])
        assert all(torch.equal(pr[k],v) for k,v in prompts.items())
        assert all(torch.equal(extra[1][m],base[1][m]) for m in [0,1])
        for i,p in enumerate(paths):
            if slot<len(p):
                features[i].append(cls['1'][i].clone())
                logits[i].append(extra[2][1][i].float().clone())
    # Clone outside inference mode, giving ordinary tensors for later autograd.
    bags=[torch.stack(items).detach().clone() for items in features]
    mean=torch.stack([bag.mean(0) for bag in bags])
    result,cls,pr=frozen_forward(model,x,ctx,pooled=mean)
    assert torch.equal(cls['1'],mean) and torch.equal(cls['0'],c0['0'])
    assert torch.equal(result[2][0],base[2][0])
    assert all(torch.equal(pr[k],v) for k,v in prompts.items())
    return base,result,bags,paths,[torch.stack(v) for v in logits]



def main():
    start = time.monotonic()
    protocol = ref.read(H / "original_protocol.json")
    assert ref.sha(H/"fixed_holdout122_scores.npz") == "44a408a542c1769358d13605d6c93e5432c1dc09c2361a789b8beb54b038cdb3"
    with np.load(H/"fixed_holdout122_scores.npz",allow_pickle=False) as f:
        original=dict(f)
    lock = ref.read(ref.S / "execution_lock.json")
    split_path = ref.S / "split_execution.json"
    anno_path = ref.S / "collections/development122/anno.txt"
    cp = ref.checkpoint("EI")
    helper = ref.ROOT / "reproduction/ei_dsmil_patch_interface_20261108/integration_helpers.py"
    sources = {
        split_path: protocol["split_SHA256"],
        anno_path: protocol["holdout_annotation_SHA256"],
        cp: protocol["checkpoint_SHA256"],
        ref.ROOT / "nets/ei_fusion.py": lock["source_SHA256"]["nets/ei_fusion.py"],
        ref.ROOT / "data/dataset.py": lock["source_SHA256"]["data/dataset.py"],
    }
    assert all(ref.sha(path) == digest for path, digest in sources.items())
    sources[helper] = "2b21f49fa0670651bbb3819921ce2e1a0123b6010cb2ab0a8f4f1ccff68daeae"
    assert ref.sha(helper) == sources[helper]
    split = ref.read(split_path)
    ids = split["development_ids"]
    train_set = set(split["upstream_ids"])
    cal_set = set(split["calibration_ids"])
    assert len(ids) == len(set(ids)) == 122 and len(train_set) == 390 and len(cal_set) == 97
    assert not set(ids) & (train_set | cal_set | set(split["quarantine_ids"]))
    def paths(records):
        return {path for rid in records for part in rid.split(",") for path in part.split()}
    assert not paths(ids) & paths(train_set | cal_set | set(split["quarantine_ids"]))
    assert not paths(train_set) & paths(cal_set)
    chain = ref.read(ref.S / "chain_completed.json")
    chain_stages = {stage: ref.read(ref.S / f"stages/{stage}/completed.json") for stage in ("CFP", "OCT", "EI")}
    assert chain["state"] == "COMPLETE_STOPPED" and not chain["development"] and not chain["Test"]
    assert all(r["unique_seen"] == 390 and not r["development_seen"] and not r["calibration_seen"] and not r["Test"]
               for r in chain_stages.values())
    stage = chain_stages["EI"]
    assert stage["checkpoint_SHA256"] == protocol["checkpoint_SHA256"] and not stage["MSRA"]
    sys.path.insert(0, str(helper.parent))
    global frozen_forward
    from integration_helpers import controlled_readout, frozen_forward

    ref.seed()
    config = ref.config("EI", ref.read(ref.S / "runtime_verified.json"))
    tp = copy.deepcopy(config["training_params"])
    tp["num_workers"] = 0
    loader = build_dataloader(config["paths"], tp, config["augmentation_params"], "development122",
                              str(ref.S / "mapping.json"), False)
    assert len(loader.dataset) == 122 and [record for record, label in loader.dataset.lst] == ids
    model = build_model(tp["net"], tp, False, "mmc", 0).model
    model.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True), strict=True)
    model.cuda().eval().requires_grad_(False)
    state = ref.state_hash(model)
    assert state == stage["final_state_SHA256"]
    write("started.json", dict(N=122, protocol_SHA256=ref.sha(H / "protocol.json"), optimizer_steps=0, Test=False))
    rows = {key: [] for key in ("ids", "labels", "counts", "native_single", "EI_mean", "OCT_first",
                               "OCT_second_mean", "CFP_second", "route")}
    slice_paths, slice_scores, offsets = [], [], [0]
    done = 0
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), controlled_readout(model) as ctx:
        for rid, xs, y in loader:
            assert list(rid) == ids[done:done+len(rid)]
            xb = {key: value.float().contiguous().cuda() for key, value in xs.items()}
            assert xb[1].shape[1] == 1
            direct, first, bags, batch_paths, batch_scores = collect_bags_with_scores(model, loader, rid, xb, ctx)
            for paths,scores in zip(batch_paths,batch_scores):
                assert scores.shape == (len(paths),4) and torch.isfinite(scores).all()
                slice_paths.extend(paths); slice_scores.extend(scores.cpu().numpy()); offsets.append(len(slice_paths))
            assert torch.equal(direct[1][1], first[1][1])
            assert torch.equal(direct[2][0], first[2][0])
            for i, bag in enumerate(bags):
                assert len(bag) == len(rid[i].split(",")[1].split())
                if len(bag) == 1:
                    assert torch.equal(direct[0][i], first[0][i])
            if done == 0:
                plain, _, _ = frozen_forward(model, xb, ctx)
                assert all(torch.equal(plain[k], direct[k]) for k in (0, 3))
                assert torch.equal(plain[1][1], direct[1][1])
            rows["ids"].extend(rid)
            rows["labels"].extend(y.tolist())
            rows["counts"].extend(len(bag) for bag in bags)
            for name, value in (("native_single", direct[0]), ("EI_mean", first[0]),
                                ("OCT_first", direct[1][1]), ("OCT_second_mean", first[2][1]),
                                ("CFP_second", first[2][0]), ("route", first[3])):
                assert torch.isfinite(value).all()
                rows[name].extend(value.float().cpu().numpy())
            done += len(rid)
            if done % 32 == 0 or done == 122:
                ref.emit(dict(records=done, total=122, seconds=time.monotonic()-start))
    assert done == 122 and rows["ids"] == ids and np.bincount(rows["labels"], minlength=4).tolist() == [31, 4, 29, 58]
    assert ref.state_hash(model) == state
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert all(ref.sha(path) == digest for path, digest in sources.items())
    fresh={key:np.asarray(value) for key,value in rows.items()}
    assert set(fresh)==set(original)
    assert all(np.array_equal(fresh[k],original[k]) for k in original), {
        k:float(np.max(np.abs(fresh[k]-original[k]))) for k in original if fresh[k].dtype.kind=='f'}
    assert len(slice_paths)==194 and np.array_equal(np.diff(offsets),fresh["counts"])
    for i,k in enumerate(fresh["counts"]):
        if k==1:
            assert np.array_equal(slice_scores[offsets[i]],fresh["OCT_second_mean"][i])
    output = H / "holdout122_per_slice_logits.npz"
    with output.open("xb") as f:
        np.savez_compressed(f, ids=fresh["ids"], labels=fresh["labels"], counts=fresh["counts"], offsets=offsets, paths=slice_paths, per_image_scores=slice_scores)
    write("completion.json", dict(status="COMPLETE", N=122, optimizer_steps=0, calibration97_forward=False, Test=False,
        isolated_from_upstream_record_and_paths=True, patient_independence="unknown",
        protocol_SHA256=ref.sha(H/"protocol.json"), input_SHA256={str(k):v for k,v in sources.items()},
        output_SHA256=ref.sha(output), original_state_SHA256=state, all_original_holdout_arrays_bitwise_equal=True, slices=194, patch_features_exported=0, peak_GPU_bytes=torch.cuda.max_memory_allocated(),
        seconds=time.monotonic()-start))
    ref.emit(dict(status="COMPLETE", count=122))


if __name__ == "__main__":
    main()
