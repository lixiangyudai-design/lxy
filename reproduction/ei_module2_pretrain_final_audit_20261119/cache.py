"""Build FP32 patches for the frozen EI on only the approved 390 + 97 records."""
import time
from pathlib import Path

import numpy as np
import torch

from common import (CHAIN, EARLY, OUT, STORE, aligned_bags, assert_frozen, audit_records,
                    load_frozen, loader, locked_config, read, reading, save, sha)
from trial import optimizer_audit


def archive_split(model, batches, name, expected_ids, total_images, image_root):
    baseline = None
    if name == "dev":
        with np.load(CHAIN / "calibration97_outputs.npz", allow_pickle=False) as file:
            baseline = dict(file)
        with np.load(EARLY / "first_stage_calibration97.npz", allow_pickle=False) as file:
            initial = dict(file)
        assert np.array_equal(initial["ids"], baseline["ids"])
        assert np.array_equal(initial["labels"], baseline["labels"])
        baseline["OCT_first"] = initial["OCT_first"]

    path = STORE / f"{name}_patches.npy"
    assert not path.exists()
    mem = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                   shape=(total_images,1024,768))
    rows, fields, cursor, replay = [], {}, 0, []
    replay_indices = (0, len(batches) // 2, len(batches) - 1)
    extra_encoding_ms = 0
    with torch.inference_mode():
        for j, (ids, xs, y) in enumerate(batches):
            start = len(rows)
            sl = slice(start,start+len(ids))
            assert list(ids) == expected_ids[sl]
            x = {k: v.float().contiguous().cuda() for k,v in xs.items()}
            direct, pooled, q, patches, valid, ms, _ = aligned_bags(model, batches, ids, x, "cuda")
            extra_encoding_ms += ms
            data = dict(cfp=q, **reading(direct, pooled))
            for k,v in data.items():
                assert torch.isfinite(v).all()
                fields.setdefault(k, []).extend(v.float().cpu().numpy())
            if baseline is not None:
                assert np.array_equal(y.numpy(), baseline["labels"][sl])
                for key, ref in (("fusion","mean"),("cfp_logits","CFP"),("oct_logits","OCT_mean"),
                                 ("route","route"),("first","OCT_first")):
                    assert np.array_equal(data[key].float().cpu().numpy(),baseline[ref][sl])
            offsets = []
            for i,rid in enumerate(ids):
                cfp, octs = (sorted(p.split()) for p in rid.split(","))
                k = len(octs)
                assert valid[i].tolist() == [True]*k + [False]*(patches.shape[1]-k)
                block = patches[i,:k].float().cpu().numpy()
                assert block.dtype == np.float32 and block.shape == (k,1024,768)
                mem[cursor:cursor+k] = block
                offsets.append((cursor,k))
                rows.append(dict(id=rid,label=int(y[i]),start=cursor,cfp_anchor=cfp[0],oct_anchor=octs[0],
                                 oct=octs, oct_sha256=[sha(image_root / rel) for rel in octs]))
                cursor += k
            if j in replay_indices:
                second = aligned_bags(model, batches, ids, x, "cuda")
                assert torch.equal(second[4],valid)
                for i,(offset,k) in enumerate(offsets):
                    assert np.array_equal(second[3][i,:k].float().cpu().numpy(),mem[offset:offset+k])
                replay.append(dict(batch_index=j, records=len(ids), slices=sum(k for _,k in offsets),
                                   max_abs_difference=0.0))
            if len(rows)%64 == 0:
                print(name,len(rows),"patch slices",cursor,flush=True)
    assert cursor == total_images and [r["id"] for r in rows] == expected_ids
    assert len({p for row in rows for p in row["oct"]}) == total_images
    mem.flush()
    del mem
    reopened = np.load(path,mmap_mode="r",allow_pickle=False)
    assert reopened.shape == (total_images,1024,768) and reopened.dtype == np.float32
    base_path=STORE/f"{name}_base.npz"
    with base_path.open("xb") as file:
        np.savez_compressed(file,ids=np.asarray(expected_ids),labels=np.asarray([r["label"] for r in rows]),
                            **{k:np.asarray(v) for k,v in fields.items()})
    map_path=OUT/f"records_{name}.json"
    save(map_path,rows)
    return dict(records=len(rows),slices=cursor,unique_paths=total_images,shape=list(reopened.shape),
                dtype=str(reopened.dtype), bytes=path.stat().st_size, cache_file=str(path.resolve()),
                feature_sha256=sha(path),baseline_fields_sha256=sha(base_path),record_map_sha256=sha(map_path),
                realtime_replays=replay, base_scores_equal_historical=baseline is not None,
                total_extra_aux_encoder_ms=extra_encoding_ms)


def main():
    start=time.monotonic()
    cfg,model,paths,before,state = load_frozen()
    lock=locked_config()
    OUT.mkdir()
    image_root=Path(cfg["paths"]["image_root"])
    data=audit_records(image_root)
    save(OUT/"data.json",data)
    split=read(CHAIN/"split_execution.json")
    specs=(("train","upstream_unique","upstream_ids",604),("dev","calibration97","calibration_ids",152))
    results={}
    for name, collection, key, n in specs:
        results[name]=archive_split(model,loader(cfg,collection),name,split[key],n,image_root)
    assert_frozen(model,paths,before,state)
    save(OUT/"cache_integrity.json",dict(status="CACHE_VERIFIED", checkpoint_sha256=lock["checkpoint_sha256"],
         config_sha256=sha(Path(__file__).with_name("模块二_训练配置.yaml")),original_state_sha256=state,
         split_sha256=sha(CHAIN/"split_execution.json"), patient_independence="UNKNOWN",
         preprocessing=dict(size=[448,448], augmentation=False, order="lexicographic_first", precision="CUDA_BF16 then normalized FP32"),
         cache=results, modified_original_files=[], Test=False, development122_forward=False,
         seconds=time.monotonic()-start))
    optimizer_audit(model.second_backbones["0"].fc,lock,state)
    assert_frozen(model,paths,before,state)
    print("cache integrity and disposable optimizer audit passed",flush=True)


if __name__=="__main__":
    main()
