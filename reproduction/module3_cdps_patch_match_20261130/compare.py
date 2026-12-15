"""CDPS-inspired, record-balanced local evidence on aligned OCT caches."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PATCH_DIR = ROOT / "ei_dsmil_patch_interface_20261108"
MATRIX = ROOT / "ei_improved_three_module_factorial_20261130"
sys.path.insert(0, str(PATCH_DIR))
from median_readout import CenteredMedianEvidence
from single_label_metrics import CLASS_NAMES, evaluate

FILES = {
    "train_OCT_patches.npy": "830f4709a77bf67e88bc5e63ce8abfe10a1c4d6e4f5372058844a9ab1a1be4d2",
    "val_OCT_patches.npy": "bb0e5dd4aec7250c87b0ffdbe1329991efbb118ba0cd9a09cdd204bd87519512",
    "train_metadata.npz": "4c2ce701517c0a9dd8428f7fe29a79038667a628ebf2f414aab15fe75bfc7776",
    "val_metadata.npz": "ba37b659b57b159575019daba7eb21f7ad46ea426a13a3e928b043f07a504365",
}
METRICS = {"Accuracy": "accuracy", "Macro_Precision": "Precision", "Macro_Recall": "Recall",
           "Macro_F1": "F1", "mAP": "mAP", "mAUC": "mAUC", "mS2": "mS2"}
SEALS = {}


def pin(path, expected=None):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024**2), b""):
            h.update(chunk)
    assert expected is None or h.hexdigest() == expected, path
    SEALS[str(path)] = h.hexdigest()
    return path


def read_arrays(path):
    with np.load(path, allow_pickle=False) as stream:
        return dict(stream)


def units(x):
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    assert np.isfinite(x).all() and np.all(norm > 0)
    return x / norm


def build_banks(raw, meta, rng):
    support, provenance = [], []
    for c in (2, 3):
        chosen = np.sort(rng.choice(np.flatnonzero(meta["labels"] == c), 32, replace=False))
        group = []
        for i in chosen:
            lo, hi = meta["offsets"][i:i+2]
            take = rng.choice((hi-lo)*1024, 64, replace=False)
            group.append(units(raw[lo+take//1024, take%1024]))
        provenance.append(meta["ids"][chosen].tolist())
        support.append(np.stack(group))
    banks = {"random": [], "discriminative": []}
    for c in range(2):
        own, other = support[c], support[1-c]
        n, m, dim = own.shape
        vectors = own.reshape(n*m, dim)
        same = (vectors @ vectors.T).reshape(n*m, n, m).max(axis=2)
        same[np.arange(n*m), np.repeat(np.arange(n), m)] = 0
        different = (vectors @ other.reshape(n*m, dim).T).reshape(n*m, n, m).max(axis=2)
        utility = (same.sum(axis=1)/(n-1) - different.mean(axis=1)).reshape(n,m)
        chosen = np.argsort(-utility, axis=1, kind="stable")[:, :4]
        random_ids = np.stack([rng.choice(m, 4, replace=False) for _ in range(n)])
        for key, ids in [("random",random_ids),("discriminative",chosen)]:
            banks[key].append(own[np.arange(n)[:, None], ids].reshape(n*4, dim))
    return {key: np.stack(value) for key,value in banks.items()}, provenance


def local_block(raw, low, high, bank):
    flat = bank.reshape(-1, bank.shape[-1])
    per_oct = []
    for i in range(low, high):
        x = units(raw[i])
        adjacent = (x @ flat.T).reshape(len(x), 2, bank.shape[1]).max(axis=-1)
        per_oct.append(np.partition(adjacent, -4, axis=0)[-4:].mean(axis=0))
    return np.stack(per_oct).mean(axis=0)


def original_scores(dev):
    switches, counts, offsets = dev["m1_switched"], dev["counts"], dev["offsets"]
    perview = np.repeat(switches, counts)
    field = {}
    for k, mask in [("f", switches), ("mean_oct", switches), ("g", switches), ("slice_scores", perview)]:
        field[k] = np.where(mask[:,None], dev[f"rank_{k}"], dev[f"base_{k}"])
    p = torch.from_numpy
    with torch.inference_mode():
        corrected = CenteredMedianEvidence()(p(field["mean_oct"]),
                    [p(field["slice_scores"][a:z]) for a,z in zip(offsets[:-1],offsets[1:])]).numpy()
    aggregate = lambda oc: (np.stack((field["f"],oc),axis=1)*field["g"][:,:,None]).sum(1)
    previous = aggregate(corrected)
    result = aggregate(np.where((counts==3)[:,None],field["mean_oct"],corrected))
    protected = result.argmax(1) != previous.argmax(1)
    return result, protected


def save(name, rows):
    with (HERE/name).open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    begin = time.monotonic()
    pin(HERE/"protocol.json")
    pin(HERE/"compare.py")
    pin(PATCH_DIR/"median_readout.py", "bebb5ae8fa9ccfcf2823b5d58a8d6f4f1502b225a4157056ab744ae970e3157a")
    pin(HERE/"single_label_metrics.py",
        "8a6baefa2336f7f9cdc4b78c1660c428c7ebc598ae289d5882de61ca415fad37")
    paths = {name:pin(PATCH_DIR/name,digest) for name,digest in FILES.items()}
    train = read_arrays(paths["train_metadata.npz"])
    val = read_arrays(paths["val_metadata.npz"])
    dev = read_arrays(pin(MATRIX/"development79.npz", "7b9d8d75369f8b884ed4204d3a8d0be9248abe47623363418409c7121e6f7df7"))
    assert len(set(train["ids"])) == 610 and len(set(val["ids"])) == 79 and not set(train["ids"]) & set(val["ids"])
    for k in ("ids","labels","counts","offsets"):
        assert np.array_equal(val[k],dev[k]),k
    for k,q in [("CFP_logits","base_f"),("OCT_mean_logits","base_mean_oct"),("route","base_g"),
                ("native_per_view_OCT_logits","base_slice_scores")]:
        assert np.array_equal(val[k],dev[q]),k
    assert np.array_equal(np.diff(train["offsets"]),train["counts"])
    assert np.array_equal(np.diff(val["offsets"]),val["counts"])
    assert not set(train["OCT_paths"]) & set(val["OCT_paths"])
    raw_train = np.load(paths["train_OCT_patches.npy"],mmap_mode="r",allow_pickle=False)
    raw_val = np.load(paths["val_OCT_patches.npy"],mmap_mode="r",allow_pickle=False)
    assert raw_train.shape==(952,1024,768) and raw_val.shape==(134,1024,768)
    assert raw_train.dtype==raw_val.dtype==np.float32
    base, protected = original_scores(dev)
    y=dev["labels"]
    assert (base.argmax(1)==y).sum()==68 and protected.sum()==1
    base_summary = evaluate(base,y)["metrics"]["softmax"]
    np.testing.assert_allclose([base_summary["F1"], base_summary["mAP"]],
                               [0.8601186552406064, 0.9501978558122135], rtol=0, atol=1e-12)
    banks, references = build_banks(raw_train,train,np.random.default_rng(0))
    assert all(b.shape==(2,128,768) for b in banks.values())
    top = base.argsort(axis=1)[:,-2:]
    pair = np.all(np.sort(top,axis=1)==[2,3],axis=1)
    eligible = pair & ~dev["m1_switched"] & ~protected
    scores, outputs = {}, {"module2":base}
    for key, bank in banks.items():
        local = np.full((len(y),2),np.nan,dtype=float)
        z = base.copy()
        for i in np.flatnonzero(eligible):
            lo, hi = val["offsets"][i:i+2]
            local[i]=local_block(raw_val,lo,hi,bank)
            if local[i,0]!=local[i,1] and np.argmax(local[i])+2!=base[i].argmax():
                z[i,2:4]=base[i,2:4][::-1]
        assert np.array_equal(z[~eligible],base[~eligible])
        outputs[key]=z
        scores[key]=local
    rows, records, repairs = [], [], {}
    for key, z in outputs.items():
        met=evaluate(z,y)["metrics"]["softmax"]
        before,after=base.argmax(1),z.argmax(1)
        corrected = (before!=y)&(after==y)
        harmed = (before==y)&(after!=y)
        wet = corrected & (y==3)&(before==2)
        repairs[key]=set(np.flatnonzero(wet).tolist())
        rows.append(dict(variant=key,N=len(y),correct=int((after==y).sum()),eligible=int(eligible.sum()),
                        corrected=int(corrected.sum()),new_errors=int(harmed.sum()),wet_repaired=int(wet.sum()),
                        PCV_harmed=int((harmed&(y==2)).sum()),**{k:met[v] for k,v in METRICS.items()}))
    for i, rid in enumerate(dev["ids"]):
        records.append(dict(record_id=rid,truth=CLASS_NAMES[y[i]],m1_rank_path=bool(dev["m1_switched"][i]),
            m2_commit=bool(protected[i]),eligible=bool(eligible[i]),
            **{f"{k}_prediction":CLASS_NAMES[z[i].argmax()] for k,z in outputs.items()},
            **{f"{k}_{name}_similarity":float(z[i,j]) if eligible[i] else ""
               for k,z in scores.items() for j,name in enumerate(("pcv","wet_amd"))}))
    passes = bool(repairs["discriminative"]-repairs["random"] and rows[-1]["correct"]>rows[0]["correct"]
                  and all(rows[-1][k]>=rows[0][k] for k in ("Macro_F1","mAP")))
    save("metrics.csv",rows)
    save("predictions.csv",records)
    with (HERE/"receipt.json").open("x",encoding="utf-8") as f:
        json.dump(dict(key_signal_passed=passes,training_records=610,reference_records=references,
           no_model_forwards=True,training_updates=0,test_read=False,eligible=int(eligible.sum()),
           rank_rows_unchanged=int(dev["m1_switched"].sum()),m2_protected=int(protected.sum()),
           elapsed_seconds=time.monotonic()-begin,source_sha256=SEALS),f,ensure_ascii=False,indent=2)
    print(rows)


if __name__ == "__main__":
    main()
