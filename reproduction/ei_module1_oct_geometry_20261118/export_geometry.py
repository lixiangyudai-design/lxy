"""Run the frozen developer-set geometry comparison once with a fixed canvas."""
import hashlib
import json
import sys
import time
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "ei_fcanet_short_comparison_20261118"))
import run as ref

import numpy as np
import torch
from data import build_dataloader
from data.dataset import read_rgb_image
from nets import build_model
from letterbox import letterbox


def save(name, result):
    with (H / name).open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)


def forward_all(model, loader, helper, ids_expected, labels_expected, arm, cfp_hashes=None, reference=None):
    rows = {key: [] for key in ("ids", "labels", "counts", "single", "mean", "CFP_first",
                               "OCT_first", "CFP", "OCT_mean", "route")}
    marks = []
    with torch.inference_mode(), helper.controlled_readout(model) as ctx:
        for ids, xs, y in loader:
            start = len(rows["ids"])
            end = start + len(ids)
            assert list(ids) == ids_expected[start:end] and y.tolist() == labels_expected[start:end]
            pixels = xs[0].float().contiguous()
            digest = hashlib.sha256(pixels.numpy().tobytes()).hexdigest()
            if cfp_hashes is not None:
                assert cfp_hashes[len(marks)] == digest
            marks.append(digest)
            x = {k: v.float().contiguous().cuda() for k,v in xs.items()}
            primary, fused, bags, _, _ = helper.collect_bags(model, loader, ids, x, ctx)
            for i, bag in enumerate(bags):
                assert len(bag) == len(ids[i].split(",")[1].split())
                if len(bag) == 1:
                    assert torch.equal(primary[0][i], fused[0][i])
            rows["ids"].extend(ids)
            rows["labels"].extend(y.tolist())
            rows["counts"].extend(len(bag) for bag in bags)
            for key, score in (("single", primary[0]), ("mean", fused[0]), ("OCT_first", primary[1][1]),
                               ("CFP_first", primary[1][0]), ("OCT_mean", fused[2][1]),
                               ("CFP", fused[2][0]), ("route", fused[3])):
                assert torch.isfinite(score).all(), (key, arm)
                if reference is not None and key in reference:
                    ref.bitwise(score, reference[key][start:end], arm + " " + key)
                rows[key].extend(score.float().cpu().numpy())
            if end % 32 == 0 or end == len(ids_expected):
                ref.emit(dict(arm=arm, records=end))
    assert rows["ids"] == ids_expected and len(rows["ids"]) == 97
    return {key: np.asarray(v) for key,v in rows.items()}, marks


def main():
    start = time.monotonic()
    protocol = ref.read(H / "protocol.json")
    lock = ref.read(ref.S / "execution_lock.json")
    receipt = ref.read(ref.S / "calibration_export_completed.json")
    known = ref.S / "calibration97_outputs.npz"
    early_dir = H.parent / "ei_pre_int_evidence_20261118"
    early = early_dir / "first_stage_calibration97.npz"
    early_receipt = ref.read(early_dir / "completion.json")
    split_path = ref.S / "split_execution.json"
    checkpoint = ref.checkpoint("EI")
    paths = {
        known: receipt["outputs_SHA256"][known.name],
        early: early_receipt["output_SHA256"],
        checkpoint: receipt["checkpoint_SHA256"],
        split_path: "1e6627a769e72218dfdeab8d6cb46bc46937b92e1135c108f193fac7f4a80aaa",
    }
    for name in ("data/augmentation.py", "data/dataloader.py", "data/dataset.py",
                 "data/geometric_transformer.py", "nets/ei_fusion.py"):
        paths[ref.ROOT / name] = lock["source_SHA256"][name]
    assert all(ref.sha(path) == digest for path,digest in paths.items())
    split = ref.read(split_path)
    with np.load(known, allow_pickle=False) as f:
        old = dict(f)
    with np.load(early, allow_pickle=False) as f:
        old1 = dict(f)
    ids, labels = old["ids"].tolist(), old["labels"].tolist()
    assert ids == split["calibration_ids"] == old1["ids"].tolist() and labels == old1["labels"].tolist()
    assert not set(ids) & set(split["upstream_ids"] + split["development_ids"] + split["quarantine_ids"])
    ref.seed()
    cfg = ref.config("EI", ref.read(ref.S / "runtime_verified.json"))
    tp = cfg["training_params"]
    tp["num_workers"] = 0
    loader = build_dataloader(cfg["paths"], tp, cfg["augmentation_params"], "calibration97",
                              str(ref.S / "mapping.json"), False)
    assert [r for r,c in loader.dataset.lst] == ids
    model = build_model(tp["net"], tp, False, "mmc", 0).model
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.cuda().eval().requires_grad_(False)
    state = ref.state_hash(model)
    assert state == receipt["source_state_SHA256"] == early_receipt["checkpoint_state"]
    sys.path.insert(0, str(ref.ROOT / "reproduction/ei_dsmil_patch_interface_20261108"))
    import integration_helpers as helper

    save("started.json", dict(N=97, protocol_SHA256=ref.sha(H/"protocol.json"), Test=False))
    expected = {key: old[key] for key in ("single", "mean", "CFP", "OCT_mean", "route")}
    expected.update(CFP_first=old1["CFP_first"], OCT_first=old1["OCT_first"])
    direct, cfp_hashes = forward_all(model, loader, helper, ids, labels, "native", reference=expected)
    assert np.array_equal(direct["counts"], old["counts"])
    save("native_equivalence.json", dict(records=97, values_bitwise_equal=sorted(expected), max_difference=0))
    augment = loader.dataset.augs[1]
    assert augment.aug_cfg == {"size_h": 448, "size_w": 448}
    original_resize = augment.resize
    fill = protocol["fixed_fill_raw_RGB"]

    def alternative(image, size):
        return letterbox(image, size, original_resize, fill)

    # Use the instance so CFP and original source files remain untouched.
    augment.resize = alternative
    try:
        fitted, _ = forward_all(model, loader, helper, ids, labels, "letterbox", cfp_hashes=cfp_hashes,
                                 reference={"CFP_first": old1["CFP_first"]})
    finally:
        del augment.resize
    assert all(np.array_equal(direct[key], fitted[key]) for key in ("ids", "labels", "counts", "CFP_first"))
    native_sizes = []
    for record in ids:
        path = Path(loader.dataset.img_root) / sorted(record.split(",")[1].split())[0]
        h, w = read_rgb_image(path).shape[:2]
        native_sizes.append([w, h])
    assert ref.state_hash(model) == state and all(p.grad is None and not p.requires_grad for p in model.parameters())
    assert all(ref.sha(path) == digest for path,digest in paths.items())
    output = H / "geometry_calibration97_scores.npz"
    with output.open("xb") as f:
        np.savez_compressed(f, **{k:direct[k] for k in ("ids", "labels", "counts")}, first_native_size=native_sizes,
            **{arm+"_"+k: scores[k] for arm,scores in (("native",direct),("letterbox",fitted))
               for k in ("single","mean","CFP_first","OCT_first","CFP","OCT_mean","route")})
    save("completion.json", dict(status="COMPLETE", N=97, optimizer_steps=0, new_module=False,
        bitwise_native=True, CFP_pixels_bitwise=True, original_model_state_SHA256=state,
        input_SHA256={str(k):v for k,v in paths.items()}, output_SHA256=ref.sha(output),
        protocol_SHA256=ref.sha(H/"protocol.json"), development122=False, Test=False, seconds=time.monotonic()-start))
    ref.emit(dict(status="COMPLETE", N=97))


if __name__ == "__main__":
    main()
