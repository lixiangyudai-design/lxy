"""Frozen same-window detail comparison on the existing 97-record MMC-AMD split."""
import csv
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
ROOT = HERE.parents[1]
CHAIN = REPRO / "ei_correction_calibration_protocol_20261118"
EARLY = REPRO / "ei_pre_int_evidence_20261118"
HELPERS = REPRO / "ei_dsmil_patch_interface_20261108"
READOUT = REPRO / "ei_oct_cross_layer_cls_20261119"
SIZE = 448


def detail_windows(image, original_resize):
    h, w = image.shape[:2]
    side = min(SIZE, h, w)
    y, x = (h - side) // 2, (w - side) // 2
    view = np.s_[y:y + side, x:x + side]
    small = original_resize(image, (SIZE, SIZE)) if (h, w) != (SIZE, SIZE) else image
    degraded = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR) if (h, w) != (SIZE, SIZE) else small
    return degraded[view], image[view]


def main():
    sys.path[:0] = [str(ROOT), str(CHAIN), str(HELPERS), str(READOUT)]
    from run_chain import config, checkpoint, read, seed, sha, state_hash
    import torch
    from data import build_dataloader
    from data.dataset import read_rgb_image
    from nets import build_model
    from integration_helpers import collect_bags, controlled_readout, frozen_forward
    from compare import NAMES, metrics, probabilities, save_csv

    start = time.monotonic()
    # Output exists only in this task's new directory.
    output = HERE / "cuda_run"
    output.mkdir()

    old_path = CHAIN / "calibration97_outputs.npz"
    early_path = EARLY / "first_stage_calibration97.npz"
    src_state = "95796dd7addd00bc0148238f8a2e29d8a6c160f056a607decc4f9881854ea52d"
    cp = checkpoint("EI")
    lock = read(CHAIN / "execution_lock.json")
    source = {
        old_path: "c32bfe39b8f37177ae8adf8c2bd635ff13993501a611d6605005edd28e4aff2e",
        early_path: "e1db26333ed650b79e644c3bfb4a48d56f9654727d0b2a1ee62b8d4e0e869add",
        cp: "6d2c61ceaeadece3743fc4fd97eca78b909cb30c93878d438bf26fff7d213bee",
        CHAIN / "split_execution.json": "1e6627a769e72218dfdeab8d6cb46bc46937b92e1135c108f193fac7f4a80aaa",
        HELPERS / "integration_helpers.py": "2b21f49fa0670651bbb3819921ce2e1a0123b6010cb2ab0a8f4f1ccff68daeae",
    }
    source.update({ROOT / name: digest for name, digest in lock["source_SHA256"].items()})
    for name in ("EI", "OCT", "CFP"):
        source[CHAIN / f"configs/{name}.json"] = lock["payload_SHA256"][f"configs/{name}.json"]
    assert all(sha(path) == digest for path, digest in source.items())
    with np.load(old_path, allow_pickle=False) as file:
        old = dict(file)
    with np.load(early_path, allow_pickle=False) as file:
        early = dict(file)
    split = read(CHAIN / "split_execution.json")
    assert old["ids"].tolist() == early["ids"].tolist() == split["calibration_ids"]
    assert np.array_equal(old["labels"], early["labels"])
    assert not set(old["ids"]) & set(split["upstream_ids"] + split["development_ids"] + split["quarantine_ids"])
    seed()
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    cfg = config("EI", read(CHAIN / "runtime_verified.json"))
    tp = cfg["training_params"]
    tp["num_workers"] = 0
    loader = build_dataloader(cfg["paths"], tp, cfg["augmentation_params"], "calibration97",
                              str(CHAIN / "mapping.json"), False)
    assert [row[0] for row in loader.dataset.lst] == old["ids"].tolist()
    model = build_model(tp["net"], tp, False, "mmc", 0).model
    model.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True), strict=True)
    model.cuda().eval().requires_grad_(False)
    assert state_hash(model) == src_state
    aug = loader.dataset.augs[1]
    assert aug.aug_cfg == {"size_h": SIZE, "size_w": SIZE}
    arrays = {"ids": old["ids"], "labels": old["labels"], "OCT_first": early["OCT_first"]}
    output_parts = {key: [] for key in ("BASE", "LOW_DETAIL", "NATIVE_DETAIL", "OCT_LOW_DETAIL", "OCT_NATIVE_DETAIL")}
    input_parts = []
    done = 0
    with torch.inference_mode(), controlled_readout(model) as ctx:
        for ids, data, labels in loader:
            rows = slice(done, done + len(ids))
            x = {key: value.float().contiguous().cuda() for key, value in data.items()}
            direct, pooled, full_bags, c0, prompts = collect_bags(model, loader, ids, x, ctx)
            assert list(ids) == old["ids"][rows].tolist()
            assert labels.tolist() == old["labels"][rows].tolist()
            assert [len(bag) for bag in full_bags] == old["counts"][rows].tolist()
            for current, expected in ((direct[0], old["single"]), (pooled[0], old["mean"]),
                                      (pooled[2][0], old["CFP"]), (pooled[2][1], old["OCT_mean"]),
                                      (pooled[3], old["route"]), (direct[1][1], early["OCT_first"])):
                assert np.array_equal(current.float().cpu().numpy(), expected[rows])
            whole = torch.stack([bag.mean(0) for bag in full_bags])
            head = model.second_backbones["1"].fc
            # Apply the identical native classification and blend operations.
            with torch.autocast("cuda", dtype=torch.bfloat16):
                check = head(whole)
            assert torch.equal(check, pooled[2][1])
            def combine(oct_scores):
                return (torch.stack([pooled[2][0], oct_scores], 1) * pooled[3].unsqueeze(-1)).sum(1)
            assert torch.equal(combine(check), pooled[0])
            output_parts["BASE"].extend(pooled[0].float().cpu().numpy())
            paths = [sorted(rid.split(",")[1].split()) for rid in ids]
            local_arrays = []
            for i, group in enumerate(paths):
                scan_views = []
                for rel in group:
                    img = read_rgb_image(Path(loader.dataset.img_root) / rel)
                    a, b = detail_windows(img, aug.resize)
                    valid = float(np.abs(a.astype(np.float32) - b).mean())
                    input_parts.append(dict(record_id=ids[i], OCT=rel, width=img.shape[1],
                                            height=img.shape[0], crop_size=a.shape[0],
                                            mean_absolute_pixel_difference=valid))
                    scan_views.append([loader.dataset.aug_img(view, 1)[None] for view in (a, b)])
                local_arrays.append(scan_views)
            for arm, index in (("LOW_DETAIL", 0), ("NATIVE_DETAIL", 1)):
                features = [[] for _ in ids]
                for slot in range(max(map(len, paths))):
                    views = np.stack([r[slot if slot < len(r) else 0][index] for r in local_arrays])
                    v = torch.from_numpy(views).float().contiguous().cuda()
                    assert v.stride() == x[1].stride()
                    result, cls, pr = frozen_forward(model, {0: x[0], 1: v}, ctx, anchor=x[1])
                    assert all(torch.equal(pr[k], p) for k, p in prompts.items())
                    assert torch.equal(cls["0"], c0["0"]) and torch.equal(result[1][1], direct[1][1])
                    for i, images in enumerate(paths):
                        if slot < len(images):
                            features[i].append(cls["1"][i].clone())
                mean_local = torch.stack([torch.stack(bag).mean(0) for bag in features])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    new_oct = head((whole + mean_local) * .5)
                final = combine(new_oct).float().cpu().numpy()
                assert np.isfinite(final).all()
                output_parts[arm].extend(final)
                output_parts["OCT_" + arm].extend(new_oct.float().cpu().numpy())
            done += len(ids)
            if done % 32 == 0 or done == 97:
                print(f"{done}/97", flush=True)
    assert done == 97 and state_hash(model) == src_state
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert not any(m.training for m in model.modules())
    assert all(sha(path) == digest for path, digest in source.items())
    arrays.update({key: np.asarray(value) for key, value in output_parts.items()})
    with (output / "scores.npz").open("xb") as file:
        np.savez_compressed(file, **arrays)
    y = arrays["labels"]
    probs = {arm: probabilities({"EI_mean": arrays[arm], "OCT_first": arrays["OCT_first"]})
             for arm in ("BASE", "LOW_DETAIL", "NATIVE_DETAIL")}
    pred = {arm: p.argmax(1) for arm, p in probs.items()}
    totals, class_rows, cases = [], [], []
    for arm, p in probs.items():
        totals_row, classes = metrics(p, y, pred["BASE"])
        totals.append(dict(arm=arm, **totals_row))
        class_rows.extend(dict(arm=arm, **row) for row in classes)
    for i, rid in enumerate(arrays["ids"]):
        row = dict(record_id=rid, truth=NAMES[y[i]], K=int(old["counts"][i]))
        for arm, p in probs.items():
            row[arm + "_prediction"] = NAMES[pred[arm][i]]
            row[arm + "_probabilities"] = json.dumps(p[i].tolist())
        cases.append(row)
    save_csv(output / "metrics.csv", totals)
    save_csv(output / "class_metrics.csv", class_rows)
    save_csv(output / "per_record.csv", cases)
    save_csv(output / "window_audit.csv", input_parts)
    with (output / "completion.json").open("x", encoding="utf-8") as file:
        json.dump(dict(status="COMPLETE", N=done, original_fields_bitwise=True,
                       frozen_state_verified=True, optimizer_updates=0, Test=False, external=False,
                       development122=False, seconds=time.monotonic() - start,
                       score_SHA256=sha(output / "scores.npz")), file, indent=2)


if __name__ == "__main__":
    main()
