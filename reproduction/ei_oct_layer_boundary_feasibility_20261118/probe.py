"""CPU feasibility screen for a frozen outer-retina boundary model."""

import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPLIT = ROOT / "reproduction/ei_correction_calibration_protocol_20261118/split_execution.json"
TRAIN = ROOT / "datasplit/mmc-amd_train_balance/anno.txt"
PUBLIC = HERE / "public_assets"
MODEL_NAME = "Dataset001_OCT-Layer-2d-TR.zip"
MODEL_SHA = "5e9f17ac67d8c8ce47a63e2ce2a934145f4455f61330fa685def430552d24f5a"
SPLIT_SHA = "1e6627a769e72218dfdeab8d6cb46bc46937b92e1135c108f193fac7f4a80aaa"
TRAIN_SHA = "76588ccbe0ed0bad5f26884b9e1649b36bea35b58913fa4034ccd71922d3c888"
CLASSES = ("no_amd", "dry_amd", "pcv", "wet_amd")
CONTROL = (170, 200, 230)
COUNT_PER_CLASS = 4


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)


def prepare_input(work):
    root = Path(os.environ["EI_OCT_BOUNDARY_INPUT_ROOT"]).resolve()
    assert sha(SPLIT) == SPLIT_SHA and sha(TRAIN) == TRAIN_SHA
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    fit = set(split["upstream_ids"])
    assert len(fit) == 390
    assert not fit.intersection(split["calibration_ids"] + split["development_ids"] +
                                split["quarantine_ids"])
    labels = {}
    for row in TRAIN.read_text(encoding="utf-8-sig").splitlines():
        record, label = row.split("\t")
        assert labels.setdefault(record, label) == label
    assert fit <= labels.keys()
    selected = []
    used = set()
    source_hashes = {str(TRAIN): sha(TRAIN), str(SPLIT): sha(SPLIT)}
    inputs = work / "png"
    inputs.mkdir()
    for label in CLASSES:
        ordered = sorted((record for record in fit if labels[record] == label),
                         key=lambda record: hashlib.sha256(record.encode("utf-8")).hexdigest())
        for record in ordered:
            source = (root / sorted(record.split(",")[1].split())[0]).resolve()
            assert source.is_relative_to(root / "oct") and source.suffix.lower() == ".jpg"
            digest = sha(source)
            if digest in used:
                continue
            key = f"local{len(selected) + 1:02d}"
            with Image.open(source) as raw:
                gray = raw.convert("L")
            gray.save(inputs / f"{key}_0000.png")
            ImageOps.mirror(gray).save(inputs / f"{key}flip_0000.png")
            source_hashes[str(source)] = digest
            used.add(digest)
            selected.append({"key": key, "class": label, "record": record,
                             "path": str(source), "sha256": digest,
                             "width": gray.width, "height": gray.height})
            if sum(item["class"] == label for item in selected) == COUNT_PER_CLASS:
                break
    assert len(selected) == COUNT_PER_CLASS * len(CLASSES)
    save_json(work / "input_manifest.json", {"source_hashes": source_hashes, "sample": selected})
    return selected


def extract_model(work):
    archive = PUBLIC / MODEL_NAME
    assert sha(archive) == MODEL_SHA
    model = work / "model"
    (model / "fold_0").mkdir(parents=True)
    with zipfile.ZipFile(archive) as bundle:
        checkpoints = [name for name in bundle.namelist()
                       if name.endswith("/fold_0/checkpoint_final.pth")]
        assert len(checkpoints) == 1
        prefix = checkpoints[0].removesuffix("fold_0/checkpoint_final.pth")
        for name in ("dataset.json", "plans.json", "fold_0/checkpoint_final.pth"):
            with bundle.open(prefix + name) as source, (model / name).open("xb") as target:
                shutil.copyfileobj(source, target)
    return model


def boundary(mask):
    assert mask.ndim == 2 and np.isin(mask, [0, 1]).all()
    h, w = mask.shape
    present = mask.any(axis=0)
    upper = mask.argmax(axis=0)
    lower = h - 1 - mask[::-1, :].argmax(axis=0)
    valid = present & (lower > upper) & (upper > 1) & (lower < h - 2)
    solid = valid & (mask.sum(axis=0) == lower - upper + 1)
    center = np.arange(w)[round(.10 * w):round(.90 * w)]
    return upper, lower, solid, center


def stats(mask, mirrored):
    h = mask.shape[0]
    top, bottom, valid, center = boundary(mask)
    mirrored_top, mirrored_bottom, mirrored_valid, _ = boundary(mirrored)
    shared = center[valid[center] & mirrored_valid[center]]
    shift = (np.maximum(abs(top[shared] - mirrored_top[shared]),
                        abs(bottom[shared] - mirrored_bottom[shared])) / h)
    p95 = float(np.quantile(shift, .95)) if len(shift) else None
    native_coverage = float(valid[center].mean())
    flip_coverage = float(mirrored_valid[center].mean())
    shared_coverage = len(shared) / len(center)
    return {"native_valid_column_fraction": native_coverage,
            "flip_valid_column_fraction": flip_coverage,
            "shared_valid_column_fraction": shared_coverage,
            "flip_boundary_shift_p95_over_image_height": p95,
            "engineering_pass": (shared_coverage >= .95 and p95 is not None and p95 <= .02)}


def overlay(input_file, mask):
    with Image.open(input_file) as original:
        canvas = original.convert("RGB")
    top, bottom, valid, _ = boundary(mask)
    draw = ImageDraw.Draw(canvas)
    for x in np.flatnonzero(valid):
        draw.point((int(x), int(top[x])), fill="#00e5ff")
        draw.point((int(x), int(bottom[x])), fill="#ffba30")
    return canvas


def main():
    start = time.monotonic()
    work = HERE / "run"
    work.mkdir()
    for option in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        os.environ[option] = str(work)
    os.environ["nnUNet_compile"] = "false"
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    torch.set_num_threads(min(6, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    sample = prepare_input(work)
    predictor = nnUNetPredictor(
        tile_step_size=.5, use_gaussian=True, use_mirroring=False,
        perform_everything_on_device=False, device=torch.device("cpu"),
        verbose=False, verbose_preprocessing=False, allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(str(extract_model(work)), (0,))
    assert predictor.dataset_json["labels"] == {"background": 0, "tissue": 1}
    reader = predictor.plans_manager.image_reader_writer_class()

    def predict(path):
        image, props = reader.read_images((str(path),))
        with torch.inference_mode():
            result = predictor.predict_single_npy_array(image, props, None, None, False)
        assert result.shape == image.shape[-3:] and np.isin(result, (0, 1)).all()
        return result[0]

    controls = []
    for number in CONTROL:
        key = f"10241-{number:03d}"
        image_path = PUBLIC / f"{key}_0000.png"
        label_path = PUBLIC / f"{key}.png"
        prediction = predict(image_path).astype(bool)
        with Image.open(label_path) as label:
            truth = np.asarray(label) != 0
        assert truth.shape == prediction.shape and np.any(truth)
        dice = float(2 * np.count_nonzero(prediction & truth) /
                     (np.count_nonzero(prediction) + np.count_nonzero(truth)))
        controls.append({"example": key, "dice": dice, "label_sha256": sha(label_path),
                         "image_sha256": sha(image_path), "passes": dice >= .90})
        print(key, dice, flush=True)
    save_json(work / "control.json", controls)
    if not all(control["passes"] for control in controls):
        save_json(work / "completion.json", {"status": "PUBLIC_CONTROL_FAILED",
                                             "seconds": time.monotonic() - start})
        return

    gallery = Image.new("RGB", (1280, 1040), "#17212b")
    titles = ImageDraw.Draw(gallery)
    masks = work / "masks"
    masks.mkdir()
    rows = []
    for index, item in enumerate(sample):
        key = item["key"]
        image_path = work / "png" / f"{key}_0000.png"
        prediction = predict(image_path)
        flipped_back = predict(work / "png" / f"{key}flip_0000.png")[:, ::-1]
        Image.fromarray(prediction.astype(np.uint8) * 255).save(masks / f"{key}.png")
        Image.fromarray(flipped_back.astype(np.uint8) * 255).save(masks / f"{key}_flip_back.png")
        row = dict(item, **stats(prediction, flipped_back))
        rows.append(row)
        image = overlay(image_path, prediction)
        image.thumbnail((312, 225), Image.Resampling.LANCZOS)
        x, y = (index % 4) * 320 + 4, (index // 4) * 260 + 4
        gallery.paste(image, (x, y + 16))
        titles.text((x, y), f"{key} {item['width']}x{item['height']}", fill="white")
        print(key, row["engineering_pass"], flush=True)
    with (work / "boundary_qc.csv").open("x", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    gallery.save(work / "boundary_overlays.png")
    save_json(work / "completion.json", {"status": "COMPLETE", "device": "cpu",
                                          "torch_version": torch.__version__,
                                          "columns_checked": "central 80 percent",
                                          "local_records": len(rows),
                                          "engineering_pass": sum(row["engineering_pass"] for row in rows),
                                          "seconds": time.monotonic() - start})


if __name__ == "__main__":
    main()
