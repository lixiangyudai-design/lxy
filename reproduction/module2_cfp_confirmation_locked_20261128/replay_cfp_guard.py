import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CHAIN = ROOT / "ei_correction_calibration_protocol_20261118"
EXPORT = CHAIN / "verified_download"
DESIGN = ROOT / "module2_oct_brightness_stability_20261128"
MSRA = ROOT / "ei_m3_calibration97_pair_build_20261123" / "server_results"
SPATIAL = ROOT / "ei_m3_spatial_evidence_matched_20261123" / "server_results"
PCV, WET = 2, 3


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def score(y, pred, anchor, mean):
    return dict(
        correct=int((y == pred).sum()),
        corrected_from_anchor=int(((y != anchor) & (y == pred)).sum()),
        added_errors_from_anchor=int(((y == anchor) & (y != pred)).sum()),
        blocked_mean_errors=int(((y == anchor) & (y != mean) & (y == pred)).sum()),
        lost_mean_corrections=int(((y != anchor) & (y == mean) & (y != pred)).sum()),
        changed_from_anchor=int((anchor != pred).sum()),
        PCV_to_wet=int(((y == PCV) & (pred == WET)).sum()),
        wet_to_PCV=int(((y == WET) & (pred == PCV)).sum()),
        true_PCV=int((y == PCV).sum()), true_wet=int((y == WET).sum()),
    )


def image_paths(ids):
    return {path for rid in ids for modality in rid.split(",") for path in modality.split()}


def main():
    protocol = read(HERE / "locked_protocol.json")
    assert digest(HERE / "locked_protocol.json") == "8dcb448a0aa325eeffd8f7e12c6569eb7a69fb42dd5c801ab4b67707f36850ad"
    classes = np.array(protocol["class_order"])
    source = EXPORT / "calibration97_outputs.npz"
    receipt = read(EXPORT / "calibration_export_completed.json")
    assert digest(source) == receipt["outputs_SHA256"][source.name]
    assert receipt["checkpoint_SHA256"] == read(EXPORT / "stages/EI/completed.json")["checkpoint_SHA256"]
    assert receipt["model_parameters_and_buffers_unchanged"] and receipt["original_gradients_none"]
    split = read(CHAIN / "split_execution.json")
    design_hash = read(DESIGN / "protocol.json")["expected_SHA256"]
    assert digest(DESIGN / "expected.npz") == design_hash
    with np.load(DESIGN / "expected.npz", allow_pickle=False) as old:
        used = set(old["holdout122_all_ids"]) | set(old["dev79_all_ids"])
    response_path = SPATIAL / "calibration97_responses.npz"
    msra_path = MSRA / "calibration97.npz"
    msra_receipt = read(MSRA / "backbone_completed.json")
    pair_receipt = read(SPATIAL / "export_complete.json")
    expected = pair_receipt["exports"]["calibration97"]
    assert digest(response_path) == expected["sha256"]
    assert digest(msra_path) == expected["baseline_sha256"] == msra_receipt["exports"][msra_path.name]
    assert pair_receipt["frozen_state_SHA256"] == msra_receipt["frozen_export_SHA256"]

    with (
        np.load(source, allow_pickle=False) as f,
        np.load(msra_path, allow_pickle=False) as a,
        np.load(response_path, allow_pickle=False) as b,
    ):
        ids, y, counts, offsets = (f[k] for k in ("ids", "labels", "counts", "offsets"))
        assert ids.tolist() == split["calibration_ids"] and len(set(ids)) == len(ids) == 97
        assert y.dtype.kind in "iu" and ((y >= 0) & (y < len(classes))).all()
        assert all(np.array_equal(f[k], q[k]) for q in (a, b) for k in ("ids", "labels", "counts"))
        assert np.array_equal(b["offsets"], offsets) and np.array_equal(np.diff(offsets), counts)
        assert offsets[0] == 0 and offsets[-1] == len(f["paths"])
        assert all(f["paths"][offsets[i]:offsets[i + 1]].tolist() == sorted(rid.split(",")[1].split()) for i, rid in enumerate(ids))
        for k in ("single", "mean", "CFP", "per_image_scores"):
            assert np.isfinite(f[k]).all() and f[k].shape[-1] == len(classes)
        train = set(split["upstream_ids"])
        assert len(train) == 390 and not set(ids) & train and not set(ids) & used
        path_overlap = {"with_390_train": len(image_paths(ids) & image_paths(train)),
                        "with_122_plus_79_design": len(image_paths(ids) & image_paths(used))}
        assert path_overlap["with_390_train"] == 0
        annotations = dict(line.split()[-1:] and (line.rsplit(maxsplit=1)[0], line.rsplit(maxsplit=1)[1])
                           for line in (CHAIN / "collections/calibration97/anno.txt").read_text(encoding="utf-8-sig").splitlines()
                           if line.strip())
        assert [annotations[rid] for rid in ids] == classes[y].tolist()
        k2 = counts == 2
        p = np.flatnonzero(k2)
        first_ix = offsets[p]
        view = f["per_image_scores"].argmax(axis=1)
        msra_view = b["slice_scores"].argmax(axis=1)
        disagree = view[first_ix] != view[first_ix + 1]
        msra_disagree = msra_view[first_ix] != msra_view[first_ix + 1]
        anchor = f["single"][p].argmax(axis=1)
        mean = f["mean"][p].argmax(axis=1)
        cfp = f["CFP"][p]
        cfp_top = cfp.argmax(axis=1)
        cfp_unique = (cfp == cfp.max(axis=1, keepdims=True)).sum(axis=1) == 1
        trigger = disagree & (anchor != mean)
        confirm = cfp_unique & (cfp_top == mean)
        pred = np.where(trigger & ~confirm, anchor, mean)
        summary = dict(
            status="EXPLORATORY_REPLAY_ORIGINAL_EI_NO_MSRA",
            protocol_SHA256=digest(HERE / "locked_protocol.json"),
            cohort=97, dual_OCT=len(p), train_record_overlap=0, design_record_overlap=0,
            image_path_overlap=path_overlap, patient_independence="UNKNOWN",
            dual_OCT_slice_disagreements=int(disagree.sum()),
            dual_OCT_triggers=int(trigger.sum()),
            dual_OCT_trigger_reverted=int((trigger & ~confirm).sum()),
            results={name: score(y[p], current, anchor, mean) for name, current in (("A_first", anchor), ("B_mean", mean), ("C_CFP_guard", pred))},
            msra_cache_availability={
                "status": "MISSING_NATIVE_ANCHOR_AND_NATIVE_MEAN_FUSED_LOGITS",
                "dual_OCT_slice_disagreements": int(msra_disagree.sum()),
                "available_heads": ["CFP_logits", "per_view_OCT_logits", "median_corrected_fused_logits"],
                "eligible_for_A_B_C": False,
            },
            checkpoints={"plain_EI": receipt["checkpoint_SHA256"], "MSRA_adapter": pair_receipt["adapter_sha256"]},
            input_SHA256={str(path.relative_to(ROOT)): digest(path) for path in (
                source, EXPORT / "calibration_export_completed.json", EXPORT / "stages/EI/completed.json",
                CHAIN / "split_execution.json", CHAIN / "collections/calibration97/anno.txt",
                DESIGN / "expected.npz", DESIGN / "protocol.json", response_path, msra_path,
                MSRA / "backbone_completed.json", SPATIAL / "export_complete.json"
            )},
            test_read=False, training=False, model_forward=False,
        )
        rows = [
            dict(record_id=ids[i], label=classes[y[i]], first=classes[anchor[j]], mean=classes[mean[j]],
                 cfp=classes[cfp_top[j]], cfp_top_unique=cfp_unique[j],
                 slice1=classes[view[offsets[i]]], slice2=classes[view[offsets[i] + 1]],
                 triggered=trigger[j], cfp_confirms=confirm[j], guarded=classes[pred[j]],
                 msra_slice1=classes[msra_view[offsets[i]]], msra_slice2=classes[msra_view[offsets[i] + 1]])
            for j, i in enumerate(p)
        ]
    with (HERE / "calibration97_dual_oct_replay.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (HERE / "replay_results.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
    print(json.dumps({k:v for k,v in summary.items() if k not in {"input_SHA256", "protocol_SHA256"}}, indent=2))


if __name__ == "__main__":
    main()
