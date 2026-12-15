"""Reproduce the fixed original EI routing diagnostic from verified scores."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
S = H.parent / "ei_fcanet_short_comparison_20261118"
sys.path.insert(0, str(ROOT))
from reproduction.demo_metric_audit_20261022.single_label_metrics import CLASS_NAMES, evaluate


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def route(cfp, oct_scores, weight):
    return (np.stack((cfp, oct_scores), axis=1) * weight[:, :, None]).sum(1)


def table(name, rows):
    with (H / name).open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    manifest = read(S / "download_verification.json")["SHA256"]
    inputs = ("calibration97_metadata.npz", "MULTISPECTRAL/step0147_predictions.npz")
    arrays = []
    for name in inputs:
        path = S / "verified_download" / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[name]
        with np.load(path, allow_pickle=False) as f:
            arrays.append(dict(f))
    ref, gate = arrays
    assert all(np.array_equal(ref[k], gate[k]) for k in ("ids", "labels"))
    assert np.array_equal(route(ref["CFP"], ref["OCT_mean"], ref["route"]), ref["mean"])
    assert np.array_equal(route(ref["CFP"], gate["OCT"], gate["route"]), gate["final"])
    score = route(ref["CFP"], gate["OCT"], ref["route"])
    with (H / "fixed_route_predictions.npz").open("xb") as f:
        np.savez_compressed(f, ids=ref["ids"], labels=ref["labels"], logits=score,
                            CFP=ref["CFP"], OCT=gate["OCT"], original_route=ref["route"])
    y = ref["labels"]
    old = ref["mean"].argmax(1)
    new = score.argmax(1)
    original_cfp = ref["CFP"].argmax(1)
    original_oct = ref["OCT_mean"].argmax(1)
    trial_oct = gate["OCT"].argmax(1)
    deployed = gate["final"].argmax(1)
    old_margin = ref["mean"][:, 2].astype(float) - ref["mean"][:, 3].astype(float)
    new_margin = score[:, 2].astype(float) - score[:, 3].astype(float)
    changed = []
    for i in range(len(y)):
        if old[i] == new[i]:
            continue
        changed.append(dict(record=ref["ids"][i], label=CLASS_NAMES[y[i]], native_fusion=CLASS_NAMES[old[i]],
            original_CFP=CLASS_NAMES[original_cfp[i]], original_OCT=CLASS_NAMES[original_oct[i]],
            adapted_OCT=CLASS_NAMES[trial_oct[i]], adaptive_route_fusion=CLASS_NAMES[deployed[i]],
            fixed_route_fusion=CLASS_NAMES[new[i]], native_PCV_wet_margin=old_margin[i], fixed_PCV_wet_margin=new_margin[i]))
    table("changed_cases.csv", changed)
    overall = []
    for name, output in (("native_mean", ref["mean"]), ("top16_adaptive_route", gate["final"]), ("top16_original_route", score)):
        metric = evaluate(output, y)["metrics"]["softmax"]
        margin = output[:, 2].astype(float) - output[:, 3].astype(float)
        mask = np.isin(y, [2, 3])
        pred = output.argmax(1)
        overall.append(dict(condition=name, correct=int((pred == y).sum()),
            corrected_vs_mean=int(((old != y) & (pred == y)).sum()), new_errors_vs_mean=int(((old == y) & (pred != y)).sum()),
            **{k: metric[k] for k in ("mAP", "mAUC", "mS2", "Precision", "Recall", "F1", "accuracy")},
            PCV_wet_AUC=roc_auc_score(y[mask] == 2, margin[mask]), confusion_matrix=json.dumps(metric["confusion_matrix"])))
    table("metrics.csv", overall)
    strata = []
    for label in (2, 3):
        for branch in range(4):
            mask = (old == 3) & (y == label) & (original_cfp == branch)
            if mask.any():
                strata.append(dict(true_class=CLASS_NAMES[label], original_CFP=CLASS_NAMES[branch],
                    native_predicted_wet=int(mask.sum()), moved_toward_PCV=int((mask & (new_margin > old_margin)).sum()),
                    flipped_to_PCV=int((mask & (new == 2)).sum()),
                    mean_margin_change=float((new_margin - old_margin)[mask].mean())))
    table("native_wet_prediction_strata.csv", strata)
    with (H / "fixed_route_receipt.json").open("x", encoding="utf-8") as f:
        json.dump(dict(implementation="original CFP and per-record native EI router, adapted OCT logits",
            only_existing_logged_scores=True, training=False, Test=False, development122=False, N=len(y),
            input_SHA256={k: manifest[k] for k in inputs},
            original_and_adapted_logits_recomputed_bitwise=True), f, indent=2)
    print(json.dumps(dict(metrics=overall, strata=strata, flips=len(changed)), ensure_ascii=False))


if __name__ == "__main__":
    main()
