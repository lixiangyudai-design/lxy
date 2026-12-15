"""Read saved scores and zero-update probe results."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

H = Path(__file__).resolve().parent
D = H.parent / "ei_fcanet_short_comparison_20261118" / "verified_download"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(name, rows):
    with (H / name).open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    assert hash_file(path) == source_hashes[path.relative_to(D).as_posix()]
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


source_hashes = read_json(D.parent / "download_verification.json")["SHA256"]
baseline = load(D / "calibration97_metadata.npz")
labels = baseline["labels"]
assert len(labels) == 97
mask = np.isin(labels, (2, 3))
pairwise_rows = []
for condition in ("native_mean", "DC_ONLY", "MULTISPECTRAL"):
    if condition == "native_mean":
        outputs = {"final": baseline["mean"], "OCT": baseline["OCT_mean"]}
    else:
        outputs = load(D / condition / "step0147_predictions.npz")
        assert np.array_equal(outputs["ids"], baseline["ids"])
        assert np.array_equal(outputs["labels"], labels)
    for stage in ("final", "OCT"):
        scores = outputs[stage].astype(np.float64)
        margin = scores[:, 2] - scores[:, 3]
        pairwise_rows.append(dict(
            condition=condition, output=stage,
            PCV_N=int((labels == 2).sum()), wet_N=int((labels == 3).sum()),
            PCV_vs_wet_AUC=roc_auc_score(labels[mask] == 2, margin[mask]),
            PCV_mean_margin=float(margin[labels == 2].mean()),
            wet_mean_margin=float(margin[labels == 3].mean()),
        ))
save_csv("PCV与wet成对排序.csv", pairwise_rows)
receipt_path = H / "projection_vectors_and_receipt.json"
assert hash_file(receipt_path) == read_json(H / "download_SHA256.json")[receipt_path.name]
receipt = read_json(receipt_path)
assert receipt["status"] == "COMPLETE" and receipt["optimizer_steps"] == 0
assert not any(receipt[key] for key in ("calibration_forward", "development122_forward", "Test"))
rows = []
for state in receipt["states"]:
    assert state["N"] == 390 and state["support"] == [99, 12, 92, 187]
    for loss_name, projections in state["projections"].items():
        for index, class_name in enumerate(receipt["class_order"]):
            rows.append(dict(
                state=state["state"], loss=loss_name, true_class=class_name, support=state["support"][index],
                gradient_norm=state["objectives"][loss_name], losses_gradient_cosine=state["gradient_cosine"],
                **{f"{name}_{scale}": values[scale][index] for name, values in projections.items() for scale in values}
            ))
save_csv("分类别梯度方向与边际.csv", rows)
print(json.dumps({"states": [
    dict(state=s["state"], gradient_cosine=s["gradient_cosine"], margin_gradient_cosine=s["fusion_PCV_and_wet_margin_gradient_cosine"],
         objectives=s["objectives"], fusion_margin={loss: q["fusion_margin"] for loss, q in s["projections"].items()},
         contributions=s["balanced_objective_class_contributions_to_fusion_margin_per_unit"])
    for s in receipt["states"]], "pairwise": pairwise_rows, "elapsed": receipt["elapsed_seconds"]},
    indent=2, ensure_ascii=False))
