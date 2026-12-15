"""One fixed probability-level test of first-stage OCT as supplemental evidence."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
sys.path.insert(0, str(ROOT))
from reproduction.demo_metric_audit_20261022.single_label_metrics import CLASS_NAMES, evaluate


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, digest):
    assert hash_file(path) == digest, str(path)
    with np.load(path, allow_pickle=False) as source:
        return dict(source)


def write_csv(name, rows):
    with (H / name).open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def softmax(logits):
    z = logits.astype(np.float64)
    assert z.shape == (97, len(CLASS_NAMES)) and np.isfinite(z).all()
    p = np.exp(z - z.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def summary(p, y, logits=None):
    assert np.isfinite(p).all() and (p > 0).all()
    assert np.allclose(p.sum(1), 1, rtol=0, atol=1e-14)
    pred = p.argmax(1)
    classes = np.arange(4)
    cm = confusion_matrix(y, pred, labels=classes)
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
    tp = np.diag(cm)
    specificity = 1 - (cm.sum(0) - tp) / (len(y) - support)
    s2 = np.divide(2 * recall * specificity, recall + specificity,
                   out=np.zeros(4), where=recall + specificity > 0)
    ap = [average_precision_score(y == c, p[:, c]) for c in classes]
    auc = [roc_auc_score(y == c, p[:, c]) for c in classes]
    mask = np.isin(y, [2, 3])
    if logits is None:
        pair_log_odds = np.log(p[mask, 2]) - np.log(p[mask, 3])
    else:
        # Equal source logit margins remain tied; logs of rounded
        # probabilities could spuriously split the tie.
        z = logits[mask].astype(np.float64)
        pair_log_odds = z[:, 2] - z[:, 3]
    return {
        "accuracy": float((pred == y).mean()), "correct": int((pred == y).sum()), "mAP": float(np.mean(ap)),
        "mAUC": float(np.mean(auc)), "Precision": float(precision.mean()), "Recall": float(recall.mean()),
        "F1": float(f1.mean()), "mS2": float(s2.mean()), "PCV_wet_AUC": roc_auc_score(y[mask] == 2, pair_log_odds),
        "confusion_matrix": cm.tolist(), "recall": recall.tolist(), "class_precision": precision.tolist(),
        "class_F1": f1.tolist(), "class_AP": ap, "class_AUC": auc, "support": support.tolist(),
    }


old = H.parent / "ei_correction_calibration_protocol_20261118" / "verified_download"
pre = H.parent / "ei_pre_int_evidence_20261118"
baseline_path = old / "calibration97_outputs.npz"
early_path = pre / "first_stage_calibration97.npz"
baseline_receipt = read(old / "calibration_export_completed.json")
early_receipt = read(pre / "completion.json")
assert early_receipt["original_single_bitwise"]
assert baseline_receipt["source_state_SHA256"] == early_receipt["checkpoint_state"]
assert early_receipt["optimizer_steps"] == 0 and not early_receipt["development122"] and not early_receipt["Test"]
baseline_hash = baseline_receipt["outputs_SHA256"][baseline_path.name]
early_hash = read(pre / "download_SHA256.json")[early_path.name]
assert early_receipt["output_SHA256"] == early_hash
native = load(baseline_path, baseline_hash)
early = load(early_path, early_hash)
assert all(np.array_equal(early[key], native[key]) for key in ("ids", "labels"))
y = native["labels"]
assert len(y) == len(set(native["ids"])) == 97 and np.bincount(y, minlength=4).tolist() == [25, 3, 22, 47]
source_logits = {
    "EI_mean": native["mean"], "OCT_first": early["OCT_first"], "OCT_second_mean": native["OCT_mean"],
}
probs = {key: softmax(logits) for key, logits in source_logits.items()}
for key, logits in source_logits.items():
    existing = evaluate(logits, y)["metrics"]["softmax"]
    recomputed = summary(probs[key], y, logits)
    assert all(abs(recomputed[m] - existing[m]) < 1e-12 for m in ("accuracy", "mAP", "mAUC", "F1", "mS2", "Precision", "Recall"))
probs["EI_mean_plus_OCT_first"] = (probs["EI_mean"] + probs["OCT_first"]) / 2
probs["EI_mean_plus_OCT_second"] = (probs["EI_mean"] + probs["OCT_second_mean"]) / 2
pred = {key: p.argmax(1) for key, p in probs.items()}
correct = {key: z == y for key, z in pred.items()}
stage2_both_wrong = (native["CFP"].argmax(1) != y) & ~correct["OCT_second_mean"]
extra_early_evidence = ~correct["EI_mean"] & stage2_both_wrong & correct["OCT_first"]
assert int(extra_early_evidence.sum()) == 8

totals, classes, cases = [], [], []
for key, p in probs.items():
    row = summary(p, y, source_logits.get(key))
    ok = correct[key]
    totals.append(dict(condition=key, N=len(y), correct=row["correct"], accuracy=row["accuracy"], mAP=row["mAP"],
        mAUC=row["mAUC"], Macro_F1=row["F1"], Macro_Precision=row["Precision"], Macro_Recall=row["Recall"], mS2=row["mS2"],
        PCV_wet_AUC=row["PCV_wet_AUC"], corrected_vs_EI=int((ok & ~correct["EI_mean"]).sum()),
        new_error_vs_EI=int((~ok & correct["EI_mean"]).sum()),
        corrected_in_8_early_only_cases=int((ok & extra_early_evidence).sum()), confusion_matrix=json.dumps(row["confusion_matrix"])))
    for c, label in enumerate(CLASS_NAMES):
        sel = y == c
        classes.append(dict(condition=key, class_name=label, N=row["support"][c],
            Precision=row["class_precision"][c], Recall=row["recall"][c], F1=row["class_F1"][c],
            AP=row["class_AP"][c], AUC=row["class_AUC"][c],
            corrected_vs_EI=int((sel & ok & ~correct["EI_mean"]).sum()), new_error_vs_EI=int((sel & ~ok & correct["EI_mean"]).sum())))
for i, record in enumerate(native["ids"]):
    row = dict(record_id=record, true_class=CLASS_NAMES[y[i]], first_stage_OCT_correct_both_post_heads_wrong=bool(extra_early_evidence[i]))
    for key in probs:
        row[key + "_pred"] = CLASS_NAMES[pred[key][i]]
        row[key + "_probability"] = json.dumps(probs[key][i].tolist())
        row[key + "_corrected_vs_EI"] = bool(correct[key][i] and not correct["EI_mean"][i])
        row[key + "_new_error_vs_EI"] = bool(not correct[key][i] and correct["EI_mean"][i])
    cases.append(row)
write_csv("总体指标.csv", totals)
write_csv("逐类指标.csv", classes)
write_csv("逐记录预测.csv", cases)
with (H / "保存概率.npz").open("xb") as f:
    np.savez_compressed(f, ids=native["ids"], labels=y, **probs)
with (H / "completion.json").open("x", encoding="utf-8") as f:
    json.dump(dict(N=97, input_hashes={str(baseline_path): baseline_hash, str(early_path): early_hash},
        protocol_SHA256=hash_file(H / "protocol.json"), no_training=True, no_new_forward=True,
        no_weight_search=True, development122=False, Test=False), f, indent=2)
print(json.dumps({"overall": totals, "pair_classes": [d for d in classes if d["class_name"] in ("pcv", "wet_amd")]}, indent=2))
