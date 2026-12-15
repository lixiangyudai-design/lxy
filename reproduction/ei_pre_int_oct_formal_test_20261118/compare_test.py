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
    assert z.shape == (79, len(CLASS_NAMES)) and np.isfinite(z).all()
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


protocol = read(H / "protocol.json")
receipt = read(H / "completion.json")
manifest = read(H / "download_SHA256.json")
assert all(hash_file(H / name) == digest for name, digest in manifest.items())
assert receipt["status"] == "COMPLETE" and receipt["optimizer_steps"] == 0
assert receipt["isolated_from_upstream_record_and_paths"] and not receipt["calibration97_forward"] and not receipt["development122_forward"] and receipt["Test"]
assert receipt["protocol_SHA256"] == hash_file(H / "protocol.json")
holdout_recipe = H.parent / "ei_pre_int_oct_holdout122_20261118/protocol.json"
assert hash_file(holdout_recipe) == protocol["holdout122_protocol_SHA256"]
score_path = H / "formal_test79_scores.npz"
digest = receipt["output_SHA256"]
assert manifest[score_path.name] == digest
native = load(score_path, digest)
split_path = H.parent / "ei_correction_calibration_protocol_20261118/split_execution.json"
assert hash_file(split_path) == protocol["split_SHA256"]
ann = ROOT / "datasplit/mmc-amd_test/anno.txt"
assert hash_file(ann) == protocol["test_annotation_SHA256"]
rows = [line.rsplit("\t",1) for line in ann.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
assert native["ids"].tolist() == [record for record, _ in rows]
assert native["labels"].tolist() == [CLASS_NAMES.index(label) for _, label in rows]
assert len(set(native["ids"])) == 79
split = read(split_path)
previous_ids = sum((split[k] for k in ("upstream_ids", "calibration_ids", "development_ids", "quarantine_ids")), [])
assert not set(native["ids"]) & set(previous_ids)
def image_paths(ids):
    return {path for rid in ids for part in rid.split(",") for path in part.split()}
assert not image_paths(native["ids"]) & image_paths(previous_ids)
y = native["labels"]
assert np.bincount(y, minlength=4).tolist() == protocol["expected_class_counts"]
source_logits = {"EI_single": native["native_single"], "EI_mean": native["EI_mean"],
                 "OCT_first": native["OCT_first"]}
probs = {key: softmax(logits) for key, logits in source_logits.items()}
for key, logits in source_logits.items():
    existing = evaluate(logits, y)["metrics"]["softmax"]
    recomputed = summary(probs[key], y, logits)
    assert all(abs(recomputed[m] - existing[m]) < 1e-12 for m in ("accuracy", "mAP", "mAUC", "F1", "mS2", "Precision", "Recall"))
probs["EI_mean_plus_OCT_first"] = (probs["EI_mean"] + probs["OCT_first"]) / 2
del probs["OCT_first"]
pred = {key: p.argmax(1) for key, p in probs.items()}
correct = {key: z == y for key, z in pred.items()}
totals, classes, cases = [], [], []
for key, p in probs.items():
    row = summary(p, y, source_logits.get(key))
    ok = correct[key]
    totals.append(dict(condition=key, N=len(y), correct=row["correct"], accuracy=row["accuracy"], mAP=row["mAP"],
        mAUC=row["mAUC"], Macro_F1=row["F1"], Macro_Precision=row["Precision"], Macro_Recall=row["Recall"], mS2=row["mS2"],
        PCV_wet_AUC=row["PCV_wet_AUC"], corrected_vs_EI_single=int((ok & ~correct["EI_single"]).sum()),
        new_error_vs_EI_single=int((~ok & correct["EI_single"]).sum()),
        corrected_vs_EI_mean=int((ok & ~correct["EI_mean"]).sum()),
        new_error_vs_EI_mean=int((~ok & correct["EI_mean"]).sum()), confusion_matrix=json.dumps(row["confusion_matrix"])))
    for c, label in enumerate(CLASS_NAMES):
        sel = y == c
        classes.append(dict(condition=key, class_name=label, N=row["support"][c],
            Precision=row["class_precision"][c], Recall=row["recall"][c], F1=row["class_F1"][c],
            AP=row["class_AP"][c], AUC=row["class_AUC"][c],
            corrected_vs_EI=int((sel & ok & ~correct["EI_single"]).sum()), new_error_vs_EI=int((sel & ~ok & correct["EI_single"]).sum())))
for i, record in enumerate(native["ids"]):
    row = dict(record_id=record, true_class=CLASS_NAMES[y[i]])
    for key in probs:
        row[key + "_pred"] = CLASS_NAMES[pred[key][i]]
        row[key + "_probability"] = json.dumps(probs[key][i].tolist())
        row[key + "_corrected_vs_EI"] = bool(correct[key][i] and not correct["EI_single"][i])
        row[key + "_new_error_vs_EI"] = bool(not correct[key][i] and correct["EI_single"][i])
    cases.append(row)
write_csv("总体指标.csv", totals)
write_csv("逐类指标.csv", classes)
write_csv("逐记录预测.csv", cases)
with (H / "保存概率.npz").open("xb") as f:
    np.savez_compressed(f, ids=native["ids"], labels=y, **probs)
candidate = correct["EI_mean_plus_OCT_first"]
for alias, base_key in (("single", "EI_single"), ("mean", "EI_mean")):
    base = correct[base_key]
    print(json.dumps(dict(comparator=alias, corrections=int((candidate & ~base).sum()),
                          new_errors=int((~candidate & base).sum()))))
with (H / "offline_verification.json").open("x", encoding="utf-8") as f:
    json.dump(dict(N=79, output_SHA256=digest, protocol_SHA256=hash_file(H / "protocol.json"),
        additional_training=False, evaluated_only_fixed_three_conditions=True, Test=True), f, indent=2)
print(json.dumps({"overall": totals,
    "class_counts": [dict(condition=t["condition"], class_name=t["class_name"], correct=round(t["Recall"]*t["N"]),
        N=t["N"], corrected=t["corrected_vs_EI"], new_errors=t["new_error_vs_EI"]) for t in classes]}, indent=2))
