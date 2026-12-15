"""Fill the missing fixed 50/50 comparison using the saved formal Test scores."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score

H = Path(__file__).resolve().parent
RUN = H.parent
CLASS_NAMES = ("no_amd", "dry_amd", "pcv", "wet_amd")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(name, rows):
    with (H / name).open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def softmax(scores):
    scores = np.asarray(scores, dtype=np.float64)
    assert scores.shape == (79, 4) and np.isfinite(scores).all()
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def measures(prob, y, pair_scores):
    assert np.allclose(prob.sum(1), 1, rtol=0, atol=1e-14)
    pred = prob.argmax(1)
    cls = np.arange(4)
    cm = confusion_matrix(y, pred, labels=cls)
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=cls, zero_division=0)
    tp = cm.diagonal()
    specificity = (len(y) - cm.sum(0) - cm.sum(1) + tp) / (len(y) - support)
    s2 = np.divide(2 * recall * specificity, recall + specificity, out=np.zeros(4), where=recall + specificity > 0)
    ap = [average_precision_score(y == c, prob[:, c]) for c in cls]
    auc = [roc_auc_score(y == c, prob[:, c]) for c in cls]
    pair_mask = np.isin(y, (2, 3))
    return dict(correct=int((pred == y).sum()), accuracy=float((pred == y).mean()),
        mAP=float(np.mean(ap)), mAUC=float(np.mean(auc)), Macro_F1=float(f1.mean()),
        Macro_Precision=float(precision.mean()), Macro_Recall=float(recall.mean()), mS2=float(s2.mean()),
        PCV_wet_AUC=roc_auc_score(y[pair_mask] == 2, pair_scores[pair_mask]), confusion=cm,
        precision=precision, recall=recall, f1=f1, support=support, ap=ap, auc=auc)


manifest = read(RUN / "download_SHA256.json")
assert all(sha(RUN / n) == d for n, d in manifest.items())
receipt = read(RUN / "completion.json")
assert receipt["Test"] and receipt["optimizer_steps"] == 0 and receipt["N"] == 79
path = RUN / "formal_test79_scores.npz"
assert receipt["output_SHA256"] == manifest[path.name]
with np.load(path, allow_pickle=False) as f:
    arrays = dict(f)
y = arrays["labels"]
assert len(set(arrays["ids"])) == 79 and np.bincount(y, minlength=4).tolist() == [20, 19, 20, 20]
single, mean, earlier = map(softmax, (arrays["native_single"], arrays["EI_mean"], arrays["OCT_first"]))
p = {"EI_single": single, "EI_mean": mean,
     "EI_single_plus_OCT_first": (single + earlier) / 2,
     "EI_mean_plus_OCT_first": (mean + earlier) / 2}
with np.load(RUN / "保存概率.npz", allow_pickle=False) as f:
    assert np.array_equal(f["ids"], arrays["ids"]) and np.array_equal(f["labels"], y)
    assert all(np.array_equal(f[k], p[k]) for k in ("EI_single", "EI_mean", "EI_mean_plus_OCT_first"))
pred = {k: row.argmax(1) for k, row in p.items()}
ok = {k: v == y for k, v in pred.items()}
old = {row["condition"]: row for row in read_csv(RUN / "总体指标.csv")}
main, by_class = [], []
for key, prob in p.items():
    if key in ("EI_single", "EI_mean"):
        z = arrays["native_single" if key == "EI_single" else "EI_mean"].astype(float)
        margin = z[:, 2] - z[:, 3]
    else:
        margin = np.log(prob[:, 2]) - np.log(prob[:, 3])
    m = measures(prob, y, margin)
    metrics = {n: m[n] for n in ("correct", "accuracy", "mAP", "mAUC", "Macro_F1", "Macro_Precision",
                                "Macro_Recall", "mS2", "PCV_wet_AUC")}
    if key in old:
        assert all(abs(float(old[key][n]) - v) < 1e-12 for n, v in metrics.items()), key
    main.append(dict(condition=key, N=79, **metrics, corrected_vs_EI=int((ok[key] & ~ok["EI_single"]).sum()),
                     new_errors_vs_EI=int((~ok[key] & ok["EI_single"]).sum()),
                     confusion_matrix=json.dumps(m["confusion"].tolist())))
    for c, name in enumerate(CLASS_NAMES):
        by_class.append(dict(condition=key, class_name=name, N=int(m["support"][c]),
            correct=int(m["confusion"][c, c]), Recall=m["recall"][c], Precision=m["precision"][c],
            F1=m["f1"][c], AP=m["ap"][c], AUC=m["auc"][c]))
rows = [dict(record_id=rid, true_class=CLASS_NAMES[y[i]],
             **{k: CLASS_NAMES[v[i]] for k, v in pred.items()},
             **{k+"_probability": json.dumps(v[i].tolist()) for k, v in p.items()})
        for i, rid in enumerate(arrays["ids"])]
table("四组总体指标.csv", main)
table("四组逐类指标.csv", by_class)
table("79例四组对照.csv", rows)
with (H / "offline_factorial_receipt.json").open("x", encoding="utf-8") as f:
    json.dump(dict(source_sha=sha(path), fixed_weight=0.5, Test=True, new_inference=False,
                   training=False, added_after_earlier_Test_summary=True), f, indent=2)
added = ok["EI_single_plus_OCT_first"]
full = ok["EI_mean_plus_OCT_first"]
print(json.dumps(dict(metrics=main, pcv_wet=[d for d in by_class if d["class_name"] in ("pcv", "wet_amd")],
    full_vs_supplement_only={"corrected": int((full & ~added).sum()), "new_errors": int((~full & added).sum()),
        "predictions_changed": int((pred["EI_mean_plus_OCT_first"] != pred["EI_single_plus_OCT_first"]).sum())}), indent=2))
