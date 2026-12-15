"""Verify the frozen A/B run and report effects across the same 97 records."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parents[1]))
from reproduction.demo_metric_audit_20261022.single_label_metrics import CLASS_NAMES


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(name, rows):
    with (H / name).open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def softmax(z):
    z = z.astype(np.float64)
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


hashes = read(H / "download_SHA256.json")
assert all(sha(H / name) == value for name, value in hashes.items())
done = read(H / "completion.json")
assert done["status"] == "COMPLETE" and done["bitwise_native"] and done["CFP_pixels_bitwise"]
assert done["optimizer_steps"] == 0 and not any(done[k] for k in ("Test", "development122", "new_module"))
assert done["protocol_SHA256"] == sha(H / "protocol.json")
path = H / "geometry_calibration97_scores.npz"
assert sha(path) == done["output_SHA256"]
with np.load(path, allow_pickle=False) as f:
    a = dict(f)
y = a["labels"]
assert np.bincount(y, minlength=4).tolist() == [25, 3, 22, 47]
before, after = [(softmax(a[name+"_mean"]) + softmax(a[name+"_OCT_first"])) / 2 for name in ("native","letterbox")]
old = H.parent / "ei_pre_int_oct_fixed_supplement_20261118" / "保存概率.npz"
assert sha(old) == "ebd1e92807f797baae22fd95e249cb95bdf24a969fa3d7d996d0dc8f006ee638"
with np.load(old, allow_pickle=False) as f:
    assert np.array_equal(f["ids"], a["ids"]) and np.array_equal(f["labels"], y)
    assert np.array_equal(f["EI_mean_plus_OCT_first"], before)
earlier, new = before.argmax(1), after.argmax(1)
base_ok, new_ok = earlier == y, new == y
flags = {"corrected": ~base_ok & new_ok, "new_errors": base_ok & ~new_ok,
         "changed": earlier != new, "old_correct": base_ok, "new_correct": new_ok}


def counts(mask):
    return {key:int((mask & values).sum()) for key, values in flags.items()}


def metrics(prob, prefix):
    pred = prob.argmax(1)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2, 3])
    pre, rec, f1, s = precision_recall_fscore_support(y, pred, labels=[0, 1, 2, 3], zero_division=0)
    specificity = (len(y)-cm.sum(0)-cm.sum(1)+cm.diagonal()) / (len(y)-s)
    s2 = np.divide(2*rec*specificity, rec+specificity, out=np.zeros(4), where=rec+specificity>0)
    ap = [average_precision_score(y == i, prob[:, i]) for i in range(4)]
    auc = [roc_auc_score(y == i, prob[:, i]) for i in range(4)]
    binary = np.isin(y,[2,3])
    margin = np.log(prob[binary,2])-np.log(prob[binary,3])
    return dict(arm=prefix, correct=int((pred==y).sum()), accuracy=float((pred==y).mean()), mAP=float(np.mean(ap)),
        mAUC=float(np.mean(auc)), Macro_Precision=float(pre.mean()), Macro_Recall=float(rec.mean()), Macro_F1=float(f1.mean()),
        mS2=float(s2.mean()), PCV_wet_AUC=roc_auc_score(y[binary]==2,margin), PCV_to_wet=int(((y==2)&(pred==3)).sum()),
        wet_to_PCV=int(((y==3)&(pred==2)).sum()), dry_to_wet=int(((y==1)&(pred==3)).sum()),
        first_OCT_correct=int((a[prefix+"_OCT_first"].argmax(1)==y).sum()),
        second_OCT_mean_correct=int((a[prefix+"_OCT_mean"].argmax(1)==y).sum()),
        EI_mean_correct=int((a[prefix+"_mean"].argmax(1)==y).sum()), confusion_matrix=json.dumps(cm.tolist()))


summary = [metrics(before,"native"),metrics(after,"letterbox")]
by_class = [dict(class_name=c, N=int((y==i).sum()), **counts(y==i)) for i,c in enumerate(CLASS_NAMES)]
groups = []
for w,h in sorted(set(map(tuple,a["first_native_size"]))):
    mask = (a["first_native_size"]==[w,h]).all(1)
    groups.append(dict(first_OCT_width=int(w), first_OCT_height=int(h), N=int(mask.sum()), **counts(mask)))
rows = []
for i,rid in enumerate(a["ids"]):
    rows.append(dict(record_id=rid, true_label=CLASS_NAMES[y[i]], K=int(a["counts"][i]),
                     width=int(a["first_native_size"][i,0]), height=int(a["first_native_size"][i,1]),
                     old_pred=CLASS_NAMES[earlier[i]], new_pred=CLASS_NAMES[new[i]],
                     old_probability=json.dumps(before[i].tolist()), new_probability=json.dumps(after[i].tolist()),
                     corrected=bool(flags["corrected"][i]), new_error=bool(flags["new_errors"][i])))
table("总体指标.csv", summary)
table("逐类变化.csv", by_class)
table("首图原尺寸分组.csv", groups)
table("逐例预测.csv", rows)
print(json.dumps(dict(metrics=summary, counts=counts(np.ones_like(y,dtype=bool)), by_class=by_class, groups=groups),indent=2))
