"""Measure evidence coverage before and after INT, without fitting a rule."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
sys.path.insert(0, str(ROOT))
from reproduction.demo_metric_audit_20261022.single_label_metrics import CLASS_NAMES, evaluate


def parse(p):
    return json.loads(p.read_text(encoding="utf-8"))


def hash_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_csv(name, rows):
    with (H / name).open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


verified = parse(H / "download_SHA256.json")
assert all(hash_file(H / n) == h for n, h in verified.items())
done = parse(H / "completion.json")
assert done["optimizer_steps"] == 0 and done["original_single_bitwise"] and not done["development122"] and not done["Test"]
prior = H.parent / "ei_correction_calibration_protocol_20261118" / "verified_download"
export = parse(prior / "calibration_export_completed.json")
source = prior / "calibration97_outputs.npz"
assert hash_file(source) == export["outputs_SHA256"][source.name]
assert done["checkpoint_state"] == export["source_state_SHA256"]
with np.load(source, allow_pickle=False) as f:
    baseline = dict(f)
with np.load(H / "first_stage_calibration97.npz", allow_pickle=False) as f:
    pre = dict(f)
assert all(np.array_equal(pre[k], baseline[k]) for k in ("ids", "labels"))
assert np.array_equal(pre["CFP_second_single"], baseline["CFP"])
assert np.array_equal(pre["OCT_second_single"], baseline["per_image_scores"][baseline["offsets"][:-1]])
y = pre["labels"]
cfp1, oct1, cfp2, oct2, fusion = [z.argmax(1) for z in (
    pre["CFP_first"], pre["OCT_first"], baseline["CFP"], baseline["OCT_mean"], baseline["mean"])]
pre_correct = (cfp1 == y) | (oct1 == y)
post_correct = (cfp2 == y) | (oct2 == y)
final_wrong = fusion != y
both_post_wrong = final_wrong & ~post_correct
added = both_post_wrong & pre_correct
last_count = len(y)
assert last_count == 97
rows = []
for i, rid in enumerate(pre["ids"]):
    rows.append(dict(record_id=rid, true_class=CLASS_NAMES[y[i]], fusion=CLASS_NAMES[fusion[i]],
        CFP_pre_INT=CLASS_NAMES[cfp1[i]], OCT_pre_INT=CLASS_NAMES[oct1[i]], CFP_post_INT=CLASS_NAMES[cfp2[i]],
        OCT_post_INT_mean=CLASS_NAMES[oct2[i]], final_wrong=bool(final_wrong[i]),
        any_post_INT_correct=bool(post_correct[i]), any_pre_INT_correct=bool(pre_correct[i]),
        extra_early_head_coverage=bool(added[i]),
        CFP_pre_INT_logits=json.dumps(pre["CFP_first"][i].tolist()), OCT_pre_INT_logits=json.dumps(pre["OCT_first"][i].tolist())))
write_csv("第一阶段与最终分数逐记录对照.csv", rows)
summary = []
for k, label in enumerate(CLASS_NAMES):
    mask = y == k
    summary.append(dict(class_name=label, N=int(mask.sum()), final_wrong=int((mask & final_wrong).sum()),
        both_post_INT_wrong=int((mask & both_post_wrong).sum()), any_pre_INT_correct_in_final_errors=int((mask & final_wrong & pre_correct).sum()),
        extra_early_head_coverage=int((mask & added).sum()), pre_CFP_only_coverage=int((mask & added & (cfp1 == y) & (oct1 != y)).sum()),
        pre_OCT_only_coverage=int((mask & added & (oct1 == y) & (cfp1 != y)).sum()),
        both_pre_INT_coverage=int((mask & added & (oct1 == y) & (cfp1 == y)).sum()),
        both_pre_INT_wrong_in_final_correct=int((mask & ~final_wrong & ~pre_correct).sum())))
write_csv("逐类新增判别证据覆盖.csv", summary)
pair = np.isin(y, (2, 3))
outputs = (("CFP_pre", pre["CFP_first"]), ("OCT_pre", pre["OCT_first"]),
           ("CFP_post", baseline["CFP"]), ("OCT_post_single", pre["OCT_second_single"]),
           ("OCT_post_mean", baseline["OCT_mean"]), ("EI_mean", baseline["mean"]))
metrics = []
for k, z in outputs:
    m = evaluate(z, y)["metrics"]["softmax"]
    margin = z[:, 2].astype(float) - z[:, 3].astype(float)
    metrics.append(dict(condition=k, correct=int((z.argmax(1) == y).sum()),
        pair_AUC=float(roc_auc_score(y[pair] == 2, margin[pair])),
        **{key: m[key] for key in ("mAP", "mAUC", "F1", "accuracy")}))
write_csv("各阶段分支指标.csv", metrics)
print(json.dumps(dict(classes=summary, metrics=metrics, covered_cases=[r for r in rows if r["extra_early_head_coverage"]],
                      pre_any_correct_on_20_errors=int((pre_correct & final_wrong).sum()),
                      pre_both_wrong_on_77_correct=int((~pre_correct & ~final_wrong).sum())), ensure_ascii=True, indent=2))
