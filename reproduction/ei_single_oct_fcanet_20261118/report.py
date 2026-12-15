"""Independently recompute the single-OCT comparison from saved scores."""
from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
OLD = H.parent / "ei_fcanet_short_comparison_20261118"
sys.path.insert(0, str(ROOT))
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate, CLASS_NAMES


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def table(name, rows):
    with (H / name).open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


assert all(sha(H / path) == value for path, value in read(H / "download_SHA256.json").items())
done = read(H / "completion.json")
assert done["status"] == "COMPLETE" and done["optimizer_steps"] == 147 and done["full_forward_max_difference"] == 0
assert not done["Test"] and not done["development122"] and done["dct_buffer_unchanged"]
assert sha(H / "step0147_gate.pt") == done["gate_checkpoint_SHA256"]
source_name = "calibration97_metadata.npz"
source_path = OLD / "verified_download" / source_name
assert sha(source_path) == read(OLD / "download_verification.json")["SHA256"][source_name]
source = arrays(source_path)
a = arrays(H / "step0000_predictions.npz")
b = arrays(H / "step0147_predictions.npz")
for key in ("ids", "labels"):
    assert np.array_equal(source[key], a[key]) and np.array_equal(a[key], b[key])
assert np.array_equal(source["single"], a["final"])
y = a["labels"]
assert len(y) == 97
pair_mask = np.isin(y, [2, 3])
ok0 = a["final"].argmax(1) == y
metrics = []
cases = []
class_rows = []
old_pred = a["final"].argmax(1)
new_pred = b["final"].argmax(1)
for name, values in (("原始EI单OCT", a), ("原始EI单OCT＋FcaNet", b)):
    score = values["final"].astype(float)
    pred = score.argmax(1)
    m = evaluate(score, y)["metrics"]["softmax"]
    ok = pred == y
    row = {k: m[k] for k in ("accuracy", "mAP", "mAUC", "F1", "mS2", "Precision", "Recall")}
    margin = score[:, 2] - score[:, 3]
    metrics.append(dict(condition=name, correct=int(ok.sum()), corrected=int((ok & ~ok0).sum()),
                        newly_wrong=int((~ok & ok0).sum()), PCV_vs_wet_AUC=roc_auc_score(y[pair_mask] == 2, margin[pair_mask]), **row))
    for c, class_name in enumerate(CLASS_NAMES):
        class_rows.append(dict(condition=name, class_name=class_name, N=m["class_support"][c],
                               recall=m["recall"][c], precision=m["class_precision"][c],
                               F1=m["class_F1"][c], AP=m["class_AP"][c], AUC=m["class_AUC"][c],
                               confusion_row=json.dumps(m["confusion_matrix"][c])))
for i, record in enumerate(a["ids"]):
    cases.append(dict(record_ID=record, label=CLASS_NAMES[y[i]], EI_prediction=CLASS_NAMES[old_pred[i]],
                      FcaNet_prediction=CLASS_NAMES[new_pred[i]], EI_logits=json.dumps(a["final"][i].tolist()),
                      FcaNet_logits=json.dumps(b["final"][i].tolist()),
                      EI_OCT_route=float(a["route"][i, 1]), FcaNet_OCT_route=float(b["route"][i, 1]),
                      corrected=bool(old_pred[i] != y[i] and new_pred[i] == y[i]),
                      newly_wrong=bool(old_pred[i] == y[i] and new_pred[i] != y[i])))
table("总体指标.csv", metrics)
table("逐类指标.csv", class_rows)
table("逐记录对照.csv", cases)

lines = [
    "# 原始EI单OCT与FcaNet的受控对照",
    "",
    "两组均使用原始EI验证策略，每条记录只取排序第一张OCT。复用已核验缓存的首槽位。训练390条与评价97条的第0步与历史原始EI单OCT最终输出逐值一致。147步仅更新top16门控，使用原OCT第二阶段交叉熵及既定批次和优化器。原EI参数与DCT系数不变。第147步的缓存读出与完整模型单图前向在8条固定训练记录上逐值一致。",
    "",
    "| 条件 | 正确数 | mAP | mAUC | Macro-F1 | PCV与wet AUC | 纠错／新增错误 |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for r in metrics:
    lines.append(f"| {r['condition']} | {r['correct']}/97 | {r['mAP']:.4%} | {r['mAUC']:.4%} | {r['F1']:.4%} | {r['PCV_vs_wet_AUC']:.4%} | {r['corrected']}／{r['newly_wrong']} |")
lines += ["", "| 类别 | EI召回 | 加入FcaNet后召回 |", "|---|---:|---:|"]
for old, new in zip(class_rows[:4], class_rows[4:]):
    lines.append(f"| {old['class_name']}（{old['N']}） | {old['recall']:.4%} | {new['recall']:.4%} |")
lines += ["", "两组结果均在已反复使用的97条开发记录上计算。当前实验回答单独增加FcaNet门控的效果。要隔离多频率描述符本身的收益，需要同一单OCT链路的匹配DC-only对照。开发122和Test均未访问。"]
with (H / "原始EI单OCT与FcaNet对照报告.md").open("x", encoding="utf-8") as file:
    file.write("\n".join(lines) + "\n")
print(json.dumps({"metrics": metrics, "per_class": class_rows, "changed_cases": [c for c in cases if c["EI_prediction"] != c["FcaNet_prediction"]]}, ensure_ascii=False, indent=2))
