"""Verify downloaded results and write a concise, reproducible report."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

H = Path(__file__).resolve().parent
PREVIOUS = H.parent / "ei_fcanet_short_comparison_20261118"
sys.path.insert(0, str(H.parents[1]))
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


manifest = read(H / "download_SHA256.json")
assert all(sha(H / path) == digest for path, digest in manifest.items())
completed = read(H / "completion.json")
probe = read(H / "zero_update_probe.json")
assert probe["protocol_SHA256"] == sha(H / "protocol.json")
assert probe["optimizer_steps"] == 0 and not probe["calibration_forward"]
assert not completed["development122"] and not completed["Test"]
assert all(state["records"] == 390 for state in probe["states"])
assert completed["status"] in {"TRAINED_ONE_ARM", "STOPPED_AFTER_PREFLIGHT"}
assert (completed["optimizer_steps"] == 147) == all(probe["admission"].values())
assert completed["optimizer_steps"] in (0, 147)

rows = []
for state in probe["states"]:
    for key, direction in state["directions"].items():
        rows.append(dict(state=state["state"], objective=key, gradient_norm=direction["norm"], **direction["per_unit"]))
with (H / "梯度方向对照.csv").open("x", encoding="utf-8-sig", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

lines = [
    "# FcaNet 的 PCV 与 wet 成对排序验证",
    "",
    "在原有OCT交叉熵上叠加成对排序损失。每个训练批次中，令病例边际等于最终PCV分数减wet分数，使真实PCV的边际高于真实wet。两例共同的分数偏移会在差分里抵消。参与配对的标签均来自390条训练记录。",
    "",
    f"复用原147步批次清单，共访问1172行。{probe['states'][0]['pair_batches']}个批次包含两类，共{probe['states'][0]['pair_visits']}次批内跨类配对，包含原采样产生的重复访问。排序系数只由初始化的训练梯度范数确定，为{probe['weight']:.8g}。",
    "",
    "预检在同一EI冻结缓存上检查top16第0步和原147步终点。计算方向时，按原批次清单为训练记录及配对加权，再在唯一记录的固定推理批次中求梯度。输出融合逐值一致。训练读出冻结路由梯度，诊断方向同时计入冻结路由随特征改变而重算的影响。",
    "",
    "| 状态 | 目标 | PCV组边际变化 | wet组边际变化 | 组间分离变化 | 部署排序损失变化 |",
    "|---|---|---:|---:|---:|---:|",
]
for row in rows:
    lines.append(f"| {row['state']} | {row['objective']} | {row['pcv_margin']:+.4f} | {row['wet_margin']:+.4f} | {row['class_margin_separation']:+.4f} | {row['deployed_pair_loss']:+.6f} |")
lines += [
    "",
    "以上均为等长参数移动的一阶估计。PCV组边际增加、wet组边际减少符合预期，组间分离等于两组平均边际之差。局部方向与实际跨步结果需分别评价。",
    "",
]
names = {
    "initial_separation_improves": "第0步增加分离",
    "initial_wet_protected": "第0步减轻wet偏移",
    "endpoint_separation_improves": "原第147步增加分离",
    "endpoint_pcv_protected": "原第147步减少PCV损害",
}
lines += [f"- {names[k]}：{'通过' if value else '未通过'}。" for k, value in probe["admission"].items()]

if completed["optimizer_steps"]:
    old = PREVIOUS / "verified_download"
    initial_path = old / "calibration97_metadata.npz"
    previous_path = old / "MULTISPECTRAL/step0147_predictions.npz"
    old_manifest = read(PREVIOUS / "download_verification.json")["SHA256"]
    assert sha(initial_path) == old_manifest["calibration97_metadata.npz"]
    assert sha(previous_path) == old_manifest["MULTISPECTRAL/step0147_predictions.npz"]
    initial = dict(np.load(initial_path, allow_pickle=False))
    previous = dict(np.load(previous_path, allow_pickle=False))
    new = dict(np.load(H / "paired_step0147_predictions.npz", allow_pickle=False))
    y = initial["labels"]
    assert len(y) == 97
    assert all(np.array_equal(result[key], initial[key]) for key in ("ids", "labels") for result in (previous, new))
    comparisons = read(H / "comparison_metrics.json")
    lines += ["", "一组匹配对照已完成147步。", "", "| 条件 | 正确数 | mAP | Macro-F1 | PCV/wet AUC | PCV召回 | wet召回 |", "|---|---:|---:|---:|---:|---:|---:|"]
    mask = np.isin(y, (2, 3))
    score_arrays = (initial["mean"], previous["final"], new["final"])
    for r, scores in zip(comparisons, score_arrays):
        metric = evaluate(scores, y)["metrics"]["softmax"]
        margin = scores.astype(float)[:, 2] - scores.astype(float)[:, 3]
        assert all(abs(metric[k] - r[k]) < 1e-12 for k in ("mAP", "mAUC", "F1", "accuracy", "mS2"))
        assert abs(roc_auc_score(y[mask] == 2, margin[mask]) - r["PCV_vs_wet_AUC"]) < 1e-12
        assert int((scores.argmax(1) == y).sum()) == r["correct"]
        lines.append(f"| {r['condition']} | {r['correct']}/97 | {r['mAP']:.4%} | {r['F1']:.4%} | {r['PCV_vs_wet_AUC']:.4%} | {r['recall'][2]:.4%} | {r['recall'][3]:.4%} |")
    classifiers = [z.argmax(1) for z in score_arrays]
    with (H / "97例逐样本对照.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["record_id", "true_label", "original_mean", "original_top16", "paired_top16", "paired_corrected_vs_mean", "paired_new_error_vs_mean"])
        for i, rid in enumerate(initial["ids"]):
            old_c, prev_c, new_c = (int(p[i]) for p in classifiers)
            target = int(y[i])
            writer.writerow([rid, target, old_c, prev_c, new_c, new_c == target and old_c != target, new_c != target and old_c == target])
    lines += ["", f"成对排序相对EI均值纠正{comparisons[2]['corrected_vs_mean']}例，新增{comparisons[2]['new_errors_vs_mean']}例。相对旧top16纠正{comparisons[2]['corrected_vs_previous_top16']}例，新增{comparisons[2]['new_errors_vs_previous_top16']}例。97例用于开发，结果是一次固定预算比较。"]
else:
    lines += ["", "预检未满足预先记录的条件，本轮实际参数更新为0。97例校准集没有新前向。"]

lines += ["", f"任务耗时{completed['elapsed_seconds']:.1f}秒。开发122与Test均未访问。"]
with (H / "PCV与wet成对排序验证报告.md").open("x", encoding="utf-8") as file:
    file.write("\n".join(lines) + "\n")
print(json.dumps({"completed": completed, "rows": rows, "admission": probe["admission"], "coefficient": probe["weight"]}, indent=2))
