"""Explain changes caused by the centered median on exact-three OCT bags."""
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "module2_aggregation_flip_corroboration_20261130"
sys.path.insert(0, str(PRIOR))
spec = importlib.util.spec_from_file_location("verified_module2_inputs", PRIOR / "run.py")
source = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
current = source.current
NAMES = source.NAMES


def write(name, rows):
    with (HERE / name).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(split, data, verified):
    m1, aggregate = current.originals(data)
    y = data["labels"]
    counts, offsets = data["counts"], data["offsets"]
    q = torch.from_numpy
    cfp, oct_mean, route = map(q, (data["f"], data["mean_oct"], data["g"]))
    with torch.inference_mode():
        mean = (torch.stack((cfp, oct_mean), dim=1) * route.unsqueeze(-1)).sum(1).numpy()
    dual = counts == 3
    pure3 = np.where(dual[:, None], mean, aggregate)
    metrics = [dict(split=split, N=int(verified.sum()), **current.scores(name, arr[verified], m1[verified], y[verified]))
               for name, arr in [("module1", m1), ("original_aggregation", aggregate), ("mean_only_for_K3_diagnostic", pure3)]]
    details = []
    for i in np.flatnonzero(verified & dual):
        lo, hi = offsets[i:i+2]
        slices = data["slice_scores"][lo:hi].astype(np.float64)
        centered = slices - slices.mean(axis=1, keepdims=True)
        order = np.argsort(centered, axis=0, kind="stable")[1]
        residual = np.median(centered, axis=0) - centered.mean(axis=0)
        weights = data["g"][i]
        raw_mean = data["mean_oct"][i]
        d = lambda x: float(x[2]) - float(x[3])
        np.testing.assert_allclose(aggregate[i] - mean[i], weights[1] * residual, rtol=0, atol=2e-6)
        med_class, mean_class = aggregate[i].argmax(), mean[i].argmax()
        post_gap = np.sort(aggregate[i])[-1] - np.sort(aggregate[i])[-2]
        details.append(dict(split=split, record_id=data["ids"][i], truth=NAMES[y[i]],
            module1_pred=NAMES[m1[i].argmax()], mean_pred=NAMES[mean_class], median_pred=NAMES[med_class],
            median_changed_prediction=bool(med_class != mean_class),
            median_repaired=bool(mean_class != y[i] == med_class),
            median_harmed=bool(mean_class == y[i] != med_class),
            route_cfp=float(weights[0]), route_oct=float(weights[1]),
            cfp_margin_weighted=float(weights[0]) * d(data["f"][i]),
            oct_mean_margin_weighted=float(weights[1]) * d(raw_mean),
            fused_m1_margin=d(m1[i]), fused_mean_margin=d(mean[i]), fused_median_margin=d(aggregate[i]),
            fused_median_margin_shift=d(aggregate[i]) - d(mean[i]), median_top1_runnerup_gap=float(post_gap),
            marginal_median_of_paired_votes=float(np.median(slices[:, 2] - slices[:, 3])),
            **{f"slice_{j+1}_margin": d(z) for j, z in enumerate(slices)},
            **{f"median_source_slice_{label}": int(j) + 1 for label, j in zip(NAMES, order)},
            **{f"OCT_correction_{label}": float(value) for label, value in zip(NAMES, residual)}))
    changes = [r for r in details if r["median_changed_prediction"]]
    summary = dict(split=split, all_rows=int(verified.sum()), K3=len(details), median_changed=len(changes),
                   median_repaired=sum(r["median_repaired"] for r in changes),
                   median_harmed=sum(r["median_harmed"] for r in changes),
                   changed_wrong_label=sum(not (r["median_repaired"] or r["median_harmed"]) for r in changes))
    return details, metrics, summary


def main():
    source.paths()
    for name, expected in {"run.py": "f7ffa08ba70b8c90d9650c2342e509e56918dbf8b1847d243ac96f4d0d3df6cb",
                           "aggregator.py": "d13d8bbf5cfb8b3d64d845e98b2ac9d4331916f9c8cc736959f4b78a6a73a0d3"}.items():
        source.pin(PRIOR / name, expected)
    t, verified = source.train_data()
    dev, devname = source.eval_inputs("val")
    test, testname = source.eval_inputs("test")
    details, metrics, summaries = [], [], []
    for name, data, use in [("verified_training_subset", t, verified),
                            (devname, dev, np.ones(len(dev["ids"]), dtype=bool)),
                            (testname, test, np.ones(len(test["ids"]), dtype=bool))]:
        d, m, s = audit(name, data, use)
        details.extend(d); metrics.extend(m); summaries.append(s)
    control = PRIOR / "formal_test_metrics.csv"
    source.pin(control)
    hist = {r["variant"]: r for r in source.read_csv(control)}
    for row in metrics:
        if row["split"] == testname and row["variant"] in ("module1", "original_aggregation"):
            original = hist["module1" if row["variant"] == "module1" else "old_aggregate"]
            assert all(row[k] == float(original[k]) for k in ("correct", *source.METRICS))
    source.pin(HERE / "attribute.py")
    inputs = source.source_snapshot()
    write("K3_summary.csv", summaries)
    write("K3_records.csv", details)
    write("K3_label_changes.csv", [r for r in details if r["median_changed_prediction"]])
    write("overall_metrics.csv", metrics)
    with (HERE / "receipt.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(summaries=summaries, inputs=inputs, retrospective=True, parameter_updates=0,
                       new_model_forward_calls=0, no_rule_fit=True), stream, ensure_ascii=False, indent=2)
    print(json.dumps(summaries, ensure_ascii=False))


if __name__ == "__main__":
    main()
