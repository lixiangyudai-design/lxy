"""Screen one global strength on train/development and replay only a locked pass."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

from median_strength import scale_median_residual

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "module2_aggregation_flip_corroboration_20261130"
PINNED = {
    "run.py": "f7ffa08ba70b8c90d9650c2342e509e56918dbf8b1847d243ac96f4d0d3df6cb",
    "aggregator.py": "d13d8bbf5cfb8b3d64d845e98b2ac9d4331916f9c8cc736959f4b78a6a73a0d3",
}
for path, digest in PINNED.items():
    assert hashlib.sha256((PRIOR / path).read_bytes()).hexdigest() == digest
sys.path.insert(0, str(PRIOR))
spec = importlib.util.spec_from_file_location("frozen_module2_cache_reader", PRIOR / "run.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
current = previous.current


def write_csv(name, rows):
    with (HERE / name).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(name, value):
    with (HERE / name).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)


def evaluate(data, split, alphas, valid):
    single, original = current.originals(data)
    gold = data["labels"]
    q = torch.from_numpy
    counts = q(data["counts"])
    native_mean = q(data["mean_oct"])
    cfp = q(data["f"])
    route = q(data["g"]).unsqueeze(-1)
    offsets = data["offsets"]
    bags = [q(data["slice_scores"][lo:hi]) for lo, hi in zip(offsets[:-1], offsets[1:])]
    outputs = {None: single}
    with torch.inference_mode():
        raw_corrected = current.CenteredMedianEvidence()(native_mean, bags)
        for alpha in alphas:
            scaled = scale_median_residual(native_mean, raw_corrected, counts, alpha)
            outputs[alpha] = (torch.stack((cfp, scaled), dim=1) * route).sum(1).numpy()
    if 1.0 in outputs:
        assert np.array_equal(outputs[1.0], original)
    if 0.0 in outputs:
        mean_trace = (torch.stack((cfp, native_mean), dim=1) * route).sum(1).numpy()
        assert np.array_equal(outputs[0.0], mean_trace)
    baseline = outputs.get(1.0, original)
    summary, changes = [], []
    for alpha, logits in outputs.items():
        if alpha is not None:
            assert np.array_equal(logits[data["counts"] <= 2], original[data["counts"] <= 2])
        name = "module1" if alpha is None else f"alpha_{alpha:.2f}"
        metrics = current.scores(name, logits[valid], single[valid], gold[valid])
        summary.append(dict(cohort=split, N=int(valid.sum()), alpha=alpha, **metrics))
        pred = logits.argmax(1)
        orig = baseline.argmax(1)
        for i in np.flatnonzero(valid & (pred != orig)):
            changes.append(dict(cohort=split, variant=name, record_id=data["ids"][i],
                               label=previous.NAMES[gold[i]], oct_count=int(data["counts"][i]),
                               original_prediction=previous.NAMES[orig[i]], candidate_prediction=previous.NAMES[pred[i]],
                               original_correct=bool(orig[i] == gold[i]), candidate_correct=bool(pred[i] == gold[i])))
    return summary, changes


def checks(candidate, base, strict):
    a, b = (candidate["Macro_F1"], candidate["mS2"]), (base["Macro_F1"], base["mS2"])
    two_metrics = all(x > y for x, y in zip(a, b)) if strict else all(x >= y for x, y in zip(a, b))
    return two_metrics and candidate["correct"] >= base["correct"] and candidate["mAP"] > base["mAP"]


def verify_previous_endpoints(rows, split):
    historical_path = PRIOR / ("screen_metrics.csv" if split != "formal_test79" else "formal_test_metrics.csv")
    previous.pin(historical_path)
    historical = {r["variant"]: r for r in previous.read_csv(historical_path) if r["cohort"] == split}
    for row in rows:
        if row["alpha"] in (None, 1.0):
            ref = historical["module1" if row["alpha"] is None else "old_aggregate"]
            assert all(row[k] == float(ref[k]) for k in ("correct", *previous.METRICS))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("screen", "test"))
    args = parser.parse_args()
    locks = {name: previous.pin(HERE / name) for name in ("run.py", "protocol.json", "median_strength.py")}
    protocol = current.read(HERE / "protocol.json")
    alphas = protocol["alpha_values"]
    previous.paths()
    for name, sha in PINNED.items():
        previous.pin(PRIOR / name, sha)
    if args.stage == "screen":
        train, valid = previous.train_data()
        tr, _ = evaluate(train, "verified_training_subset", alphas, valid)
        dev, name = previous.eval_inputs("val")
        assert set(dev["ids"]).isdisjoint(train["ids"])
        de, changes = evaluate(dev, name, alphas, np.ones(len(dev["ids"]), dtype=bool))
        verify_previous_endpoints(tr, "verified_training_subset")
        verify_previous_endpoints(de, name)
        evidence = []
        for t, d in zip(tr[1:], de[1:]):
            assert t["alpha"] == d["alpha"]
            evidence.append(dict(alpha=d["alpha"], passes_train=checks(t, tr[0], strict=False),
                                 passes_development=checks(d, de[0], strict=True)))
        accepted = [d for d, e in zip(de[1:], evidence) if d["alpha"] < 1 and e["passes_train"] and e["passes_development"]]
        picked = max(accepted, key=lambda d: (d["Macro_F1"], d["mS2"], d["mAP"], d["alpha"])) if accepted else None
        write_csv("screen_metrics.csv", tr + de)
        write_csv("screening_checks.csv", evidence)
        if changes:
            write_csv("development_prediction_changes.csv", changes)
        state = dict(locked_alpha=None if picked is None else picked["alpha"], test_cache_read=False,
                     training_rows=int(valid.sum()), excluded_training_rows=int((~valid).sum()),
                     model_forward_calls=0, training_updates=0, locks=locks, inputs=previous.source_snapshot())
        write_json("screen_receipt.json", state)
        print(json.dumps({"screening": evidence, "locked_alpha": state["locked_alpha"]}))
    else:
        state = current.read(HERE / "screen_receipt.json")
        alpha = state["locked_alpha"]
        assert state["locks"] == locks and alpha is not None and alpha in alphas and alpha < 1.0
        test, name = previous.eval_inputs("test")
        results, changes = evaluate(test, name, (1.0, alpha), np.ones(len(test["ids"]), dtype=bool))
        verify_previous_endpoints(results, name)
        write_csv("formal_test_metrics.csv", results)
        if changes:
            write_csv("formal_test_prediction_changes.csv", changes)
        write_json("formal_test_receipt.json", dict(alpha=alpha, passed=checks(results[-1], results[0], strict=True),
                            previously_used_test=True, locks=locks, training_updates=0, model_forward_calls=0,
                            inputs=previous.source_snapshot()))
        print(json.dumps(results))


if __name__ == "__main__":
    main()
