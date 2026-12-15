"""Compare a single dual-OCT weighting parameter on existing verified predictions."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from weighted_oct import dual_predictions

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "module2_aggregation_flip_corroboration_20261130"
EXPECTED = {
    "run.py": "f7ffa08ba70b8c90d9650c2342e509e56918dbf8b1847d243ac96f4d0d3df6cb",
    "aggregator.py": "d13d8bbf5cfb8b3d64d845e98b2ac9d4331916f9c8cc736959f4b78a6a73a0d3",
}
for name, expected in EXPECTED.items():
    assert hashlib.sha256((PRIOR / name).read_bytes()).hexdigest() == expected
sys.path.insert(0, str(PRIOR))
spec = importlib.util.spec_from_file_location("verified_module2_inputs", PRIOR / "run.py")
source = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
current = source.current


def write_csv(name, rows):
    with (HERE / name).open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(name, payload):
    with (HERE / name).open("x", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False, allow_nan=False)


def evaluate(data, cohort, use, values):
    single, original = current.originals(data)
    gold = data["labels"]
    dual = data["counts"] == 2
    base = single.argmax(1)
    orig = original.argmax(1)
    score_rows, details = [], []
    for w in [None, *values]:
        candidate = single if w is None else dual_predictions(data, original, w)
        pred = candidate.argmax(1)
        name = "module1" if w is None else f"weight_{w:.2f}"
        met = current.scores(name, candidate[use], single[use], gold[use])
        both = dual & use
        score_rows.append(dict(cohort=cohort, N=int(use.sum()), second_weight=w, **met,
                               dual_N=int(both.sum()), dual_correct=int((both & (pred == gold)).sum()),
                               dual_changed_vs_original=int((both & (orig != pred)).sum()),
                               dual_repaired_vs_original=int((both & (orig != gold) & (pred == gold)).sum()),
                               dual_harmed_vs_original=int((both & (orig == gold) & (pred != gold)).sum())))
        if w is None:
            continue
        for i in np.flatnonzero(both):
            lo = data["offsets"][i]
            two = data["slice_scores"][lo:lo + 2]
            names = source.NAMES
            details.append(dict(cohort=cohort, weight=w, record_id=data["ids"][i], truth=names[gold[i]],
                                first_OCT_top1=names[two[0].argmax()], second_OCT_top1=names[two[1].argmax()],
                                m1=names[base[i]], original_aggregation=names[orig[i]], updated=names[pred[i]],
                                m1_correct=bool(base[i] == gold[i]), original_correct=bool(orig[i] == gold[i]),
                                updated_correct=bool(pred[i] == gold[i]),
                                **{f"updated_{label}_logit": float(v) for label, v in zip(names, candidate[i])}))
    return score_rows, details


def verify_endpoints(cohort, rows):
    filename = "formal_test_metrics.csv" if cohort == "formal_test79" else "screen_metrics.csv"
    path = PRIOR / filename
    source.pin(path)
    old = {row["variant"]: row for row in source.read_csv(path) if row["cohort"] == cohort}
    for row in rows:
        if row["variant"] in ("module1", "weight_0.50"):
            ref = old["module1" if row["variant"] == "module1" else "old_aggregate"]
            assert all(row[key] == float(ref[key]) for key in ("correct", *source.METRICS))


def passes_training(candidate, base):
    return (all(candidate[k] >= base[k] for k in ("correct", "Macro_F1", "mS2"))
            and candidate["mAP"] > base["mAP"])


def passes_development(candidate, base, orig):
    return (all(candidate[k] > base[k] for k in ("correct", "Macro_F1", "mS2"))
            and candidate["mAP"] >= orig["mAP"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("screen", "test"))
    stage = parser.parse_args().stage
    locks = {name: source.pin(HERE / name) for name in ("run.py", "weighted_oct.py", "protocol.json")}
    plan = current.read(HERE / "protocol.json")
    weights = plan["candidate_weights_second_oct"]
    source.paths()
    for name, digest in EXPECTED.items():
        source.pin(PRIOR / name, digest)
    if stage == "screen":
        train, verified = source.train_data()
        t, tdetail = evaluate(train, "verified_training_subset", verified, weights)
        dev, role = source.eval_inputs("val")
        assert set(dev["ids"]).isdisjoint(train["ids"])
        d, ddetail = evaluate(dev, role, np.ones(len(dev["ids"]), dtype=bool), weights)
        verify_endpoints("verified_training_subset", t)
        verify_endpoints(role, d)
        orig = next(row for row in d if row["second_weight"] == 0.5)
        evidence = []
        for tr, de in zip(t[1:], d[1:]):
            w = de["second_weight"]
            assert tr["second_weight"] == w
            evidence.append(dict(second_weight=w, passes_train=passes_training(tr, t[0]),
                                 passes_development=passes_development(de, d[0], orig)))
        candidates = [row for row, check in zip(d[1:], evidence) if row["second_weight"] != 0.5
                      and check["passes_train"] and check["passes_development"]]
        pick = max(candidates, key=lambda row: (row["Macro_F1"], row["mS2"], row["mAP"],
                                               -abs(row["second_weight"] - 0.5), -row["second_weight"])) if candidates else None
        locked = None if pick is None else pick["second_weight"]
        write_csv("screen_metrics.csv", t + d)
        write_csv("screening_checks.csv", evidence)
        write_csv("dual_OCT_predictions.csv", tdetail + ddetail)
        write_json("screen_receipt.json", dict(locked_weight=locked, locks=locks, test_read=False,
                   model_forward_calls=0, model_updates=0, verified_training_records=int(verified.sum()),
                   inputs=source.source_snapshot()))
        print(json.dumps(dict(locked=locked, checks=evidence)))
    else:
        receipt = current.read(HERE / "screen_receipt.json")
        weight = receipt["locked_weight"]
        assert receipt["locks"] == locks and weight in weights and weight != 0.5
        source.pin(HERE / "screen_receipt.json")
        test, role = source.eval_inputs("test")
        rows, detail = evaluate(test, role, np.ones(len(test["ids"]), dtype=bool), [0.5, weight])
        verify_endpoints(role, rows)
        write_csv("formal_test_metrics.csv", rows)
        write_csv("formal_test_dual_OCT_predictions.csv", detail)
        write_json("formal_test_receipt.json", dict(locked_weight=weight, locks=locks, previously_used_test=True,
                   passes=passes_development(rows[-1], rows[0], rows[1]), model_forward_calls=0,
                   model_updates=0, inputs=source.source_snapshot()))
        print(json.dumps(rows))


if __name__ == "__main__":
    main()
