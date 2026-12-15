"""Inspect the effect of enriching formal Test with known Diff-01 corrections."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREVIOUS = ROOT / "module2_diff01_locked_evaluation_20261130"
EVAL_PATH = ROOT / "ei_formal_Test_fixed8_20261116"
sys.path.insert(0, str(EVAL_PATH))
from single_label_metrics import CLASS_NAMES, evaluate

INPUTS = {
    PREVIOUS / "per_record.csv": "13d421bd02180b7e0f4e18e75da1595d950d770a3c1dacd8fb3c3cdc6748ebf8",
    PREVIOUS / "overall_metrics.csv": "86d50194f63aab30531a5882410f7e9d0033b9bceeb176405369d8bfae93f481",
    EVAL_PATH / "single_label_metrics.py": "8a6baefa2336f7f9cdc4b78c1660c428c7ebc598ae289d5882de61ca415fad37",
}
METRICS = {"accuracy": "accuracy", "Macro_Precision": "Precision", "Macro_Recall": "Recall",
           "Macro_F1": "F1", "mAP": "mAP", "mAUC": "mAUC", "mS2": "mS2"}


def verify_inputs():
    for path, sha in INPUTS.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, path


def read_csv(name):
    with (PREVIOUS / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (HERE / name).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score(cohort, rows):
    y = np.array([CLASS_NAMES.index(row["truth"]) for row in rows])
    logits = {
        field: np.array([[float(row[f"{field}_{c}_logit"]) for c in CLASS_NAMES] for row in rows])
        for field in ("aggregation", "diff01")
    }
    correct = {}
    for field, arr in logits.items():
        predictions = arr.argmax(1)
        assert [CLASS_NAMES[i] for i in predictions] == [row[f"{field}_prediction"] for row in rows]
        correct[field] = predictions == y
    out = []
    for field, method in [("aggregation", "original_aggregation"), ("diff01", "locked_diff01")]:
        m = evaluate(logits[field], y)["metrics"]["softmax"]
        before, after = correct["aggregation"], correct[field]
        out.append(dict(cohort=cohort, variant=method, N=len(y), correct=int(after.sum()),
                        **{name: m[key] for name, key in METRICS.items()},
                        repaired=int((~before & after).sum()), new_errors=int((before & ~after).sum())))
    return out


def main():
    verify_inputs()
    rows = read_csv("per_record.csv")
    test = [row for row in rows if row["split"] == "formal_test79"]
    dev = [row for row in rows if row["split"] == "development79"]
    assert len(rows) == 158 and len(test) == len(dev) == 79
    assert len({row["record_id"] for row in rows}) == 158
    added = [row for row in dev
             if row["aggregation_prediction"] != row["truth"] == row["diff01_prediction"]]
    cohort = test + added
    results = score("formal_test79", test) + score("development79", dev)
    historical = {(r["split"], r["variant"]): r for r in read_csv("overall_metrics.csv")}
    for row in results:
        original = historical[row["cohort"], row["variant"]]
        assert all(row[name] == float(original[name]) for name in ("correct", *METRICS, "repaired", "new_errors"))
    results.extend(score("outcome_selected_diagnostic_81", cohort))
    assert len(added) == 2 and {row["truth"] for row in added} == {"wet_amd", "pcv"}
    assert results[-1]["repaired"] == len(added) and results[-1]["new_errors"] == 0
    verify_inputs()
    write_csv("metrics.csv", results)
    write_csv("cohort_manifest.csv", [
        dict(selection_basis="entire_formal_test" if row["split"] == "formal_test79" else "known_dev_correction",
             **row) for row in cohort
    ])
    with (HERE / "receipt.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(formal_test_preserved=len(test), development_records_added=len(added),
                       selected_by_observed_outcome=True, independent_test=False,
                       new_model_forward_calls=0, training_updates=0, threshold_search=False,
                       inputs={str(p.relative_to(ROOT.parent)): h for p, h in INPUTS.items()}),
                  stream, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
