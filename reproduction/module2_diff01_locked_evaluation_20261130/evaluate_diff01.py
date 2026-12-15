"""Replay the frozen Diff-01 selector using existing model outputs."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
PILOT = REPRO / "module2_diff01_pilot_20261130"
FIXED = REPRO / "module2_fixed_dual_conflict_test_20261130"
EXPORT = REPRO / "ei_improved_three_module_factorial_20261130/verified_remote"
SOURCE = REPRO / "msra_extra_oct_selector_formal_20261128"
sys.path.insert(0, str(PILOT))
import fit_and_score as pilot

NAMES = pilot.shared.CLASS_NAMES
METRICS = ("accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1", "mAP", "mAUC", "mS2")
HASHES = {}


def pin(path, digest=None):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest is None or actual == digest, path
    HASHES[path] = actual


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, values):
    with (HERE / name).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def frozen_head(coefficients):
    head = pilot.model()
    scaler, ridge = head.steps[0][1], head.steps[1][1]
    scaler.mean_ = np.array(coefficients["scaler_mean"])
    scaler.scale_ = np.array(coefficients["scaler_scale"])
    ridge.coef_ = np.array(coefficients["weights"])
    ridge.intercept_ = coefficients["intercept"]
    scaler.n_features_in_ = ridge.n_features_in_ = 2
    assert np.isfinite(scaler.mean_).all() and np.all(scaler.scale_ > 0)
    assert np.isfinite(ridge.coef_).all() and np.isfinite(ridge.intercept_)
    return head


def main():
    protocol = pilot.read(HERE / "protocol.json")
    for path, hash_value in protocol["pinned_files"].items():
        pin(REPRO / path, hash_value)
    receipt = pilot.read(PILOT / "receipt.json")
    pin(PILOT / "protocol.json", receipt["fit_protocol_sha256"])
    historical = pilot.read(FIXED / "receipt.json")
    source = pilot.read(SOURCE / "test_protocol.json")
    completed = pilot.read(EXPORT / "completed.json")
    assert completed["optimizer_updates"] == 0 and completed["model_state_unchanged"]
    assert completed["dev_module1_exact"] and historical["diff01_head_enabled"] is False
    previous_dev = rows(PILOT / "development_predictions.csv")
    previous_fixed = rows(FIXED / "per_record.csv")
    for name in ("score_matrix.py", "../ei_dsmil_patch_interface_20261108/median_readout.py",
                 "../ei_formal_Test_fixed8_20261116/single_label_metrics.py"):
        pin((EXPORT.parent / name).resolve())

    head = frozen_head(receipt["coefficients"])
    metrics, details, class_metrics = [], [], []
    summary, rosters = {}, {}
    for split, key in protocol["data"].items():
        cache = EXPORT / (split + ".npz")
        digest = HASHES[cache]
        assert digest == completed["exports"][split]["SHA256"]
        pack = pilot.arrays(cache, digest)
        anno = REPRO.parent / f"datasplit/mmc-amd_{key}/anno.txt"
        pin(anno, source["annotation_SHA256"][key])
        reference = [line.rsplit("\t", 1) for line in anno.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        y = pack["labels"]
        labels = [NAMES[i] for i in y]
        assert list(zip(pack["ids"], labels)) == [tuple(line) for line in reference]
        rosters[split] = set(pack["ids"])
        assert len(rosters[split]) == len(reference) == 79
        assert np.array_equal(np.diff(pack["offsets"]), pack["counts"])
        data = pilot.shared.branch(pack, True)
        data["labels"] = y
        alternative, aggregate = pilot.originals(data)
        eligible, features, _, slice_predictions = pilot.examples(data, alternative, aggregate)
        historical_rows = [row for row in previous_fixed if row["split"] == split]
        assert pack["ids"].tolist() == [row["record_id"] for row in historical_rows]
        assert labels == [row["truth"] for row in historical_rows]
        assert eligible.tolist() == [row["triggered"] == "True" for row in historical_rows]
        for name, logits in [("module1", alternative), ("aggregate", aggregate)]:
            logged = [[float(row[f"{name}_{k}_logit"]) for k in NAMES] for row in historical_rows]
            assert np.array_equal(logits, logged), name
        scores = np.full(len(y), np.nan)
        if eligible.any():
            scores[eligible] = head.predict(features[eligible])
            assert np.isfinite(scores[eligible]).all()
        take = eligible & (scores > 0)
        diff01 = np.where(take[:, None], alternative, aggregate)
        fixed = np.where(eligible[:, None], alternative, aggregate)
        if key == "val":
            assert pack["ids"].tolist() == [row["record_id"] for row in previous_dev]
            assert np.array_equal(take, [row["head_selected_module1"] == "True" for row in previous_dev])
            saved_scores = [float(row["diff01_score"]) for row in previous_dev if row["eligible"] == "True"]
            assert np.array_equal(scores[eligible], saved_scores)
            previous_metrics = next(row for row in receipt["results"] if row["variant"] == "diff01")
            current = pilot.scores("diff01", diff01, aggregate, y)
            assert all(current[k] == previous_metrics[k] for k in ("correct", *METRICS))
        slice_conflict = np.array([sorted(values) == [2, 3] for values in slice_predictions])
        p, q = alternative.argmax(1), aggregate.argmax(1)
        disagreement = (p != q) & np.isin(p, (2, 3)) & np.isin(q, (2, 3))
        assert np.array_equal(eligible, slice_conflict & disagreement)
        for name, out, mask in [
            ("original_aggregation", aggregate, np.zeros_like(eligible)),
            ("fixed_fallback", fixed, eligible),
            ("locked_diff01", diff01, take),
        ]:
            metrics.append(dict(split=split, reverts=int(mask.sum()), **pilot.scores(name, out, aggregate, y)))
            result = pilot.shared.evaluate(out, y)["metrics"]["softmax"]
            for i, label in enumerate(NAMES):
                cm = result["confusion_matrix"][i]
                class_metrics.append(dict(split=split, variant=name, class_name=label, N=sum(cm), correct=cm[i],
                                          Precision=result["class_precision"][i], Recall=result["recall"][i],
                                          F1=result["class_F1"][i], AP=result["class_AP"][i], AUC=result["class_AUC"][i],
                                          **{f"pred_{k}": x for k, x in zip(NAMES, cm)}))
        prediction = diff01.argmax(1)
        for i in range(len(y)):
            details.append(dict(split=split, record_id=pack["ids"][i], truth=labels[i],
                oct_count=int(data["counts"][i]), slice_predictions="|".join(NAMES[j] for j in slice_predictions[i]),
                slice_conflict=bool(slice_conflict[i]), case_disagreement=bool(disagreement[i]),
                eligible=bool(eligible[i]), diff01_score=float(scores[i]) if eligible[i] else "",
                reverted=bool(take[i]), aggregation_prediction=NAMES[q[i]], fallback_prediction=NAMES[p[i]],
                diff01_prediction=NAMES[prediction[i]],
                **{f"{prefix}_{k}_logit": float(value) for prefix, outputs in [
                    ("aggregation", aggregate), ("fallback", alternative), ("diff01", diff01)]
                   for k, value in zip(NAMES, outputs[i])}))
        summary[split] = dict(rows=len(y), dual_oct=int((data["counts"] == 2).sum()),
            slice_conflicts=int(slice_conflict.sum()), dual_case_disagreements=int(((data["counts"] == 2) & disagreement).sum()),
            evaluated_by_head=int(eligible.sum()), reverts=int(take.sum()), correct=int((prediction == y).sum()),
            equals_fixed=bool(np.array_equal(diff01, fixed)), equals_aggregate=bool(np.array_equal(diff01, aggregate)))
    assert rosters["development79"].isdisjoint(rosters["formal_test79"])
    for path, digest in HASHES.copy().items():
        pin(path, digest)
    write("overall_metrics.csv", metrics)
    write("per_record.csv", details)
    write("per_class_metrics.csv", class_metrics)
    with (HERE / "receipt.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(cohorts=summary, parameters_fitted=False, model_forward_calls=0, parameter_updates=0,
                       previously_used_test=True, patient_independence="UNKNOWN",
                       input_sha256={str(k.relative_to(REPRO.parent)): v for k, v in HASHES.items()}),
                  stream, indent=2, ensure_ascii=False)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
