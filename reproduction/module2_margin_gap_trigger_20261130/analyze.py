"""Compare one train-calibrated margin-gap trigger with the fixed fallback."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
PILOT = REPRO / "module2_diff01_pilot_20261130"
MATRIX = REPRO / "ei_improved_three_module_factorial_20261130"
MODULE1 = REPRO / "msra_extra_oct_selector_formal_20261128"
sys.path.insert(0, str(PILOT))
import fit_and_score as previous

NAMES = previous.shared.CLASS_NAMES
METRICS = ("accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1", "mAP", "mAUC", "mS2")
INPUTS = {}


def pin(path, expected=None):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert expected is None or actual == expected, path
    INPUTS[path] = actual


def table(name, rows):
    with (HERE / name).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_annotation(split, data, source):
    path = REPRO.parent / f"datasplit/mmc-amd_{split}/anno.txt"
    pin(path, source["annotation_SHA256"][split])
    labels = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            record_id, label = line.rsplit("\t", 1)
            assert labels.setdefault(record_id, label) == label
    assert len(data["ids"]) == len(set(data["ids"])) == len(labels)
    assert {record: NAMES[y] for record, y in zip(data["ids"], data["labels"])} == labels
    if split == "val":
        assert data["ids"].tolist() == list(labels)
    for record, count in zip(data["ids"], data["counts"]):
        assert len(record.split(",", 1)[1].split()) == count


def predict(data):
    alternative, aggregate = previous.originals(data)
    truth = data["labels"]
    a, b = alternative.argmax(1), aggregate.argmax(1)
    assert np.isfinite(alternative).all() and np.isfinite(aggregate).all()
    assert np.isfinite(data["slice_scores"]).all()
    assert np.array_equal(np.diff(data["offsets"]), data["counts"])
    assert data["offsets"][0] == 0 and data["offsets"][-1] == len(data["slice_scores"])
    dual = data["counts"] == 2
    observed = np.flatnonzero(dual)
    pairs = data["slice_scores"][data["offsets"][observed, None] + np.arange(2)]
    targets = np.sort(pairs.argmax(2), axis=1)
    distinct_top = np.zeros(len(truth), dtype=bool)
    distinct_top[observed] = (targets == [2, 3]).all(1)
    margin = np.full((len(truth), 2), np.nan)
    margin[observed] = pairs[..., 2].astype(np.float64) - pairs[..., 3].astype(np.float64)
    gap = np.abs(margin[:, 0] - margin[:, 1])
    disagree = a != b
    eligible = dual & disagree & np.isin(a, (2, 3)) & np.isin(b, (2, 3))
    return {
        "alternative": alternative, "aggregate": aggregate, "truth": truth,
        "a": a, "b": b, "dual": dual, "margin": margin, "gap": gap,
        "disagree": disagree, "eligible": eligible, "old": eligible & distinct_top,
        "gain": (a == truth).astype(int) - (b == truth).astype(int),
    }


def score(result, mask, rows=slice(None)):
    aggregate = result["aggregate"][rows]
    alternative = result["alternative"][rows]
    return previous.scores(
        "selection", np.where(mask[rows, None], alternative, aggregate),
        aggregate, result["truth"][rows],
    )


def select(result, rows):
    allowed = result["eligible"].copy()
    allowed[~rows] = False
    original = score(result, np.zeros_like(allowed), rows)
    thresholds = sorted(np.unique(result["gap"][allowed]), reverse=True)
    audit = []
    for threshold in thresholds:
        trigger = allowed & (result["gap"] >= threshold)
        metric = score(result, trigger, rows)
        net = metric["repaired"] - metric["new_errors"]
        qualifies = net > 0 and all(metric[k] >= original[k] for k in ("Macro_F1", "mAP"))
        audit.append(dict(threshold=float(threshold), triggers=int(trigger.sum()), net=net,
                          qualifies=bool(qualifies), **{k: metric[k] for k in (*METRICS, "repaired", "new_errors")}))
    qualifying = [row for row in audit if row["qualifies"]]
    if not qualifying:
        return None, audit
    best = max(qualifying, key=lambda row: (row["net"], -row["new_errors"], row["threshold"]))
    return best["threshold"], audit


def apply_gap(result, threshold):
    if threshold is None:
        return np.zeros_like(result["eligible"])
    return result["eligible"] & (result["gap"] >= threshold)


def main():
    protocol = previous.read(HERE / "protocol.json")
    assert list(NAMES) == protocol["class_order"]
    for relative, digest in protocol["source_pins"].items():
        pin(REPRO / relative, digest)
    pilot = previous.read(PILOT / "protocol.json")
    for key, digest in pilot["input_sha256s"].items():
        if key not in {"module1_protocol", "module1_coefficients", "dev79"}:
            pin(REPRO / key, digest)
    pin(MODULE1 / "coefficients.npz", pilot["input_sha256s"]["module1_coefficients"])
    pin(MODULE1 / "frozen_selector.py")
    for key, digest in previous.read(PILOT / "verified_remote/SHA256.json").items():
        pin(PILOT / "verified_remote" / key, digest)
    pin(MATRIX / "score_matrix.py")
    pin(REPRO / "ei_dsmil_patch_interface_20261108/median_readout.py")
    pin(REPRO / "ei_formal_Test_fixed8_20261116/single_label_metrics.py")

    source = previous.read(MODULE1 / "test_protocol.json")
    train, _ = previous.selected_train(pilot)
    verify_annotation("train", train, source)
    tr = predict(train)
    base_controls = tr["dual"] & ~train["rank_chosen"]
    assert np.array_equal(tr["aggregate"][base_controls], train["base_agg_reference"][base_controls])
    assert len(train["ids"]) == 610 and tr["old"].sum() == 5
    assert (tr["gain"][tr["old"]] == 1).sum() == 2 and (tr["gain"][tr["old"]] == -1).sum() == 3
    threshold, thresholds = select(tr, np.ones(len(train["ids"]), dtype=bool))
    table("training_thresholds.csv", thresholds)
    loo = []
    for i in np.flatnonzero(tr["eligible"]):
        fit = np.ones(len(tr["truth"]), dtype=bool)
        fit[i] = False
        cut, _ = select(tr, fit)
        active = apply_gap(tr, cut)[i]
        loo.append(dict(record_id=train["ids"][i], threshold=cut, active=bool(active),
                        hypothetical_delta=int(tr["gain"][i]), actual_delta=int(tr["gain"][i]) if active else 0))
    table("training_leave_one_out.csv", loo)
    (HERE / "locked_threshold.json").write_text(
        json.dumps({"threshold": threshold, "source": "training610 only", "fit_rows": int(tr["eligible"].sum())}, indent=2),
        encoding="utf-8",
    )

    cache = MATRIX / "verified_remote/development79.npz"
    pin(cache, pilot["input_sha256s"]["dev79"])
    packed = previous.arrays(cache, pilot["input_sha256s"]["dev79"])
    dev = previous.shared.branch(packed, True)
    dev.update(ids=packed["ids"], labels=packed["labels"])
    verify_annotation("val", dev, source)
    assert len(dev["ids"]) == 79 and not set(train["ids"]).intersection(dev["ids"])
    de = predict(dev)
    assert de["old"].sum() == 2 and np.all(de["gain"][de["old"]] == 1)
    prev = REPRO / "module2_diff01_pilot_20261130/development_predictions.csv"
    pin(prev, "63ec9486e9ac3133fafd1380768f69a5491183c90f73cd9541e4683953d47c1e")
    with prev.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    assert dev["ids"].tolist() == [row["record_id"] for row in records]
    assert de["old"].tolist() == [row["eligible"] == "True" for row in records]

    coverage, detail, aggregate_metrics = [], [], []
    per_class = []
    for split, d, result in [("training610", train, tr), ("development79", dev, de)]:
        both = result["dual"]
        eligible = result["eligible"]
        fitted = apply_gap(result, threshold)
        for cohort, mask in [
            ("all_records", np.ones_like(both)), ("exactly_two_OCT", both),
            ("two_OCT_with_any_case_disagreement", both & result["disagree"]),
            ("two_OCT_with_PCV_wet_case_disagreement", eligible),
            ("old_guard", result["old"]), ("train_selected_gap_guard", fitted),
        ]:
            gain = result["gain"][mask]
            coverage.append(dict(split=split, cohort=cohort, records=int(mask.sum()),
                                 could_repair=int((gain == 1).sum()), could_harm=int((gain == -1).sum()),
                                 correct_change=int(gain.sum())))
        for name, mask in [("original_aggregation", np.zeros_like(both)),
                           ("old_fixed_fallback", result["old"]), ("gap_rule", fitted),
                           ("all_case_disagreements_diagnostic", eligible)]:
            metrics = score(result, mask)
            metrics["variant"] = name
            aggregate_metrics.append(dict(split=split, triggers=int(mask.sum()), **metrics))
            a, b, y = result["a"], result["b"], result["truth"]
            pred = np.where(mask, a, b)
            for i, cname in enumerate(NAMES):
                cls = y == i
                per_class.append(dict(split=split, variant=name, class_name=cname, support=int(cls.sum()),
                                      recall=float((pred[cls] == i).mean())))
        for i in np.flatnonzero(both):
            detail.append(dict(split=split, record_id=d["ids"][i], truth=NAMES[result["truth"][i]],
                               aggregate=NAMES[result["b"][i]], fallback=NAMES[result["a"][i]],
                               slice1_PCV_minus_wet=float(result["margin"][i, 0]),
                               slice2_PCV_minus_wet=float(result["margin"][i, 1]),
                               margin_gap=float(result["gap"][i]), old_guard=bool(result["old"][i]),
                               case_disagreement=bool(eligible[i]), new_guard=bool(fitted[i]),
                               fallback_correctness_delta=int(result["gain"][i])))
    table("fallback_coverage.csv", coverage)
    table("dual_oct_per_record.csv", detail)
    table("metrics.csv", aggregate_metrics)
    table("class_recall.csv", per_class)
    before = next(row for row in aggregate_metrics if row["split"] == "development79" and row["variant"] == "old_fixed_fallback")
    after = next(row for row in aggregate_metrics if row["split"] == "development79" and row["variant"] == "gap_rule")
    base = next(row for row in aggregate_metrics if row["split"] == "development79" and row["variant"] == "original_aggregation")
    historical = (REPRO / "module2_diff01_pilot_20261130/overall_metrics.csv")
    pin(historical, "ecf72f5f809da321b966510d57f30db9ddcdc57a8363060d8364876eb3ce9208")
    with historical.open(encoding="utf-8-sig", newline="") as stream:
        old_metrics = {row["variant"]: row for row in csv.DictReader(stream)}
    for audit_row, key in [(before, "always_revert_on_conflict"), (base, "aggregate")]:
        assert all(audit_row[k] == float(old_metrics[key][k]) for k in ("correct", *METRICS))
    def recalls(variant):
        return [row["recall"] for row in per_class if row["split"] == "development79" and row["variant"] == variant]
    checks = dict(threshold_selected=threshold is not None, improved_vs_aggregate=after["correct"] > base["correct"],
                  old_correct_count_preserved=after["correct"] >= before["correct"],
                  old_macro_f1_preserved=after["Macro_F1"] >= before["Macro_F1"],
                  old_map_preserved=after["mAP"] >= before["mAP"],
                  old_new_errors_preserved=after["new_errors"] <= before["new_errors"],
                  old_class_recall_preserved=bool((np.array(recalls("gap_rule")) >= recalls("old_fixed_fallback")).all()))
    for path, expected in INPUTS.copy().items():
        pin(path, expected)
    receipt = dict(test_read=False, model_forward_calls=0, parameter_updates=0, threshold=threshold,
                   outcome="PASS_EXPLORATORY" if all(checks.values()) else "DO_NOT_PROMOTE",
                   development_checks=checks, train_loo_triggers=sum(row["active"] for row in loo),
                   train_loo_corrections=sum(row["actual_delta"] == 1 for row in loo),
                   train_loo_new_errors=sum(row["actual_delta"] == -1 for row in loo),
                   inputs={str(path.relative_to(REPRO.parent)): h for path, h in INPUTS.items()})
    (HERE / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print({k: v for k, v in receipt.items() if k != "inputs"})


if __name__ == "__main__":
    main()
