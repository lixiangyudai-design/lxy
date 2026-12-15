"""Check margin-gated patch writeback and the reach of the frozen proposal."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parent
OLD_AUDIT = R / "module3_incremental_on_revised_module2_20261129/audit_incremental_module3.py"
PROTECT = R / "module3_preserve_module2_commits_20261129"
CURRENT = R / "ei_current_m12_previous_m3_20261130"
MATRIX = R / "ei_improved_three_module_factorial_20261130"
PINS = {}


def pin(path, expected=None):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert expected is None or actual == expected, str(path)
    PINS[path] = actual
    return path


spec = importlib.util.spec_from_file_location("archived_m3_audit", pin(
    OLD_AUDIT, "5447279dd3109d07a0f6a638f9e9d901107f2c53f15aa4b8bb2d17068f8b585f"))
archived = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archived)
sys.path.insert(0, str(PROTECT))
from protected_writeback import guarded_writeback

NAMES = archived.CLASSES
METRIC_KEYS = {"Accuracy": "accuracy", "Macro_Precision": "Precision", "Macro_Recall": "Recall",
               "Macro_F1": "F1", "mAP": "mAP", "mAUC": "mAUC", "mS2": "mS2"}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (HERE / name).open("x", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def save(name, payload):
    with (HERE / name).open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)


def historical_input(role, plan, anchor, par, guard, split, prior, expected_hashes):
    cal = role == "calibration97"
    root = archived.PATCH if cal else archived.HOLD
    desc = archived.read(pin(root / "server_results/export_complete.json"))
    assert desc["checkpoint_sha256"] == anchor["ei_checkpoint_sha256"] == plan["checkpoint_sha256"]
    assert desc["adapter_sha256"] == anchor["adapter_checkpoint_sha256"] == plan["adapter_sha256"]
    assert desc["frozen_state_SHA256"] == anchor["frozen_model_state_sha256"] == plan["frozen_state_sha256"]
    export = desc["exports"][role]
    path = root / "server_results" / export["path"]
    key = str(path.relative_to(R))
    assert expected_hashes[key] == export["sha256"]
    bag = archived.checked(pin(path, export["sha256"]), export["sha256"])
    if cal:
        basepath = archived.CAL / "calibration97.npz"
        digest = export["baseline_sha256"]
        assert expected_hashes[str(basepath.relative_to(R))] == digest
        z = archived.checked(pin(basepath, digest), digest)
    else:
        z = bag
    assert all(np.array_equal(z[k], bag[k]) for k in ("ids", "labels", "counts"))
    assert np.array_equal(np.diff(bag["offsets"]), bag["counts"])
    assert z["ids"].tolist() == split["calibration_ids" if cal else "development_ids"]
    assert len(set(z["ids"])) == (97 if cal else 122)
    base = archived.revise(guard, z, bag)
    committed = base.argmax(1) != z["base"].argmax(1)
    out = prepare(bag, base, z["labels"], z["ids"], committed, par)
    for key, logits in [("new_M2", base), ("M3_preserve_M2_commits", out["old"])]:
        reference = prior[(role, key)]
        score = archived.original.evaluate(logits, z["labels"])["metrics"]["softmax"]
        assert int(reference["correct"]) == int((logits.argmax(1) == z["labels"]).sum())
        assert all(score[inum] == float(reference[onum]) for inum, onum in [("F1", "macro_F1"), ("mAP", "mAP"), ("mAUC", "mAUC")])
    return out


def prepare(bag, base, y, ids, committed, params):
    proposed, _, confirmed, _ = archived.m3(bag, base, params)
    old, accepted = guarded_writeback(base, proposed, confirmed, committed)
    source, target = base.argmax(1), proposed.argmax(1)
    ix = np.arange(len(y))
    margin = proposed[ix, target] - proposed[ix, source]
    assert np.all(margin[accepted] > 0) and np.array_equal(old.argmax(1) != source, accepted)
    return dict(y=y, ids=ids, base=base, proposed=proposed, old=old, accepted=accepted,
                source=source, target=target, margin=margin)


def assess(role, data, cutoff):
    y, initial, target = (data[k] for k in ("y", "source", "target"))
    accepted = data["accepted"]
    chosen = accepted & (data["margin"] >= cutoff)
    final = np.where(chosen[:, None], data["proposed"], data["base"])
    assert np.array_equal(final[~chosen], data["base"][~chosen])
    old_repairs = accepted & (initial != y) & (target == y)
    old_harms = accepted & (initial == y) & (target != y)
    rows = []
    for label, logits in [("module2", data["base"]), ("old_m3", data["old"]), ("margin_guard", final)]:
        met = archived.original.evaluate(logits, y)["metrics"]["softmax"]
        counts = archived.summary(y, initial, logits.argmax(1))
        rows.append(dict(role=role, variant=label, N=len(y), **counts,
                         **{k: met[v] for k, v in METRIC_KEYS.items()},
                         PCV_to_wet=met["confusion_matrix"][2][3], wet_to_PCV=met["confusion_matrix"][3][2]))
    details = [dict(role=role, record_id=data["ids"][i], truth=NAMES[y[i]], original=NAMES[initial[i]],
                    proposal=NAMES[target[i]], post_margin=float(data["margin"][i]), gate_kept=bool(chosen[i]),
                    correction=bool(old_repairs[i]), harm=bool(old_harms[i])) for i in np.flatnonzero(accepted)]
    mechanism = dict(role=role, old_repairs=int(old_repairs.sum()), kept_repairs=int((chosen & old_repairs).sum()),
                     old_harms=int(old_harms.sum()), prevented_harms=int((~chosen & old_harms).sum()),
                     identical_to_old=bool(np.array_equal(final, data["old"])),
                     net_positive=rows[2]["correct"] > rows[0]["correct"],
                     f1_map_preserved=bool(all(rows[2][k] >= rows[0][k] for k in ("Macro_F1", "mAP"))))
    return rows, details, mechanism


def current_dev(log, params):
    path = pin(MATRIX / "verified_remote/development79.npz",
               "7b9d8d75369f8b884ed4204d3a8d0be9248abe47623363418409c7121e6f7df7")
    with np.load(path, allow_pickle=False) as values:
        pack = dict(values)
    ids, y, counts = pack["ids"], pack["labels"], pack["counts"]
    assert list(ids) == [r["record_id"] for r in log] and [NAMES[i] for i in y] == [r["truth"] for r in log]
    use = pack["m1_switched"]
    repeated = np.repeat(use, counts)
    bag = dict(counts=counts, offsets=pack["offsets"],
               maps=np.where(repeated[:, None, None], pack["rank_maps"], pack["base_maps"]),
               slice_scores=np.where(repeated[:, None], pack["rank_slice_scores"], pack["base_slice_scores"]))
    base = np.array([[float(r[f"current_M1_M2_{k}_logit"]) for k in NAMES] for r in log], dtype=np.float32)
    expected = [[float(r[f"current_M1_M2_previous_M3_{k}_logit"]) for k in NAMES] for r in log]
    changed = np.array([r["m2_bypass_commit"] == "True" for r in log])
    data = prepare(bag, base, y, ids, changed, params)
    assert np.array_equal(expected, data["old"])
    return data


def formal_coverage(records):
    rows = [r for r in records if r["split"] == "formal_test79"]
    assert len(rows) == len({r["record_id"] for r in rows}) == 79
    results = []
    for r in rows:
        base, truth = r["current_M1_M2_prediction"], r["truth"]
        proposed = r["m3_proposed"] == "True"
        if proposed:
            assert base in ("pcv", "wet_amd")
        target = {"pcv": "wet_amd", "wet_amd": "pcv"}[base] if proposed else ""
        results.append(dict(record_id=r["record_id"], truth=truth, base=base, proposed=target,
                            current_gate=r["m3_confirmed"], current_protection=r["m3_blocked_by_m2"],
                            current_applied=r["m3_applied"], could_repair=bool(proposed and target == truth != base),
                            could_harm=bool(proposed and target != truth == base)))
    proposals = [r for r in results if r["proposed"]]
    wrong = [r for r in results if r["base"] != r["truth"]]
    recoverable = sum(r["could_repair"] for r in proposals)
    right = len(rows) - len(wrong)
    return results, dict(module2_correct=right, errors=len(wrong), all_m3_proposals=len(proposals),
                         proposals_to_PCV=sum(r["proposed"] == "pcv" for r in proposals),
                         correct_proposals=recoverable, harmful_proposals=sum(r["could_harm"] for r in proposals),
                         existing_proposals_best_possible_correct=right+recoverable,
                         dry_errors=sum(r["truth"] == "dry_amd" for r in wrong),
                         wet_errors=sum(r["truth"] == "wet_amd" for r in wrong),
                         wet_predicted_PCV=sum(r["truth"] == "wet_amd" and r["base"] == "pcv" for r in wrong))


def main():
    pin(HERE / "verify.py")
    pin(HERE / "protocol.json")
    proof = archived.read(pin(PROTECT / "protection_receipt.json",
                              "a8cb14a5be12ab37d6c37e5059b074db2487d3afa30478b42bfd8c42616435aa"))
    pin(PROTECT / "protected_writeback.py", proof["rule_sha256"])
    prior = {(r["role"], r["condition"]): r for r in read_rows(pin(PROTECT / "metrics.csv",
              "fad2a098cfd9ec42dcaffd898b8c5df0eb5db0fdf343859116b278606cc2c09d"))}
    plan = archived.read(pin(archived.M2 / "locked_protocol.json",
                             "a55b448a0f05ae43292d10d319d4a6e3c6db4269b714f4711b8ccc9f18f2a901"))
    pin(archived.M2 / "scores_readout.py", plan["readout_sha256"])
    anchor, params = archived.verify_sources()
    split = archived.read(pin(archived.LOCK, anchor["split_sha256"]))
    for key, name in [("feature_code_sha256", "fit.py"), ("fit_sealed_sha256", "fit_sealed.json")]:
        pin(archived.PATCH / name, anchor[key])
    guard = archived.Module2ScoreReadout(pin(archived.M2 / "fixed_heads.json", plan["fixed_head_sha256"])).eval()
    handoff = dict(plan=plan, anchor=anchor, par=params, guard=guard, split=split, prior=prior,
                   expected_hashes=proof["inputs_sha256"])
    cal = historical_input("calibration97", **handoff)
    repairs = cal["accepted"] & (cal["source"] != cal["y"]) & (cal["target"] == cal["y"])
    harms = cal["accepted"] & (cal["source"] == cal["y"]) & (cal["target"] != cal["y"])
    cutoff = float(cal["margin"][repairs].min())
    save("locked_margin.json", dict(threshold=cutoff, calibration_only=True, correct_reversions=int(repairs.sum()),
                                   harmful_reversions=int(harms.sum())))
    holdout = historical_input("development122", **handoff)
    assert set(cal["ids"]).isdisjoint(holdout["ids"])
    assert not set(holdout["ids"]).intersection(split["upstream_ids"])
    log = read_rows(pin(CURRENT / "per_record.csv", "2247ea6ac7dfc4f84eaf84e9076c220dbe7c302d7a9e27ab383c5b218b036047"))
    dev = current_dev([r for r in log if r["split"] == "development79"], params)
    metrics, details, mechanism = [], [], []
    for role, data in [("archived_calibration97", cal), ("archived_holdout122", holdout), ("current_dev79", dev)]:
        m, d, s = assess(role, data, cutoff)
        metrics.extend(m)
        details.extend(d)
        mechanism.append(s)
    formal, coverage = formal_coverage(log)
    write("seven_metrics.csv", metrics)
    write("accepted_case_margins.csv", details)
    write("mechanism_checks.csv", mechanism)
    write("archived_test_proposal_coverage.csv", formal)
    for path, digest in PINS.copy().items():
        pin(path, digest)
    save("receipt.json", dict(threshold=cutoff, calibration_harms=int(harms.sum()), checks=mechanism,
             archival_test_coverage=coverage, no_formal_test_candidate_replay=True, training_updates=0, new_forwards=0,
             inputs={str(p.relative_to(R)): d for p, d in PINS.items()}))
    print(json.dumps(dict(threshold=cutoff, mechanism=mechanism, archived_test=coverage)))


if __name__ == "__main__":
    main()
