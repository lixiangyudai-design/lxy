"""Use frozen readouts to measure the reach and cost of one exception rule."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parent
PREVIOUS = R / "module3_patch_incremental_proposal_20261130"
code = PREVIOUS / "replay.py"
assert hashlib.sha256(code.read_bytes()).hexdigest() == "9d5cca18edf401ae0f618dd94f150a3acfaf43baa2aba10e8aabef653b58d0a0"
spec = importlib.util.spec_from_file_location("patch_comparison", code)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
a, v = old.a, old.v
pin = old.pin
NAMES = old.NAMES


def hybrid_delta(scores, patch, p):
    std = (patch - p["patch_scaler_mean"]) / p["patch_scaler_scale"]
    components = (std - p["pca_mean"]) @ np.asarray(p["pca_components"]).T
    values = np.column_stack((scores[:, [2, 3, 6, 7]], components))
    return ((values - p["hybrid_scaler_mean"]) / p["hybrid_scaler_scale"]) @ p["coefficients"] + p["intercept"]


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify_proposals(raw, truth, data, base_pred, candidates, confirmation, committed, role, arm):
    expected = [r for r in raw if r["role"] == role and r["arm"] == arm]
    idx = np.flatnonzero(base_pred != candidates)
    assert [r["record_id"] for r in expected] == data["ids"][idx].tolist()
    assert [r["truth"] for r in expected] == [NAMES[i] for i in truth[idx]]
    assert [r["proposed"] for r in expected] == [NAMES[i] for i in candidates[idx]]
    assert [r["confirmation"] == "True" for r in expected] == confirmation[idx].tolist()
    assert [r["protected"] == "True" for r in expected] == committed[idx].tolist()


def assess(role, group, score_params, patch_params, historical, proposals):
    data, base, committed = group
    scores, patch = old.features(data)
    y, before = data["labels"], base.argmax(1)
    inputs = {"score_only": old.score_with_frozen_params(scores, score_params),
              "scores_and_patch": hybrid_delta(scores, patch, patch_params)}
    masks, options = {}, {}
    label_counts = []
    for name, delta in inputs.items():
        candidate = a.original.apply(base, delta)[0]
        target = candidate.argmax(1)
        _, confirmed = a.confirm_oct_flip(base, candidate, data["slice_scores"], data["offsets"])
        verify_proposals(proposals, y, data, before, target, confirmed, committed, role, name)
        options[name] = (candidate, confirmed)
        masks[name] = (before == 2) & (target == 3) & ~committed & ~confirmed
        label_counts.append(dict(role=role, arm=name, candidate_count=int(masks[name].sum()),
                              useful=int((masks[name] & (y == 3)).sum()), harmful=int((masks[name] & (y == 2)).sum()),
                              wrong_to_wrong=int((masks[name] & ~np.isin(y, (2, 3))).sum())))
    same = masks["score_only"] & masks["scores_and_patch"]
    label_counts.append(dict(role=role, arm="two_heads_agree", candidate_count=int(same.sum()),
                          useful=int((same & (y == 3)).sum()), harmful=int((same & (y == 2)).sum()),
                          wrong_to_wrong=int((same & ~np.isin(y, (2, 3))).sum())))
    proposal, confirmed = options["scores_and_patch"]
    original, applied = v.guarded_writeback(base, proposal, confirmed, committed)
    assert not (same & (applied | committed)).any()
    new = np.where(same[:, None], proposal, original)
    assert np.array_equal(new[~same], original[~same])
    assert np.array_equal(new.argmax(1) != original.argmax(1), same)
    metrics = []
    for name, logits in [("module2", base), ("original_slice_gate", original), ("agreement_exception", new)]:
        metric = a.original.evaluate(logits, y)["metrics"]["softmax"]
        row = dict(role=role, variant=name, N=len(y), **a.summary(y, original.argmax(1), logits.argmax(1)),
                   **{k: metric[v] for k, v in v.METRIC_KEYS.items()},
                   wet_recall=metric["recall"][3], PCV_recall=metric["recall"][2],
                   wet_to_PCV=metric["confusion_matrix"][3][2])
        if name != "agreement_exception":
            arm = "module2" if name == "module2" else "scores_and_patch"
            ref = historical[(role, arm)]
            assert all(row[k] == float(ref[k]) for k in ("correct", *v.METRIC_KEYS))
        metrics.append(row)
    cases = [dict(role=role, record_id=data["ids"][i], truth=NAMES[y[i]], OCT_count=int(data["counts"][i]),
                  before=NAMES[before[i]], after=NAMES[new[i].argmax()], corrected=bool(y[i] == 3),
                  harmed=bool(y[i] == 2)) for i in np.flatnonzero(same)]
    return metrics, label_counts, cases


def main():
    pin(HERE / "protocol.json")
    pin(HERE / "validate.py")
    pin(code, "9d5cca18edf401ae0f618dd94f150a3acfaf43baa2aba10e8aabef653b58d0a0")
    score_params = a.read(pin(old.SCORE / "fit_sealed.json",
                             "e3a0ea3d7eff176285df92ed3cc62dc2047bbfaa2222c70829be7d9adbbb770f"))
    fitted = a.read(pin(PREVIOUS / "fit_locked.json", "ab7af6a3bc2821b47abd82ea5e78a2c2068243a75a7cd9cf61519ecb560f1a17"))
    hist = {(r["role"], r["arm"]): r for r in read_rows(pin(PREVIOUS / "seven_metrics.csv",
              "b5f371ced77125bde866f3659fea11c559d32853918d64a60a83d92dd35e739b"))}
    raw = read_rows(pin(PREVIOUS / "candidate_cases.csv", "634f4be918af0aa92545d23151d2f771719873e76738c2d939a4d31470835311"))
    proof = a.read(pin(v.PROTECT / "protection_receipt.json",
                        "a8cb14a5be12ab37d6c37e5059b074db2487d3afa30478b42bfd8c42616435aa"))
    pin(v.PROTECT / "protected_writeback.py", proof["rule_sha256"])
    plan = a.read(pin(a.M2 / "locked_protocol.json", "a55b448a0f05ae43292d10d319d4a6e3c6db4269b714f4711b8ccc9f18f2a901"))
    pin(a.M2 / "scores_readout.py", plan["readout_sha256"])
    guard = a.Module2ScoreReadout(pin(a.M2 / "fixed_heads.json", plan["fixed_head_sha256"])).eval()
    anchor, _ = a.verify_sources()
    pin(a.PATCH / "fit.py", anchor["feature_code_sha256"])
    pin(a.PATCH / "fit_sealed.json", anchor["fit_sealed_sha256"])
    split = a.read(pin(a.LOCK, anchor["split_sha256"]))
    summaries, opportunity, cases = [], [], []
    for role in ("calibration97", "development122", "current_dev79"):
        group = old.load_current_dev() if role == "current_dev79" else old.historical(
            role, proof["inputs_sha256"], split, guard)
        assert set(group[0]["ids"]).isdisjoint(split["upstream_ids"])
        rows, counts, modified = assess(role, group, score_params, fitted, hist, raw)
        summaries.extend(rows)
        opportunity.extend(counts)
        cases.extend(modified)
    hold = [r for r in summaries if r["role"] == "development122"]
    passed = (hold[-1]["corrected"] > 0 and hold[-1]["harmed"] == 0 and
              all(hold[-1][k] >= hold[1][k] for k in ("Macro_F1", "mAP")))
    write_csv("seven_metrics.csv", summaries)
    write_csv("exception_opportunities.csv", opportunity)
    if cases:
        write_csv("changed_cases.csv", cases)
    for path, digest in v.PINS.copy().items():
        pin(path, digest)
    result = dict(historical_holdout_passed=bool(passed), candidate_changes=len(cases),
                  new_parameters_fitted=0, model_forward_calls=0, formal_Test_read=False,
                  inputs={str(p.relative_to(R.parent)): h for p, h in v.PINS.items()})
    with (HERE / "receipt.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({k:v for k,v in result.items() if k != "inputs"}))


def write_csv(name, rows):
    with (HERE / name).open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
