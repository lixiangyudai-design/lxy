"""One controlled score-only versus scores-with-Patch diagnostic."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
R = HERE.parent
PRIOR = R / "module3_writeback_margin_validation_20261130"
SCORE = R / "ei_m3_score_only_matched_20261123"
MATRIX = R / "ei_improved_three_module_factorial_20261130"
spec = importlib.util.spec_from_file_location("known_m3_inputs", PRIOR / "verify.py")
assert hashlib.sha256((PRIOR / "verify.py").read_bytes()).hexdigest() == "2f3af78e5a77c175534becd52e94e1fdeeca46be5238f6d61b197aba5990c011"
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
a = v.archived
pin = v.pin
NAMES = v.NAMES


def write(name, rows):
    with (HERE / name).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(name, payload):
    with (HERE / name).open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)


def load(path, digest):
    return a.checked(pin(path, digest), digest)


def features(data):
    scores = np.column_stack((data["f"], data["o"])).astype(np.float64)
    patch = a.original.views(data)["permuted_layout"]
    assert scores.shape == patch.shape == (len(data["labels"]), 8)
    return scores, patch


def add_hybrid_features(scores, patch, scale, pca):
    return np.column_stack((scores[:, [2, 3, 6, 7]], pca.transform(scale.transform(patch))))


def score_with_frozen_params(x, p):
    return ((x - p["scaler_mean"]) / p["scaler_std"]) @ p["coefficients"] + p["intercept"]


def fit_hybrid(seals, score_params, anchors, split):
    original = load(a.CAL / "fit390.npz", score_params["fit_source_SHA256"])
    manifest = a.read(pin(a.PATCH / "server_results/export_complete.json", "b44729375d234641853eaf0e7c9f8f2b921d1c03fce8dd3a2de85ff6ff19b1e9"))
    assert manifest["checkpoint_sha256"] == anchors["ei_checkpoint_sha256"]
    h = manifest["exports"]["upstream_unique"]
    assert h["baseline_sha256"] == score_params["fit_source_SHA256"]
    cached = a.PATCH / "server_results" / h["path"]
    assert seals[str(cached.relative_to(R))] == h["sha256"]
    patch_bag = load(cached, h["sha256"])
    data = combine(original, patch_bag)
    assert data["ids"].tolist() == split["upstream_ids"] and len(set(data["ids"])) == 390
    mask = a.original.eligible(data["base"]) & np.isin(data["labels"], [2, 3])
    assert hashlib.sha256(mask.tobytes()).hexdigest() == score_params["fit_mask_SHA256"]
    y = (data["labels"][mask] == 2).astype(int)
    assert [int(y.sum()), int((y == 0).sum())] == [91, 164]
    scores, patch = features(data)
    patch_transform = StandardScaler().fit(patch[mask])
    pca = PCA(n_components=4, svd_solver="full").fit(patch_transform.transform(patch[mask]))
    hybrid = add_hybrid_features(scores[mask], patch[mask], patch_transform, pca)
    scaler = StandardScaler().fit(hybrid)
    model = LogisticRegression(C=1.0, class_weight="balanced", random_state=0, solver="lbfgs", max_iter=1000)
    model.fit(scaler.transform(hybrid), y)
    assert model.coef_.shape == (1, 8) and np.array_equal(model.classes_, [0, 1]) and model.n_iter_[0] < 1000
    save("fit_locked.json", dict(entries=int(mask.sum()), pcv=91, wet_amd=164,
            patch_scaler_mean=patch_transform.mean_.tolist(), patch_scaler_scale=patch_transform.scale_.tolist(),
            pca_mean=pca.mean_.tolist(), pca_components=pca.components_.tolist(),
            hybrid_scaler_mean=scaler.mean_.tolist(), hybrid_scaler_scale=scaler.scale_.tolist(),
            coefficients=model.coef_[0].tolist(), intercept=float(model.intercept_[0])))
    return patch_transform, pca, scaler, model


def combine(original, bag):
    for name in ("ids", "labels", "counts"):
        assert np.array_equal(original[name], bag[name])
    assert np.array_equal(np.diff(bag["offsets"]), original["counts"])
    return dict(original, maps=bag["maps"], offsets=bag["offsets"], slice_scores=bag["slice_scores"])


def historical(role, seals, split, guard):
    cal = role == "calibration97"
    root = a.PATCH if cal else a.HOLD
    entry = a.read(pin(root / "server_results/export_complete.json"))["exports"][role]
    bag_path = root / "server_results" / entry["path"]
    assert seals[str(bag_path.relative_to(R))] == entry["sha256"]
    bag = load(bag_path, entry["sha256"])
    if not cal:
        original = bag
    else:
        baseline = a.CAL / "calibration97.npz"
        assert seals[str(baseline.relative_to(R))] == entry["baseline_sha256"]
        original = load(baseline, entry["baseline_sha256"])
    data = combine(original, bag)
    assert data["ids"].tolist() == split["calibration_ids" if cal else "development_ids"]
    revised = a.revise(guard, original, bag)
    return data, revised, original["base"].argmax(1) != revised.argmax(1)


def load_current_dev():
    path = MATRIX / "verified_remote/development79.npz"
    p = load(path, "7b9d8d75369f8b884ed4204d3a8d0be9248abe47623363418409c7121e6f7df7")
    entries = pin(R.parent / "datasplit/mmc-amd_val/anno.txt", "f34aa5057fde07eada00489b521b400e15e83e8368ec81e777e21b28d376bc37")
    roster = [x.rsplit("\t", 1) for x in entries.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    assert [list(t) for t in zip(p["ids"], [NAMES[j] for j in p["labels"]])] == roster
    switches = p["m1_switched"]
    counts, offsets = p["counts"], p["offsets"]
    assert np.array_equal(np.diff(offsets), counts)
    slices = np.repeat(switches, counts)
    data = dict(ids=p["ids"], labels=p["labels"], counts=counts, offsets=offsets)
    for field, mask in [("f", switches[:, None]), ("g", switches[:, None]), ("mean_oct", switches[:, None]),
                        ("maps", slices[:, None, None]), ("slice_scores", slices[:, None])]:
        data[field] = np.where(mask, p["rank_" + field], p["base_" + field])
    sys.path.insert(0, str(R / "ei_dsmil_patch_interface_20261108"))
    from median_readout import CenteredMedianEvidence
    q = torch.from_numpy
    with torch.inference_mode():
        median = CenteredMedianEvidence()(q(data["mean_oct"]),
                 [q(data["slice_scores"][lo:hi]) for lo, hi in zip(offsets[:-1], offsets[1:])]).numpy()
    data["o"] = np.where((counts == 3)[:, None], data["mean_oct"], median)
    mix = lambda o: (np.stack((data["f"], o), axis=1) * data["g"][:, :, None]).sum(1)
    revised, original = mix(data["o"]), mix(median)
    commit = revised.argmax(1) != original.argmax(1)
    assert len(set(data["ids"])) == 79 and (revised.argmax(1) == data["labels"]).sum() == 68 and commit.sum() == 1
    return data, revised, commit


def evaluate(role, data, base, committed, score_params, patch_params, fitted):
    score, patch = features(data)
    transform, pca, scaler, model = fitted
    margins = {
        "old_patch": ((patch-patch_params["mean"])/patch_params["scale"])@patch_params["coefficients"]+patch_params["intercept"],
        "score_only": score_with_frozen_params(score, score_params),
        "scores_and_patch": model.decision_function(scaler.transform(add_hybrid_features(score, patch, transform, pca))),
    }
    results, records = [], []
    y, b = data["labels"], base.argmax(1)
    final_by_arm = {"module2": base}
    for name, delta in margins.items():
        proposal, _, _ = a.original.apply(base, delta)
        target = proposal.argmax(1)
        _, confirmed = a.confirm_oct_flip(base, proposal, data["slice_scores"], data["offsets"])
        final, written = v.guarded_writeback(base, proposal, confirmed, committed)
        final_by_arm[name] = final
        for i in np.flatnonzero(b != target):
            records.append(dict(role=role, arm=name, record_id=data["ids"][i], truth=NAMES[y[i]],
                                original=NAMES[b[i]], proposed=NAMES[target[i]], residual=float(delta[i]),
                                protected=bool(committed[i]), confirmation=bool(confirmed[i]), written=bool(written[i]),
                                would_correct=bool(target[i] == y[i]), would_harm=bool(b[i] == y[i])))
    for name, out in final_by_arm.items():
        m = a.original.evaluate(out, y)["metrics"]["softmax"]
        chosen = out.argmax(1)
        c = a.summary(y, b, chosen)
        proposals = [r for r in records if r["arm"] == name and not r["protected"]]
        results.append(dict(role=role, arm=name, N=len(y), **c,
            **{k: m[mkey] for k, mkey in v.METRIC_KEYS.items()},
            correct_proposals_to_PCV=sum(r["would_correct"] and r["proposed"] == "pcv" for r in proposals),
            correct_proposals_to_wet=sum(r["would_correct"] and r["proposed"] == "wet_amd" for r in proposals),
            harmful_proposals=sum(r["would_harm"] for r in proposals),
            written_repairs_to_PCV=int(((b==3)&(chosen==2)&(y==2)).sum()),
            written_repairs_to_wet=int(((b==2)&(chosen==3)&(y==3)).sum()),
            PCV_to_wet=m["confusion_matrix"][2][3], wet_to_PCV=m["confusion_matrix"][3][2]))
    return results, records


def main():
    for name in ("protocol.json", "replay.py"):
        pin(HERE / name)
    anchor, patch_params = a.verify_sources()
    pin(a.PATCH / "fit.py", anchor["feature_code_sha256"])
    pin(a.PATCH / "fit_sealed.json", anchor["fit_sealed_sha256"])
    score_params = a.read(pin(SCORE/"fit_sealed.json", "e3a0ea3d7eff176285df92ed3cc62dc2047bbfaa2222c70829be7d9adbbb770f"))
    prior = a.read(pin(v.PROTECT/"protection_receipt.json", "a8cb14a5be12ab37d6c37e5059b074db2487d3afa30478b42bfd8c42616435aa"))
    split = a.read(pin(a.LOCK, anchor["split_sha256"]))
    seals = prior["inputs_sha256"]
    plan = a.read(pin(a.M2/"locked_protocol.json", "a55b448a0f05ae43292d10d319d4a6e3c6db4269b714f4711b8ccc9f18f2a901"))
    guard = a.Module2ScoreReadout(pin(a.M2/"fixed_heads.json", plan["fixed_head_sha256"])).eval()
    fitted = fit_hybrid(seals, score_params, anchor, split)
    pin(HERE / "fit_locked.json")
    output, proposals, checks = [], [], []
    for role in ("calibration97", "development122", "current_dev79"):
        data, base, commit = load_current_dev() if role == "current_dev79" else historical(role, seals, split, guard)
        assert set(data["ids"]).isdisjoint(split["upstream_ids"])
        m, d = evaluate(role, data, base, commit, score_params, patch_params, fitted)
        output.extend(m)
        proposals.extend(d)
        old, score, hybrid = m[1:]
        positive = lambda name, written: {r["record_id"] for r in d if r["arm"] == name and r["would_correct"]
                                          and not r["protected"] and (not written or r["written"])}
        added_proposals = sorted(positive("scores_and_patch", False) - positive("score_only", False))
        added_repair = sorted(positive("scores_and_patch", True) - positive("score_only", True))
        checks.append(dict(role=role, unique_correct_proposals_over_score=added_proposals,
                           unique_written_repairs_over_score=added_repair,
                           wet_repaired=hybrid["written_repairs_to_wet"],
                           no_harms=hybrid["harmed"]==0, net_positive=hybrid["correct"]>m[0]["correct"],
                           F1_and_mAP_preserved=all(hybrid[k]>=m[0][k] for k in ("Macro_F1","mAP"))))
        assert (old["correct"], score["N"]) == ({"calibration97":79,"development122":104,"current_dev79":69}[role], len(data["ids"]))
    target = next(row for row in checks if row["role"] == "development122")
    passed = all(target[key] for key in ("unique_written_repairs_over_score", "wet_repaired", "no_harms",
                                         "net_positive", "F1_and_mAP_preserved"))
    write("seven_metrics.csv", output)
    write("candidate_cases.csv", proposals)
    for path, sha in v.PINS.copy().items():
        pin(path, sha)
    save("receipt.json", dict(checks=checks, archived_holdout_screen_passed=bool(passed), test_read=False,
         image_model_forwards=0, new_heads_fitted=1, inputs={str(k.relative_to(R.parent)): h for k,h in v.PINS.items()}))
    print(json.dumps(dict(checks=checks, passed=bool(passed)), ensure_ascii=False))


if __name__ == "__main__":
    main()
