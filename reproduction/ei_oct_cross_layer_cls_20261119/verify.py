"""Recompute archived predictions and paired effects from downloaded arrays."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
DOWNLOAD = HERE / "server_results"
RESULTS = DOWNLOAD / "cuda_run"
NAMES = ("no_amd", "dry_amd", "pcv", "wet_amd")


def load(path):
    with np.load(path, allow_pickle=False) as file:
        return dict(file)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def csv_rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def main():
    assert all(sha(DOWNLOAD / name) == digest for name, digest in read(DOWNLOAD / "sha256.json").items())
    finish = read(RESULTS / "completion.json")
    assert finish["status"] == "COMPLETE" and finish["frozen_state_unchanged"]
    assert not finish["Test"] and finish["EI_updates"] == 0
    precheck = read(RESULTS / "precheck.json")
    assert precheck["hook_on_off_bitwise"] and precheck["zero_head_bitwise"]
    assert set(precheck["cross_runtime_max_abs"].values()) == {0}
    split = read(HERE.parent / "ei_correction_calibration_protocol_20261118/split_execution.json")
    archive = HERE.parent / "ei_pre_int_oct_holdout122_20261118/fixed_holdout122_scores.npz"
    assert sha(archive) == read(HERE / "protocol.json")["historical_122_SHA256"]
    original, held, fit = load(archive), load(RESULTS / "held122.npz"), load(RESULTS / "fit390.npz")
    assert fit["ids"].tolist() == split["upstream_ids"]
    assert held["ids"].tolist() == split["development_ids"]
    assert all(np.array_equal(value, held[key]) for key, value in original.items())
    logits = held["EI_mean"].astype(np.float64)
    early = softmax(held["OCT_first"].astype(np.float64), axis=1)
    models = {"MODULE1": (softmax(logits, axis=1) + early) / 2}
    for arm, key in (("A_FINAL", "final_cls"), ("B_CROSS", "cross_cls")):
        state = load(RESULTS / (arm + ".npz"))
        assert state["weights"].size + state["bias"].size == 3076
        assert np.array_equal(state["center"], fit[key].astype(np.float64).mean(0)) or np.allclose(
            state["center"], fit[key].astype(np.float64).mean(0), rtol=0, atol=1e-12)
        scaled = (held[key] - state["center"]) / state["scale"]
        new_logits = logits + held["route"][:, 1, None] * (scaled @ state["weights"] + state["bias"])
        models[arm] = (softmax(new_logits, axis=1) + early) / 2
    records = csv_rows("per_record.csv")
    labels = held["labels"]
    assert [r["record"] for r in records] == held["ids"].tolist()
    assert [r["truth"] for r in records] == [NAMES[y] for y in labels]
    metrics = {row["arm"]: row for row in csv_rows("metrics.csv")}
    for arm, p in models.items():
        saved = np.array([[float(row[f"{arm}_{n}"]) for n in NAMES] for row in records])
        assert np.allclose(p, saved, rtol=0, atol=2e-12)
        pred = p.argmax(1)
        assert [NAMES[y] for y in pred] == [row[f"{arm}_pred"] for row in records]
        assert (pred == labels).sum() == int(metrics[arm]["correct"])
        m_ap = np.mean([average_precision_score(labels == k, p[:, k]) for k in range(4)])
        m_auc = np.mean([roc_auc_score(labels == k, p[:, k]) for k in range(4)])
        assert abs(m_ap - float(metrics[arm]["mAP"])) < 1e-12
        assert abs(m_auc - float(metrics[arm]["mAUC"])) < 1e-12
    a, b = (models[arm].argmax(1) for arm in ("A_FINAL", "B_CROSS"))
    result = dict(holdout=122, fit=390, historical_fields_bitwise_equal=True, recomputed_probs=True,
                  B_vs_A_corrected=int(((a != labels) & (b == labels)).sum()),
                  B_vs_A_new_errors=int(((a == labels) & (b != labels)).sum()),
                  B_vs_A_prediction_changes=int((a != b).sum()))
    with (HERE / "independent_verification.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
