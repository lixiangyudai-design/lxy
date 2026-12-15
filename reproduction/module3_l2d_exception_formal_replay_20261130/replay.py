"""Replay the previously locked two-head exception on the original formal split."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
R = HERE.parent
PRECHECK = R / "module3_l2d_exception_precheck_20261130"
CURRENT = R / "ei_current_m12_previous_m3_20261130"
MATRIX = R / "ei_improved_three_module_factorial_20261130"
precheck_script = PRECHECK / "validate.py"
assert hashlib.sha256(precheck_script.read_bytes()).hexdigest() == "ee2895d152003e8fbc9c5619192551635c73ac7ad10663888770604336f15cb5"
spec = importlib.util.spec_from_file_location("locked_dev_precheck", precheck_script)
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
a, old, pin, v, NAMES = previous.a, previous.old, previous.pin, previous.v, previous.NAMES


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (HERE / name).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_formal():
    archive = MATRIX / "verified_remote"
    receipt = a.read(pin(archive / "completed.json", "2031395032dfd7f785ccc36c45649bd058227af38ba9c0e6427fff0503cf6fc3"))
    assert receipt["dev_module1_exact"] and receipt["optimizer_updates"] == 0 and receipt["model_state_unchanged"]
    p = old.load(archive / "formal_test79.npz", receipt["exports"]["formal_test79"]["SHA256"])
    assert receipt["exports"]["formal_test79"]["N"] == len(p["ids"]) == len(set(p["ids"])) == 79
    anno = pin(R.parent / "datasplit/mmc-amd_test/anno.txt", "9722ec89840b94b1cbe7ba3ef9d53d24b73d4c6e22b53cee5fe49f0f7e9e62ae")
    roster = [x.rsplit("\t", 1) for x in anno.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    assert [list(t) for t in zip(p["ids"], [NAMES[j] for j in p["labels"]])] == roster
    counts, offsets = p["counts"], p["offsets"]
    use, slices = p["m1_switched"], np.repeat(p["m1_switched"], counts)
    assert np.array_equal(np.diff(offsets), counts)
    assert offsets[0] == 0 and offsets[-1] == len(p["base_slice_scores"])
    data = dict(ids=p["ids"], labels=p["labels"], counts=counts, offsets=offsets)
    for field, mask in [("f", use[:, None]), ("g", use[:, None]), ("mean_oct", use[:, None]),
                        ("maps", slices[:, None, None]), ("slice_scores", slices[:, None])]:
        data[field] = np.where(mask, p["rank_" + field], p["base_" + field])
    med_src = pin(R / "ei_dsmil_patch_interface_20261108/median_readout.py",
                  "bebb5ae8fa9ccfcf2823b5d58a8d6f4f1502b225a4157056ab744ae970e3157a")
    sys.path.insert(0, str(med_src.parent))
    from median_readout import CenteredMedianEvidence
    q = torch.from_numpy
    with torch.inference_mode():
        median = CenteredMedianEvidence()(q(data["mean_oct"]),
                 [q(data["slice_scores"][lo:hi]) for lo, hi in zip(offsets[:-1], offsets[1:])]).numpy()
    data["o"] = np.where((counts == 3)[:, None], data["mean_oct"], median)
    mix = lambda o: (np.stack((data["f"], o), axis=1) * data["g"][:, :, None]).sum(1)
    revised, original = mix(data["o"]), mix(median)
    committed = revised.argmax(1) != original.argmax(1)
    log = [r for r in read_rows(pin(CURRENT / "per_record.csv",
           "2247ea6ac7dfc4f84eaf84e9076c220dbe7c302d7a9e27ab383c5b218b036047")) if r["split"] == "formal_test79"]
    assert data["ids"].tolist() == [r["record_id"] for r in log]
    assert np.array_equal(revised, [[float(r[f"current_M1_M2_{k}_logit"]) for k in NAMES] for r in log])
    assert np.array_equal(committed, [r["m2_bypass_commit"] == "True" for r in log])
    return data, revised, committed


def compare(role, group, score_params, hybrid_params):
    data, base, protected = group
    scores, patch = old.features(data)
    y, first = data["labels"], base.argmax(1)
    offsets = data["offsets"]
    masks, confirmation, targets, proposals = {}, {}, {}, {}
    for name, delta in [
        ("score_only", old.score_with_frozen_params(scores, score_params)),
        ("hybrid", previous.hybrid_delta(scores, patch, hybrid_params)),
    ]:
        proposal = a.original.apply(base, delta)[0]
        labels = proposal.argmax(1)
        _, confirmed = a.confirm_oct_flip(base, proposal, data["slice_scores"], offsets)
        masks[name] = (first == 2) & (labels == 3) & ~protected & ~confirmed
        targets[name], proposals[name], confirmation[name] = labels, proposal, confirmed
    agree = masks["score_only"] & masks["hybrid"]
    original_gate, use_original = v.guarded_writeback(base, proposals["hybrid"], confirmation["hybrid"], protected)
    final = np.where(agree[:, None], proposals["hybrid"], original_gate)
    assert np.array_equal(final[~agree], original_gate[~agree])
    assert not (agree & (use_original | protected)).any()
    assert np.array_equal(final.argmax(1) != original_gate.argmax(1), agree)
    outcomes = {"module2": base, "original_slice_gate": original_gate, "agreement_exception": final}
    rows, records, classes = [], [], []
    for name, logits in outcomes.items():
        met = a.original.evaluate(logits, y)["metrics"]["softmax"]
        pred = logits.argmax(1)
        rows.append(dict(role=role, variant=name, N=len(first), **a.summary(y, first, pred),
                    **{k: met[v] for k, v in v.METRIC_KEYS.items()},
                    wet_recall=met["recall"][3], PCV_recall=met["recall"][2],
                    wet_to_PCV=met["confusion_matrix"][3][2], PCV_to_wet=met["confusion_matrix"][2][3]))
        for i, label in enumerate(NAMES):
            cm = met["confusion_matrix"][i]
            classes.append(dict(role=role, variant=name, label=label, N=sum(cm), Recall=met["recall"][i],
                                Precision=met["class_precision"][i], F1=met["class_F1"][i],
                                AP=met["class_AP"][i], AUC=met["class_AUC"][i],
                                **{f"pred_{k}": n for k, n in zip(NAMES, cm)}))
    for i, rid in enumerate(data["ids"]):
        records.append(dict(role=role, record_id=rid, truth=NAMES[y[i]], oct_count=int(data["counts"][i]),
            m2_protected=bool(protected[i]), baseline=NAMES[first[i]], score_only_proposal=NAMES[targets["score_only"][i]],
            hybrid_proposal=NAMES[targets["hybrid"][i]], score_only_confirmed=bool(confirmation["score_only"][i]),
            hybrid_confirmed=bool(confirmation["hybrid"][i]), original_gate_used=bool(use_original[i]),
            score_only_exception_candidate=bool(masks["score_only"][i]),
            hybrid_exception_candidate=bool(masks["hybrid"][i]), jointly_triggered=bool(agree[i]),
            original_gate=NAMES[original_gate[i].argmax()], exception=NAMES[final[i].argmax()],
            **{f"{name}_{k}_logit": float(z[i,j]) for name,z in outcomes.items() for j,k in enumerate(NAMES)}))
    summary = dict(role=role, n=len(y), score_only_eligible=int(masks["score_only"].sum()),
                   hybrid_eligible=int(masks["hybrid"].sum()), exception_triggers=int(agree.sum()),
                   exception_repaired=int((agree & (y == 3)).sum()),
                   exception_harmed=int((agree & (y == 2)).sum()), identical_logits=bool(np.array_equal(original_gate, final)))
    return rows, records, classes, summary


def main():
    pin(HERE / "protocol.json")
    pin(HERE / "replay.py")
    pin(precheck_script, "ee2895d152003e8fbc9c5619192551635c73ac7ad10663888770604336f15cb5")
    pin(PRECHECK / "protocol.json", "6f97ab627fcf75c677366b0a9540d1383463e2f7d992b99f90473ec6e8b61fcb")
    pin(v.PROTECT / "protected_writeback.py", "c5ba86c151ac2b8b8e9b6f2c61f6e4966121c489d5645c2ee18dbe003d0e6860")
    pin(a.CONF / "frozen_writeback.py", "49a8a60fe62c74b9bbb6eaf5f62c60737fdb92bb0dbf80cafef3840b34da0460")
    anchor, _ = a.verify_sources()
    pin(a.PATCH / "fit.py", anchor["feature_code_sha256"])
    pin(R / "ei_formal_Test_fixed8_20261116/single_label_metrics.py",
        "8a6baefa2336f7f9cdc4b78c1660c428c7ebc598ae289d5882de61ca415fad37")
    score_params = a.read(pin(old.SCORE / "fit_sealed.json", "e3a0ea3d7eff176285df92ed3cc62dc2047bbfaa2222c70829be7d9adbbb770f"))
    hybrid_params = a.read(pin(previous.PREVIOUS / "fit_locked.json", "ab7af6a3bc2821b47abd82ea5e78a2c2068243a75a7cd9cf61519ecb560f1a17"))
    ref = {r["variant"]: r for r in read_rows(pin(PRECHECK / "seven_metrics.csv",
           "067e936ba526c45de82e2278d391106aaeb28ce57eb362a814172df547def557")) if r["role"] == "current_dev79"}
    dev = old.load_current_dev()
    metrics, records, classes, dev_result = compare("current_dev79", dev, score_params, hybrid_params)
    for row in metrics:
        assert all(row[k] == float(ref[row["variant"]][k]) for k in ("correct", *v.METRIC_KEYS))
    expected = read_rows(pin(PRECHECK / "changed_cases.csv", "be0e02f985c4131a7afecc71bd9efc1d9af3205716ee10232bb4dc091a26536a"))
    assert [r["record_id"] for r in records if r["jointly_triggered"]] == [r["record_id"] for r in expected]
    assert metrics[-1]["correct"] == 70
    formal = load_formal()
    assert set(dev[0]["ids"]).isdisjoint(formal[0]["ids"])
    fm, fr, fc, fs = compare("formal_test79", formal, score_params, hybrid_params)
    baseline = next(r for r in read_rows(pin(CURRENT / "overall_metrics.csv",
              "4d1964eb58e0ec925b88bd8a95419390857e3cf96938820bef60ff04656b3f48"))
              if r["split"] == "formal_test79" and r["variant"] == "current_M1_M2")
    assert all(fm[0][k] == float(baseline[k]) for k in ("correct", *v.METRIC_KEYS))
    for path, digest in v.PINS.copy().items():
        pin(path, digest)
    write_csv("seven_metrics.csv", metrics + fm)
    write_csv("per_class_metrics.csv", classes + fc)
    write_csv("per_record.csv", records + fr)
    with (HERE / "receipt.json").open("x", encoding="utf-8") as f:
        json.dump(dict(development=dev_result, formal_test=fs, inputs={str(p.relative_to(R.parent)): h for p,h in v.PINS.items()},
                       weights_changed=0, new_model_forwards=0, previously_used_test=True),
                  f, indent=2, ensure_ascii=False)
    print(json.dumps(fs, ensure_ascii=False))


if __name__ == "__main__":
    main()
