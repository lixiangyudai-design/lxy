"""Apply one fixed upstream-protection rule to the existing exact replay."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from protected_writeback import guarded_writeback

H = Path(__file__).resolve().parent
R = H.parent
PRIOR = R / "module3_incremental_on_revised_module2_20261129"
s = importlib.util.spec_from_file_location("prior_incremental", PRIOR / "audit_incremental_module3.py")
a = importlib.util.module_from_spec(s)
s.loader.exec_module(a)
LABELS = a.CLASSES


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(name, rows):
    with (H / name).open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    sealed = a.read(PRIOR / "audit.json")
    assert sealed["status"] == "NONTEST_CACHED_REPLAY_COMPLETE" and not sealed["test_access"]
    assert sha(PRIOR / "audit_incremental_module3.py") == "5447279dd3109d07a0f6a638f9e9d901107f2c53f15aa4b8bb2d17068f8b585f"
    assert sha(PRIOR / "audit.json") == "f93bfb31604e1d6cd61d1b83df53723f2445eabedc870766cdc7310a137fca2f"
    ancestor, param = a.verify_sources()
    plan = a.read(a.M2 / "locked_protocol.json")
    assert ancestor["ei_checkpoint_sha256"] == plan["checkpoint_sha256"]
    assert ancestor["adapter_checkpoint_sha256"] == plan["adapter_sha256"]
    assert ancestor["frozen_model_state_sha256"] == plan["frozen_state_sha256"]
    assert sha(a.M2 / "scores_readout.py") == plan["readout_sha256"]
    assert sha(a.M2 / "fixed_heads.json") == plan["fixed_head_sha256"]
    assert sha(a.LOCK) == ancestor["split_sha256"] == plan["split_sha256"]
    groups = a.read(a.LOCK)
    guard = a.Module2ScoreReadout(a.M2 / "fixed_heads.json").eval()
    descriptors = a.read(a.PATCH / "server_results/export_complete.json")
    holdout = a.read(a.HOLD / "server_results/export_complete.json")
    sources = sealed["sources"]
    for path, digest in sources.items():
        assert sha(R / path) == digest
    archived = {}
    archived_path = PRIOR / "cohort_metrics.csv"
    assert sha(archived_path) == "94bb668ec3e24aeb34b298a9d9b00ec3969996fff578a00982c5994a59ef7ec0"
    with archived_path.open(encoding="utf-8-sig", newline="") as f:
        archived = {(row["role"], row["condition"]): row for row in csv.DictReader(f)}
    results, cases = [], []
    checks = {}
    for role, key, base in (
        ("upstream_unique", "upstream_ids", "fit390.npz"),
        ("calibration97", "calibration_ids", "calibration97.npz"),
        ("development122", "development_ids", None),
    ):
        root, receipt = (a.HOLD, holdout) if base is None else (a.PATCH, descriptors)
        export = receipt["exports"][role]
        bags = a.checked(root / "server_results" / export["path"], export["sha256"])
        z = bags if base is None else a.checked(a.CAL / base, export["baseline_sha256"])
        assert z["ids"].tolist() == groups[key]
        assert all(np.array_equal(z[k], bags[k]) for k in ("ids", "labels", "counts"))
        assert np.array_equal(np.diff(bags["offsets"]), z["counts"])
        assert np.array_equal((np.stack((z["f"], z["o"]), 1) * z["g"][:, :, None]).sum(1), z["base"])
        tf = torch.from_numpy
        blocks = [tf(bags["slice_scores"][i:j]) for i, j in zip(bags["offsets"][:-1], bags["offsets"][1:])]
        value, trace = guard.from_corrected(tf(z["f"]), tf(z["o"]), blocks, tf(z["g"]), diagnostics=True)
        orig, revised = z["base"], value.numpy()
        m2_changed = trace["committed"].numpy()
        assert np.array_equal(orig, trace["original"].numpy())
        assert np.array_equal(m2_changed, revised.argmax(1) != orig.argmax(1))
        assert np.array_equal(revised[~m2_changed], orig[~m2_changed])
        proposed, old_m3, old_accepted, _ = a.m3(bags, revised, param)
        protected, protection_accepted = guarded_writeback(revised, proposed, old_accepted, m2_changed)
        veto = old_accepted & m2_changed
        assert np.array_equal(protected[~veto], old_m3[~veto])
        assert np.array_equal(protected[veto], revised[veto])
        assert np.array_equal(protection_accepted, protected.argmax(1) != revised.argmax(1))
        assert np.array_equal(protected[~protection_accepted], revised[~protection_accepted])
        y = z["labels"]
        p0, p2, p3, p4 = [v.argmax(1) for v in (orig, revised, old_m3, protected)]
        m2_repairs = (p0 != y) & (p2 == y)
        old_s = a.summary(y,p2,p3)
        assert old_s == sealed["cohorts"][role]["confirmed"]
        m2_base = a.summary(y,p0,p2)
        assert m2_base["correct"] == sealed["cohorts"][role]["confirmed"]["base_correct"]
        for name, logits, predictions, accept in (
            ("new_M2", revised, p2, np.zeros(len(y), dtype=bool)),
            ("old_M3", old_m3, p3, old_accepted),
            ("M3_preserve_M2_commits", protected, p4, protection_accepted),
        ):
            m = a.original.evaluate(logits,y)["metrics"]["softmax"]
            row = dict(role=role, condition=name, n=len(y), **a.summary(y,p2,predictions),
                       accepted=int(accept.sum()), retained_M2_repairs=int((m2_repairs & (predictions==y)).sum()),
                       macro_F1=m["F1"], mAP=m["mAP"], mAUC=m["mAUC"],
                       pcv_as_wet=m["confusion_matrix"][2][3], wet_as_pcv=m["confusion_matrix"][3][2],
                       pcv_AP=m["class_AP"][2], wet_AP=m["class_AP"][3])
            if name in ("new_M2", "old_M3"):
                hist = archived[role, "new_M2" if name=="new_M2" else "old_M3_confirmed_on_new_M2"]
                assert row["correct"]==int(hist["correct"])
                assert all(abs(row[k]-float(hist[k]))<1e-12 for k in ("mAP","mAUC"))
                assert abs(row["macro_F1"]-float(hist["Macro_F1"]))<1e-12
            results.append(row)
        checks[role] = dict(n=len(y), m2_committed=int(m2_changed.sum()), m2_corrected=int(m2_repairs.sum()),
            blocked=int(veto.sum()), blocked_harms=int((veto&(p2==y)&(p3!=y)).sum()),
            blocked_corrections=int((veto&(p2!=y)&(p3==y)).sum()), exact_noop_elsewhere=True)
        for i in np.flatnonzero(m2_changed | old_accepted):
            cases.append(dict(role=role,record_id=z["ids"][i], label=LABELS[y[i]], original_m2=LABELS[p0[i]],
                revised_m2=LABELS[p2[i]], old_m3=LABELS[p3[i]], protected_m3=LABELS[p4[i]],
                m2_committed=bool(m2_changed[i]), vetoed=bool(veto[i]), final_m3_commit=bool(protection_accepted[i])))
    table("metrics.csv", results)
    table("changed_cases.csv", cases)
    with (H/"protection_receipt.json").open("x", encoding="utf-8") as f:
        json.dump(dict(status="NONTEST_CACHE_CHECK_COMPLETE", cohorts=checks, inputs_sha256=sources,
            protocol_sha256=sha(H/"locked_protocol.json"), rule_sha256=sha(H/"protected_writeback.py"),
            source_audit_sha256=sha(PRIOR/"audit.json"), source_metrics_sha256=sha(archived_path),
            patient_independence="UNKNOWN",fit=False,forward=False,test_access=False), f, ensure_ascii=False, indent=2)
    print(json.dumps(checks,ensure_ascii=False,indent=2))
    for row in results:
        print(row["role"],row["condition"],row["correct"],row["corrected"],row["harmed"],
              row["macro_F1"],row["mAP"],row["mAUC"],row["pcv_as_wet"],row["wet_as_pcv"])


if __name__ == "__main__":
    main()
