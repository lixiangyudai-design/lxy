"""Run the current M1 and M2 with the previous frozen M3."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
R = HERE.parent
MATRIX = R / "ei_improved_three_module_factorial_20261130"
MEDIAN_AUDIT = R / "module2_three_oct_median_attribution_20261130"
sys.path.insert(0, str(MATRIX))
import score_matrix as common
from median_readout import CenteredMedianEvidence

METRICS = ("Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1", "mAP", "mAUC", "mS2")


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(name, rows):
    with (HERE / name).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_cache(name, key, export, ann_sha):
    entry = export["exports"][name]
    pack = common.arrays(MATRIX / "verified_remote" / f"{name}.npz", entry["SHA256"])
    anno = common.pin(R.parent / f"datasplit/mmc-amd_{key}/anno.txt", ann_sha)
    roster = [line.rsplit("\t", 1) for line in anno.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    assert len(roster) == len(set(pack["ids"])) == entry["N"] == 79
    assert [tuple(row) for row in roster] == list(zip(pack["ids"], [common.CLASS_NAMES[i] for i in pack["labels"]]))
    assert pack["offsets"][0] == 0 and pack["offsets"][-1] == len(pack["base_slice_scores"]) == entry["slices"]
    assert np.array_equal(np.diff(pack["offsets"]), pack["counts"])
    return pack


def check_logits(pack, rows, logits, flags):
    assert pack["ids"].tolist() == [row["record_id"] for row in rows]
    assert [common.CLASS_NAMES[i] for i in pack["labels"]] == [row["truth"] for row in rows]
    assert np.array_equal(logits, [[float(row[k + "_logit"]) for k in common.CLASS_NAMES] for row in rows])
    for field, mask in flags.items():
        assert np.array_equal(mask, [row[field] == "True" for row in rows]), field


def main():
    common.pin(HERE / "protocol.json")
    common.pin(HERE / "replay.py")
    common.pin(MATRIX / "score_matrix.py", "70305190c64a70e675fd2dc06deb143b43d5d8f69af8b4b09116dae1e2c2e0b7")
    matrix = common.read(MATRIX / "matrix_protocol.json",
                         "24e1a5d6b0627d4fd63c066700f6a036648a0e8905e76c590e70c0eea0829b5b")
    m1 = common.read(common.M1 / "test_protocol.json", matrix["module1_protocol_SHA256"])
    old_m2 = common.read(common.M2 / "locked_protocol.json", matrix["module2_protocol_SHA256"])
    old_m3 = common.read(common.M3 / "protection_receipt.json", matrix["module3_receipt_SHA256"])
    frozen, params = common.verify_sources()
    assert frozen["ei_checkpoint_sha256"] == old_m2["checkpoint_sha256"]
    common.pin(common.M2 / "scores_readout.py", old_m2["readout_sha256"])
    common.pin(common.M3 / "protected_writeback.py", old_m3["rule_sha256"])
    ancestors = common.read(R / "ei_m3_confirmed_flip_mixed119_20261123/protocol.json")["source_SHA256"]
    for p in [common.CHECK / "frozen_writeback.py", common.HOLD / "evaluate.py"]:
        common.pin(p, ancestors["reproduction/" + str(p.relative_to(R)).replace("\\", "/")])
    for key, name in [("feature_code_sha256", "fit.py"), ("fit_sealed_sha256", "fit_sealed.json")]:
        common.pin(R / "ei_m3_spatial_evidence_matched_20261123" / name, frozen[key])
    common.pin(R / "ei_dsmil_patch_interface_20261108/median_readout.py", m1["code_SHA256"][
        "reproduction/ei_dsmil_patch_interface_20261108/median_readout.py"])
    common.pin(R / "ei_formal_Test_fixed8_20261116/single_label_metrics.py",
               "8a6baefa2336f7f9cdc4b78c1660c428c7ebc598ae289d5882de61ca415fad37")
    head = common.Module2ScoreReadout(common.pin(common.M2 / "fixed_heads.json", old_m2["fixed_head_sha256"])).eval()
    export = common.read(MATRIX / "verified_remote/completed.json",
                         "2031395032dfd7f785ccc36c45649bd058227af38ba9c0e6427fff0503cf6fc3")
    assert export["optimizer_updates"] == 0 and export["model_state_unchanged"] and export["dev_module1_exact"]
    old_rows = csv_rows(common.pin(MATRIX / "per_record_predictions.csv",
                       "ca738436c24119b02ae24560317b84db618183a650a68c1e890ff6c663aff4ff"))
    m2_history = csv_rows(common.pin(MEDIAN_AUDIT / "overall_metrics.csv",
                         "c78d453ca1863cd2f4779fee10988a3783f148aed778732eaac56a1d8fc41bf1"))

    metrics, by_class, predictions, summary = [], [], [], {}
    q = torch.from_numpy
    rosters = {}
    for name, key in [("development79", "val"), ("formal_test79", "test")]:
        pack = read_cache(name, key, export, m1["annotation_SHA256"][key])
        rosters[name] = set(pack["ids"])
        selected = common.branch(pack, True)
        y = pack["labels"]
        first = selected["single"]
        original = pack["plain_single"]
        for combo, scores in [("000", original), ("100", first)]:
            check_logits(pack, [row for row in old_rows if row["split"] == name and row["combination"] == combo], scores, {})
        previous_scores, previous_commit, previous_confirm, previous_apply = common.compute(selected, "111", head, params)
        check_logits(pack, [row for row in old_rows if row["split"] == name and row["combination"] == "111"], previous_scores,
                     dict(module2_committed=previous_commit, module3_confirmed=previous_confirm, module3_applied=previous_apply))

        counts, offsets = selected["counts"], selected["offsets"]
        bags = [q(selected["slice_scores"][lo:hi]) for lo, hi in zip(offsets[:-1], offsets[1:])]
        with torch.inference_mode():
            oct_mean = q(selected["mean_oct"])
            oct_median = CenteredMedianEvidence()(oct_mean, bags)
            f = q(selected["f"])
            g = q(selected["g"]).unsqueeze(-1)
            mean = (torch.stack((f, oct_mean), dim=1) * g).sum(1).numpy()
            agg = (torch.stack((f, oct_median), dim=1) * g).sum(1).numpy()
        m2 = np.where((counts == 3)[:, None], mean, agg)
        commit = m2.argmax(1) != agg.argmax(1)
        assert not (commit & (counts != 3)).any()
        assert np.array_equal(m2[counts != 3], agg[counts != 3])
        assert np.array_equal(m2[counts == 1], first[counts == 1])

        proposal = common.candidate(selected, m2, params)[0]["flip_only"]
        _, confirm = common.confirm_oct_flip(m2, proposal, selected["slice_scores"], offsets)
        final, apply = common.guarded_writeback(m2, proposal, confirm, commit)
        assert np.array_equal(final[~apply], m2[~apply])
        assert np.array_equal(apply, (final.argmax(1) != m2.argmax(1)))
        conditions = [("000", "original_EI", original, original), ("100", "current_M1", first, original),
                      ("110", "current_M1_M2", m2, first), ("111", "current_M1_M2_previous_M3", final, m2)]
        for combo, variant, logits, baseline in conditions:
            stats, cls, _ = common.outcomes(name, combo, logits, y, original)
            if combo == "110":
                historical = next(row for row in m2_history if row["split"] == name
                                  and row["variant"] == "mean_only_for_K3_diagnostic")
                assert stats["correct"] == int(historical["correct"])
                assert all(stats[k] == float(historical["accuracy" if k == "Accuracy" else k]) for k in METRICS)
            prev_ok, now_ok = baseline.argmax(1) == y, logits.argmax(1) == y
            metrics.append(dict(variant=variant, **stats, preceding_correct=int(prev_ok.sum()),
                                repaired_vs_preceding=int((~prev_ok & now_ok).sum()),
                                new_errors_vs_preceding=int((prev_ok & ~now_ok).sum())))
            by_class.extend(dict(variant=variant, **record) for record in cls)
        for i, rid in enumerate(pack["ids"]):
            predictions.append(dict(split=name, record_id=rid, truth=common.CLASS_NAMES[y[i]], oct_count=int(counts[i]),
                m2_bypass_commit=bool(commit[i]), m3_proposed=bool(proposal[i].argmax() != m2[i].argmax()),
                m3_confirmed=bool(confirm[i]), m3_blocked_by_m2=bool(confirm[i] and commit[i]), m3_applied=bool(apply[i]),
                **{variant + "_prediction": common.CLASS_NAMES[z[i].argmax()] for _, variant, z, _ in conditions},
                **{variant + "_" + k + "_logit": float(z[i, j])
                   for _, variant, z, _ in conditions for j, k in enumerate(common.CLASS_NAMES)}))
        summary[name] = dict(rows=len(y), previous_full_pipeline_exact=True, module2_correct=int((m2.argmax(1)==y).sum()),
            complete_correct=int((final.argmax(1)==y).sum()), bypass_commits=int(commit.sum()),
            proposed=int((proposal.argmax(1) != m2.argmax(1)).sum()), confirmed=int(confirm.sum()),
            blocked=int((confirm & commit).sum()), applied=int(apply.sum()))
    assert rosters["development79"].isdisjoint(rosters["formal_test79"])
    for relative, digest in common.HASHES.copy().items():
        assert hashlib.sha256((R.parent / relative).read_bytes()).hexdigest() == digest
    save("overall_metrics.csv", metrics)
    save("per_class_metrics.csv", by_class)
    save("per_record.csv", predictions)
    with (HERE / "receipt.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(cohorts=summary, inputs=common.HASHES, model_updates=0, new_forward_calls=0,
                       test_previously_used=True, test_informed_m2_selection=True, patient_independence="UNKNOWN"),
                  stream, indent=2, ensure_ascii=False)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
