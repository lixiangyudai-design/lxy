from pathlib import Path
import csv
import hashlib
import json

import numpy as np

HERE = Path(__file__).resolve().parent
REMOTE = HERE / "verified_remote"
CLASSES = ("no_amd", "dry_amd", "pcv", "wet_amd")
SCORE_KEYS = {
    "holdout122": ("new_EI_MSRA_single", "new_EI_MSRA_mean"),
    "dev79": ("single_logits", "native_mean_logits"),
}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def analyze():
    protocol = load_json(HERE / "protocol.json")
    receipt = load_json(REMOTE / "completed.json")
    remote_hashes = load_json(REMOTE / "remote_SHA256.json")
    assert all(sha256(REMOTE / name) == value for name, value in remote_hashes.items())
    assert sha256(REMOTE / "brightness_outputs.npz") == receipt["output_SHA256"]
    assert sha256(HERE / "expected.npz") == protocol["expected_SHA256"]
    assert not receipt["test_read"] and not receipt["training"] and receipt["parameter_updates"] == 0
    rows, summary = [], []
    with (
        np.load(HERE / "expected.npz", allow_pickle=False) as locked,
        np.load(REMOTE / "brightness_outputs.npz", allow_pickle=False) as output,
    ):
        for name, keys in SCORE_KEYS.items():
            assert receipt["cohorts"][name]["state"] == "PASS_EXACT_UNPERTURBED_AND_RUN"
            source = protocol["source_caches"][name]
            path = HERE.parent / source["path"]
            assert sha256(path) == source["sha256"]
            prefix = name + "_"
            indices = locked[prefix + "indices"]
            assert np.array_equal(indices, output[prefix + "indices"])
            assert len(indices) == receipt["cohorts"][name]["n"]
            with np.load(path, allow_pickle=False) as cache:
                assert np.array_equal(cache["ids"], locked[prefix + "all_ids"])
                assert np.array_equal(cache["ids"][indices], locked[prefix + "ids"])
                assert (cache["counts"][indices] == 2).all()
                assert np.array_equal(cache[keys[0]][indices], locked[prefix + "anchor"])
                assert np.array_equal(cache[keys[1]][indices], output[prefix + "pooled"][:, 1])
                labels = cache["labels"]
                dual = cache["counts"] == 2
                anchor = cache[keys[0]].argmax(axis=1)
                mean = cache[keys[1]].argmax(axis=1)
            guarded = mean.copy()
            kept = {"correction": 0, "new_error": 0, "changed_error": 0}
            seen = kept.copy()
            for row_index, index in enumerate(indices):
                original, proposed, truth = anchor[index], mean[index], labels[index]
                result = "new_error" if original == truth else "correction" if proposed == truth else "changed_error"
                second = output[prefix + "second"][row_index].astype(np.float64)
                pooled = output[prefix + "pooled"][row_index].astype(np.float64)
                assert np.isfinite(second).all() and np.isfinite(pooled).all()
                assert np.array_equal(second[1], locked[prefix + "second_view"][row_index])
                second_margin = second[:, proposed] - second[:, original]
                pooled_margin = pooled[:, proposed] - pooled[:, original]
                stable = bool((second_margin > 0).all())
                if not stable:
                    guarded[index] = original
                seen[result] += 1
                kept[result] += int(stable)
                for gain_index, gain in enumerate(protocol["gains"]):
                    rows.append({
                        "cohort": name, "record_index_0based": int(index),
                        "record_id": locked[prefix + "ids"][row_index],
                        "perturbed_second_OCT": locked[prefix + "second_path"][row_index],
                        "truth": CLASSES[truth], "original_anchor_prediction": CLASSES[original],
                        "unperturbed_mean_prediction": CLASSES[proposed], "unperturbed_change": result,
                        "brightness_gain": gain, "second_view_prediction": CLASSES[second[gain_index].argmax()],
                        "second_view_proposed_minus_anchor_logit": second_margin[gain_index],
                        "recomputed_mean_prediction": CLASSES[pooled[gain_index].argmax()],
                        "recomputed_mean_proposed_minus_anchor_logit": pooled_margin[gain_index],
                        "keep_change_under_fixed_rule": stable,
                        **{f"second_view_logit_{cls}": second[gain_index, c] for c, cls in enumerate(CLASSES)},
                        **{f"recomputed_mean_logit_{cls}": pooled[gain_index, c] for c, cls in enumerate(CLASSES)},
                    })
            summary.append({
                "cohort": name, "total_records": len(labels), "dual_OCT_records": int(dual.sum()),
                "eligible": len(indices), "corrections": seen["correction"], "new_errors": seen["new_error"],
                "changed_errors": seen["changed_error"], "kept_corrections": kept["correction"],
                "kept_new_errors": kept["new_error"], "kept_changed_errors": kept["changed_error"],
                "dual_anchor_correct": int((anchor[dual] == labels[dual]).sum()),
                "dual_mean_correct": int((mean[dual] == labels[dual]).sum()),
                "dual_guarded_mean_correct": int((guarded[dual] == labels[dual]).sum()),
            })
    assert len(rows) == 3 * sum(item["eligible"] for item in summary)
    write_csv(HERE / "per_record_brightness_scores.csv", rows)
    write_csv(HERE / "cohort_summary.csv", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    analyze()
