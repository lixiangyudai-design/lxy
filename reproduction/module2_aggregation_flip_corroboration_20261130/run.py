"""Screen one parameter-free aggregation safeguard and replay its locked outputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from aggregator import supported_aggregation

HERE = Path(__file__).resolve().parent
R = HERE.parent
PILOT = R / "module2_diff01_pilot_20261130"
MATRIX = R / "ei_improved_three_module_factorial_20261130"
M1 = R / "msra_extra_oct_selector_formal_20261128"
OLD = R / "module2_diff01_locked_evaluation_20261130"
sys.path.insert(0, str(PILOT))
import fit_and_score as current

NAMES = current.shared.CLASS_NAMES
HASHES = {}
METRICS = ("accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1", "mAP", "mAUC", "mS2")


def pin(path, reference=None):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert reference is None or digest == reference, path
    HASHES[path] = digest
    return digest


def write_json(name, value):
    with (HERE / name).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)


def table(name, rows):
    with (HERE / name).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def paths():
    pin(PILOT / "fit_and_score.py", "82f5be4727e08e70ac2d44baedd06cd28c642e3b8e24aa1a94265c84d05ecb7f")
    pin(PILOT / "protocol.json", "fcffcb2d6b6044150cb5402957cd160b03dcf7e4b99e6f444b3303638d03a722")
    pin(M1 / "test_protocol.json", "2109be2960446dde33507ea64732323ff4cbde70ca722a23c89aa9a665f84d96")
    pin(MATRIX / "score_matrix.py", "70305190c64a70e675fd2dc06deb143b43d5d8f69af8b4b09116dae1e2c2e0b7")
    pin(R / "ei_dsmil_patch_interface_20261108/median_readout.py", "bebb5ae8fa9ccfcf2823b5d58a8d6f4f1502b225a4157056ab744ae970e3157a")
    pin(R / "ei_formal_Test_fixed8_20261116/single_label_metrics.py", "8a6baefa2336f7f9cdc4b78c1660c428c7ebc598ae289d5882de61ca415fad37")


def roster(data, split, ordered):
    key = current.read(M1 / "test_protocol.json")["annotation_SHA256"][split]
    anno = R.parent / f"datasplit/mmc-amd_{split}/anno.txt"
    pin(anno, key)
    pairs = [line.rsplit("\t", 1) for line in anno.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    ids = data["ids"]
    actual = [(record, NAMES[y]) for record, y in zip(ids, data["labels"])]
    assert len(ids) == len(set(ids)) == len(pairs)
    assert dict(actual) == dict(pairs)
    assert not ordered or actual == [tuple(line) for line in pairs]
    assert [len(i.split(",", 1)[1].split()) for i in ids] == data["counts"].tolist()


def train_data():
    protocol = current.read(PILOT / "protocol.json")
    digests = protocol["input_sha256s"]
    tkey = "ei_current_three_module_ablation_sdpa_fixed_20261116/verified_download/MSRA_ON_train610.npz"
    rkey = "ei_raw_patch_region_probe_20261108/verified_download/train_raw_regions.npz"
    for key in (tkey, rkey):
        pin(R / key, digests[key])
    pin(M1 / "coefficients.npz", digests["module1_coefficients"])
    pin(M1 / "frozen_selector.py", "5b116251a27169c0b8fd934e2cdd718decfe5d734ad80874344087acf1c5e56b")
    seals = PILOT / "verified_remote/SHA256.json"
    pin(seals, "a7fdf5ead9097a7372fb77add00c2ddba93f5b6d5d68a912a6db47bafb474a83")
    for name, digest in current.read(seals).items():
        pin(seals.parent / name, digest)
    train, _ = current.selected_train(protocol)
    roster(train, "train", ordered=False)
    raw = current.arrays(R / tkey, digests[tkey])
    regions = current.arrays(R / rkey, digests[rkey])
    coeff = current.arrays(M1 / "coefficients.npz", digests["module1_coefficients"])
    rows, x, g = current.features(raw["single_logits"], raw["native_per_view_OCT_logits"],
                                  regions["OCT_regions"], train["counts"], train["offsets"])
    pending = rows[(raw["single_logits"][rows].argmax(1) == 2) & (current.decision(coeff, x, g) > 0)]
    unverified = pending[train["counts"][pending] != 2]
    valid = ~np.isin(np.arange(len(train["ids"])), unverified)
    return train, valid


def eval_inputs(key):
    archive = MATRIX / "verified_remote"
    done = archive / "completed.json"
    pin(done, "2031395032dfd7f785ccc36c45649bd058227af38ba9c0e6427fff0503cf6fc3")
    receipt = current.read(done)
    assert receipt["model_state_unchanged"] and receipt["optimizer_updates"] == 0 and receipt["dev_module1_exact"]
    name = {"val": "development79", "test": "formal_test79"}[key]
    cache = archive / (name + ".npz")
    sha = receipt["exports"][name]["SHA256"]
    pin(cache, sha)
    pack = current.arrays(cache, sha)
    data = current.shared.branch(pack, True)
    data.update(ids=pack["ids"], labels=pack["labels"], plain=pack["plain_single"])
    assert len(data["ids"]) == 79
    roster(data, key, ordered=True)
    return data, name


def scores(data, cohort, valid):
    single, aggregate = current.originals(data)
    counts, offsets = data["counts"], data["offsets"]
    result, votes, permit = supported_aggregation(single, aggregate, counts, offsets, data["slice_scores"])
    gold = data["labels"]
    stats, recall = [], {}
    outputs = {"module1": single, "old_aggregate": aggregate, "majority_supported": result}
    if "plain" in data:
        eligible, _, _, _ = current.examples(data, single, aggregate)
        outputs.update(same_chain_EI=data["plain"], old_fixed_fallback=np.where(eligible[:, None], single, aggregate))
    for variant, logits in outputs.items():
        row = current.scores(variant, logits[valid], single[valid], gold[valid])
        stats.append(dict(cohort=cohort, N=int(valid.sum()), **row))
        recall[variant] = current.shared.evaluate(logits[valid], gold[valid])["metrics"]["softmax"]["recall"]
    old, proposed, new = single.argmax(1), aggregate.argmax(1), result.argmax(1)
    records = []
    for i in np.flatnonzero(valid):
        lo, hi = offsets[i:i+2]
        records.append(dict(cohort=cohort, record_id=data["ids"][i], truth=NAMES[gold[i]], oct_count=counts[i],
                            slice_predictions="|".join(NAMES[k] for k in data["slice_scores"][lo:hi].argmax(1)),
                            module1=NAMES[old[i]], aggregate=NAMES[proposed[i]], updated=NAMES[new[i]],
                            votes_for_aggregate=int(votes[i]), original_flip=bool(old[i] != proposed[i]),
                            allowed_flip=bool(old[i] != proposed[i] and permit[i]),
                            repaired=bool(old[i] != gold[i] == new[i]), new_error=bool(old[i] == gold[i] != new[i]),
                            **{f"{variant}_{label}_logit": float(logits[i, j])
                               for variant, logits in outputs.items() for j, label in enumerate(NAMES)}))
    return stats, recall, records


def decide(stats, recall):
    by_variant = {r["variant"]: r for r in stats}
    a, b, c = (by_variant[k] for k in ("module1", "old_aggregate", "majority_supported"))
    return dict(greater_correct=c["correct"] > a["correct"], macro_f1_increased=c["Macro_F1"] > a["Macro_F1"],
                macro_f1_preserved=c["Macro_F1"] >= a["Macro_F1"], mAP_preserved=c["mAP"] >= b["mAP"],
                class_recall_preserved=bool(np.all(np.array(recall["majority_supported"]) >= recall["module1"])))


def compare_historical(stats, cohort):
    source = OLD / "overall_metrics.csv"
    pin(source, "86d50194f63aab30531a5882410f7e9d0033b9bceeb176405369d8bfae93f481")
    history = {r["variant"]: r for r in read_csv(source) if r["split"] == cohort}
    by_variant = {r["variant"]: r for r in stats}
    for actual, expected in [("old_aggregate", "original_aggregation"), ("old_fixed_fallback", "fixed_fallback")]:
        assert all(by_variant[actual][k] == float(history[expected][k]) for k in ("correct", *METRICS))


def source_snapshot():
    for path, sha in HASHES.copy().items():
        pin(path, sha)
    return {str(p.relative_to(R.parent)): sha for p, sha in HASHES.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["screen", "test"])
    args = parser.parse_args()
    locks = {name: pin(HERE / name) for name in ("protocol.json", "aggregator.py", "run.py")}
    paths()
    if args.stage == "screen":
        train, verified = train_data()
        tstats, _, tdetails = scores(train, "verified_training_subset", verified)
        dev, devname = eval_inputs("val")
        assert set(dev["ids"]).isdisjoint(train["ids"])
        dstats, recall, ddetails = scores(dev, devname, np.ones(79, dtype=bool))
        compare_historical(dstats, devname)
        checks = decide(dstats, recall)
        table("screen_metrics.csv", tstats + dstats)
        table("training_predictions.csv", tdetails)
        table("development_predictions.csv", ddetails)
        payload = dict(development_passed=all(checks.values()), locks=locks, development_checks=checks,
                       training_verified_rows=int(verified.sum()), training_excluded=int((~verified).sum()),
                       model_forward_calls=0, parameter_updates=0, test_read=False, inputs=source_snapshot())
        write_json("screen_receipt.json", payload)
        print(json.dumps(payload["development_checks"]))
    else:
        previous = current.read(HERE / "screen_receipt.json")
        assert previous["development_passed"] and not previous["test_read"] and previous["locks"] == locks
        pin(HERE / "screen_receipt.json")
        test, name = eval_inputs("test")
        stats, recall, details = scores(test, name, np.ones(79, dtype=bool))
        compare_historical(stats, name)
        table("formal_test_metrics.csv", stats)
        table("formal_test_predictions.csv", details)
        table("formal_test_recall.csv", [dict(variant=m, class_name=c, recall=v)
              for m, values in recall.items() for c, v in zip(NAMES, values)])
        checks = decide(stats, recall)
        write_json("formal_test_receipt.json", dict(test_checks=checks, locks=locks, inputs=source_snapshot(),
                  previously_used_test=True, patient_independence="UNKNOWN", model_forward_calls=0,
                  parameter_updates=0))
        print(json.dumps(checks))


if __name__ == "__main__":
    main()
