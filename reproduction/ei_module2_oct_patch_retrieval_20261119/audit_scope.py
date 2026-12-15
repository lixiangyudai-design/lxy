"""Read-only file integrity, record alignment, and approved split inventory."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPRO = HERE.parent
CHAIN = REPRO / "ei_correction_calibration_protocol_20261118"
HELPER = REPRO / "ei_dsmil_patch_interface_20261108/integration_helpers.py"
EARLY = REPRO / "ei_pre_int_evidence_20261118"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)


def protected_paths(local):
    evidence = CHAIN / "verified_download" if local else CHAIN
    lock = read(CHAIN / "execution_lock.json")
    paths = {ROOT / k: v for k, v in lock["source_SHA256"].items()}
    for k in ("configs/EI.json", "configs/OCT.json", "configs/CFP.json", "mapping.json",
              "collections/upstream_unique/anno.txt", "collections/calibration97/anno.txt"):
        paths[CHAIN / k] = lock["payload_SHA256"][k]
    paths.update({
        HELPER: "2b21f49fa0670651bbb3819921ce2e1a0123b6010cb2ab0a8f4f1ccff68daeae",
        CHAIN / "split_execution.json": "1e6627a769e72218dfdeab8d6cb46bc46937b92e1135c108f193fac7f4a80aaa",
        CHAIN / "collections/development122/anno.txt": "35f0d1347ea480735432fc7e850ee3af5f7738960b8ff2bca4adfdd661e98be2",
        evidence / "calibration97_outputs.npz": "c32bfe39b8f37177ae8adf8c2bd635ff13993501a611d6605005edd28e4aff2e",
        EARLY / "first_stage_calibration97.npz": "e1db26333ed650b79e644c3bfb4a48d56f9654727d0b2a1ee62b8d4e0e869add",
        ROOT / "weights/dinov2_vitb14_reg4_pretrain.pth": read(CHAIN / "protocol_locked.json")["foundation_SHA256"],
    })
    for phase in ("CFP", "OCT", "EI"):
        checkpoint = evidence / f"checkpoints/{phase}/runs_0/best_model.pkl"
        paths[checkpoint] = read(evidence / f"stages/{phase}/completed.json")["checkpoint_SHA256"]
    assert paths[evidence / "checkpoints/EI/runs_0/best_model.pkl"] == (
        "6d2c61ceaeadece3743fc4fd97eca78b909cb30c93878d438bf26fff7d213bee")
    if local:
        paths[REPRO / "模块一_跨阶段OCT证据补充_20261118.md"] = (
            "1799242634720bb55b8e0ecf6ef5caa9adfec86a5f76d22c7986cf4a0c36071c")
    return paths


def hashes(paths):
    observed = {str(path): sha(path) for path in paths}
    assert all(observed[str(path)] == expected for path, expected in paths.items())
    return observed


def audit_records(image_root):
    roles = (("upstream_unique", "upstream_ids"), ("calibration97", "calibration_ids"),
             ("development122", "development_ids"))
    split, mapping = (read(CHAIN / name) for name in ("split_execution.json", "mapping.json"))
    assert mapping == {"no_amd": 0, "dry_amd": 1, "pcv": 2, "wet_amd": 3}
    previous_ids, previous_paths = set(), set()
    stat = {}
    for name, role in roles:
        ann = CHAIN / f"collections/{name}/anno.txt"
        rows = [line.rsplit("\t", 1) for line in ann.read_text(encoding="utf-8-sig").splitlines()]
        ids = [rid for rid, _ in rows]
        assert ids == split[role] and len(ids) == len(set(ids))
        assert not set(ids) & (previous_ids | set(split["quarantine_ids"]))
        previous_ids.update(ids)
        paths, counts, classes, cfp_counts = set(), Counter(), Counter(), Counter()
        for rid, name_label in rows:
            cfp, octs = (part.split() for part in rid.split(","))
            assert cfp and all(x.startswith("cfp-448x448/") for x in cfp) and octs
            assert len(cfp) == len(set(cfp))
            assert len(octs) == len(set(octs)) and all(x.startswith("oct/") for x in octs)
            assert name_label in mapping
            classes[name_label] += 1
            counts[len(octs)] += 1
            cfp_counts[len(cfp)] += 1
            paths.update(cfp + octs)
        assert all((image_root / p).is_file() for p in paths)
        assert not previous_paths & paths
        previous_paths.update(paths)
        stat[name] = dict(records=len(ids), slices=sum(k * v for k, v in counts.items()),
                          K=dict(sorted(counts.items())), cfp_candidates=dict(sorted(cfp_counts.items())),
                          labels=dict(classes), image_paths=len(paths))
    return dict(splits=stat, classes=mapping, patient_independence="UNKNOWN",
                identity_from_filename=False, Test=False)


if __name__ == "__main__":
    mode, image_root = sys.argv[1:]
    assert mode in ("before", "after")
    protected = hashes(protected_paths(local=True))
    if mode == "before":
        prior = HERE / "local_integrity_before.json"
        if prior.exists():
            assert read(prior) == protected
        else:
            save(prior, protected)
        save(HERE / "record_audit.json", audit_records(Path(image_root)))
    else:
        assert protected == read(HERE / "local_integrity_before.json")
        save(HERE / "local_integrity_after.json", dict(changed_original_files=[], hashes=protected))
