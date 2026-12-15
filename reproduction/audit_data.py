"""Read-only MMC-AMD split/image audit; never writes or displays source images."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path, PurePosixPath
import re
import sys

import cv2
import numpy as np


SPLITS = ("train", "val", "test")
MODALITIES = ("cfp", "oct")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path("D:/桌面文件/复现实验/数据集/mmc-amd-images/mmc-amd/ImageData")


def canonical_relative(value: str) -> str:
    """Normalize Windows case/separators without changing files or split text."""
    return value.replace("\\", "/").casefold()


def inferred_identity(relative: str) -> dict:
    """Parse filename identifiers, with no claim of clinical identity validation."""
    stem = PurePosixPath(relative.replace("\\", "/")).stem
    disease = re.fullmatch(r"[fo]-([dpw])-((?:ICG-\d+|XH\d+|C\d+|\d+))(?:-([lr]))?(?:_\d+)?", stem, re.I)
    if disease:
        return {
            "status": "parseable_filename_patient_token",
            "patient_token": disease.group(2).upper(),
            "eye": (disease.group(3) or "unknown").lower(),
            "evidence": "disease filename [f/o]-[d/p/w]-[numeric/ICG-/C/XH]id[-l/r][_slice]; preserve source-ID prefixes",
        }
    healthy = re.fullmatch(r"[fo]-h-(\d+)(?:_\d+)?", stem, re.I)
    if healthy:
        return {
            "status": "healthy_patient_id_unresolved",
            "approximate_stem_token": healthy.group(1),
            "evidence": "h-prefix numeric stem is not established as a patient identifier",
        }
    return {"status": "unrecognized_patient_id", "evidence": "no supported filename grammar"}


def read_splits(split_root: Path, mapping: dict, data_root: Path):
    references = []
    rows = {}
    errors = []
    manifests = {}
    resolved_root = data_root.resolve()
    for split in SPLITS:
        manifest = split_root / f"mmc-amd_{split}" / "anno.txt"
        try:
            raw = manifest.read_bytes()
            content = raw.decode("utf-8-sig")
        except (OSError, UnicodeError) as exc:
            errors.append({"split": split, "error": "manifest_read_error", "detail": str(exc)})
            rows[split] = []
            continue
        manifests[split] = {"path": str(manifest.resolve()), "sha256": hashlib.sha256(raw).hexdigest()}
        rows[split] = []
        for number, line in enumerate(content.splitlines(), 1):
            if not line.strip():
                errors.append({"split": split, "line": number, "error": "blank_annotation_line"})
                continue
            columns = line.split("\t")
            if len(columns) != 2:
                errors.append({"split": split, "line": number, "error": "expected_path_and_label_tab_columns"})
                continue
            groups, label = columns[0].split(","), columns[1].strip()
            if len(groups) != 2 or label not in mapping:
                errors.append({"split": split, "line": number, "error": "invalid_modalities_or_label", "label": label})
                continue
            row = {"line": number, "label": label, "modalities": {}, "identities": {}}
            for modality, group in zip(MODALITIES, groups):
                paths = group.split()
                row["modalities"][modality] = paths
                row["identities"][modality] = [inferred_identity(p) for p in paths]
                if not paths:
                    errors.append({"split": split, "line": number, "modality": modality, "error": "empty_modality"})
                for relative in paths:
                    normalized = relative.replace("\\", "/")
                    pure = PurePosixPath(normalized)
                    path = data_root / normalized
                    valid = not pure.is_absolute() and not re.match(r"^[A-Za-z]:", normalized)
                    valid = valid and path.resolve().is_relative_to(resolved_root)
                    if not valid:
                        errors.append({"split": split, "line": number, "path": relative, "error": "path_outside_data_root"})
                        continue
                    references.append({"split": split, "line": number, "modality": modality, "label": label, "relative_path": normalized})
            rows[split].append(row)
    return rows, references, errors, manifests


def audit_image(item):
    relative, data_root = item
    result = {"relative_path": relative, "exists": False, "decoded": False, "hwc3": False}
    path = data_root / relative
    try:
        result["exists"] = path.is_file()
        if not result["exists"]:
            result["error"] = "missing_file"
            return result
        encoded_bytes = path.read_bytes()
        result["bytes"] = len(encoded_bytes)
        result["encoded_sha256"] = hashlib.sha256(encoded_bytes).hexdigest()
        if not encoded_bytes:
            result["error"] = "empty_file"
            return result
        # Python Unicode file I/O + imdecode matches the reproduction dataloader.
        encoded = np.frombuffer(encoded_bytes, dtype=np.uint8)
        image_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image_bgr is None:
            result["error"] = "imdecode_returned_none"
            return result
        result["decoded"] = True
        result["shape"] = list(image_bgr.shape)
        result["dtype"] = str(image_bgr.dtype)
        result["hwc3"] = image_bgr.ndim == 3 and image_bgr.shape[2] == 3 and min(image_bgr.shape[:2]) > 0
        if not result["hwc3"]:
            result["error"] = "invalid_decoded_hwc3"
            return result
        image_rgb = np.ascontiguousarray(image_bgr[:, :, ::-1])
        pixel_hash = hashlib.sha256()
        pixel_hash.update(json.dumps(list(image_rgb.shape)).encode("ascii"))
        pixel_hash.update(str(image_rgb.dtype).encode("ascii"))
        pixel_hash.update(image_rgb.tobytes())
        result["decoded_rgb_sha256"] = pixel_hash.hexdigest()
    except (OSError, ValueError, cv2.error) as exc:
        result["error"] = type(exc).__name__
        result["detail"] = str(exc)
    return result


def overlap_groups(files, references, hash_field):
    refs_by_path = defaultdict(list)
    for ref in references:
        refs_by_path[canonical_relative(ref["relative_path"])].append(ref)
    by_hash = defaultdict(list)
    for file in files:
        if hash_field in file:
            by_hash[file[hash_field]].append(file["relative_path"])
    result = []
    for digest, paths in by_hash.items():
        refs = [r for p in paths for r in refs_by_path[canonical_relative(p)]]
        splits = sorted({r["split"] for r in refs})
        if len(splits) > 1:
            result.append({"sha256": digest, "splits": splits, "paths": sorted(paths), "references": refs})
    return sorted(result, key=lambda x: x["sha256"])


def identity_summary(rows):
    per_split = {}
    patient_sets, approximate_sets = {}, {}
    pair_inconsistencies = []
    for split, split_rows in rows.items():
        status = Counter()
        patients, approximate = set(), set()
        for row in split_rows:
            row_ids = []
            for modality in MODALITIES:
                parsed = row["identities"][modality]
                for identity in parsed:
                    status[identity["status"]] += 1
                    if "patient_token" in identity:
                        patients.add(identity["patient_token"])
                    if "approximate_stem_token" in identity:
                        approximate.add(identity["approximate_stem_token"])
                row_ids.append({i["patient_token"] for i in parsed if "patient_token" in i})
            if row_ids[0] and row_ids[1] and row_ids[0] != row_ids[1]:
                pair_inconsistencies.append({"split": split, "line": row["line"], "cfp_tokens": sorted(row_ids[0]), "oct_tokens": sorted(row_ids[1])})
        patient_sets[split], approximate_sets[split] = patients, approximate
        per_split[split] = {"reference_status_counts": dict(status), "parseable_filename_patient_token_count": len(patients), "healthy_approximate_stem_count": len(approximate)}
    overlaps = {}
    for a, b in combinations(SPLITS, 2):
        certain = sorted(patient_sets[a] & patient_sets[b])
        approximate = sorted(approximate_sets[a] & approximate_sets[b])
        overlaps[f"{a}__{b}"] = {
            "parseable_filename_patient_token_overlap_count": len(certain),
            "parseable_filename_patient_tokens": certain,
            "healthy_approximate_stem_overlap_count": len(approximate),
            "healthy_approximate_stem_tokens": approximate,
        }
    return {
        "interpretation": "Disease numeric/ICG-/C/XH IDs are reliably parseable filename tokens, not independently validated clinical patient identifiers; prefixes are kept as separate ID namespaces. Healthy h-prefix stems are unresolved and must not be treated as patient IDs. Token overlap alone does not establish leakage; absence does not prove patient-disjoint splits.",
        "by_split": per_split,
        "cross_split": overlaps,
        "paired_modality_filename_token_mismatches": pair_inconsistencies,
        "patient_disjointness_verified": False,
    }


def run_audit(data_root: Path, split_root: Path, workers: int):
    mapping_path = split_root / "mapping_mmc-amd.json"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8-sig"))
    rows, references, manifest_errors, manifests = read_splits(split_root, mapping, data_root)
    unique_paths = sorted({r["relative_path"] for r in references})
    with ThreadPoolExecutor(max_workers=workers) as pool:
        files = list(pool.map(audit_image, ((p, data_root) for p in unique_paths)))
    by_path = {r["relative_path"]: r for r in files}
    split_summary = {}
    path_sets = {}
    for split in SPLITS:
        split_refs = [r for r in references if r["split"] == split]
        path_counts = Counter(canonical_relative(r["relative_path"]) for r in split_refs)
        path_sets[split] = set(path_counts)
        split_summary[split] = {
            "samples": len(rows[split]),
            "class_counts": {label: sum(r["label"] == label for r in rows[split]) for label in mapping},
            "image_references": len(split_refs),
            "unique_referenced_files": len(path_counts),
            "references_by_modality": dict(Counter(r["modality"] for r in split_refs)),
            "shape_counts_by_modality": {
                modality: dict(Counter("x".join(map(str, by_path[r["relative_path"]].get("shape", []))) for r in split_refs if r["modality"] == modality and by_path[r["relative_path"]]["decoded"]))
                for modality in MODALITIES
            },
            "repeated_references_within_split": {p: n for p, n in path_counts.items() if n > 1},
        }
    relative_intersections = {
        f"{a}__{b}": {"count": len(path_sets[a] & path_sets[b]), "paths": sorted(path_sets[a] & path_sets[b])}
        for a, b in combinations(SPLITS, 2)
    }
    encoded_overlaps = overlap_groups(files, references, "encoded_sha256")
    pixel_overlaps = overlap_groups(files, references, "decoded_rgb_sha256")
    file_errors = [f for f in files if "error" in f]
    identity = identity_summary(rows)
    technical_blockers = []
    if manifest_errors:
        technical_blockers.append("annotation_or_path_errors")
    if file_errors:
        technical_blockers.append("missing_unreadable_undecodable_or_invalid_hwc3_files")
    if identity["paired_modality_filename_token_mismatches"]:
        technical_blockers.append("paired_modalities_have_inconsistent_parseable_filename_ids")
    integrity_blockers = []
    if any(x["count"] for x in relative_intersections.values()):
        integrity_blockers.append("same_relative_file_referenced_across_official_splits")
    if encoded_overlaps or pixel_overlaps:
        integrity_blockers.append("identical_encoded_or_decoded_image_content_across_official_splits")
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(data_root.resolve()),
        "split_root": str(split_root.resolve()),
        "workers": workers,
        "decoder": "Path.read_bytes -> np.frombuffer(uint8) -> cv2.imdecode(IMREAD_COLOR) -> RGB; Unicode-safe file I/O",
        "scope": "All referenced CFP/OCT alternatives in official train/val/test annotations; no source images are displayed, transmitted or modified. Balanced training split is intentionally not used.",
        "inference_selection_note": "Official loader randomly chooses one listed image per modality in training, and sorted(paths)[0] in evaluation. This audit checks every listed alternative, not only the first.",
        "manifests": manifests,
        "mapping": mapping,
        "split_summary": split_summary,
        "totals": {"samples": sum(len(v) for v in rows.values()), "image_references": len(references), "unique_files": len(files), "existing_files": sum(f["exists"] for f in files), "decoded_files": sum(f["decoded"] for f in files), "valid_hwc3_files": sum(f["hwc3"] for f in files)},
        "manifest_errors": manifest_errors,
        "file_errors": file_errors,
        "relative_path_intersections": relative_intersections,
        "encoded_sha256_cross_split_duplicates": encoded_overlaps,
        "decoded_rgb_sha256_cross_split_duplicates": pixel_overlaps,
        "approximate_patient_identity": identity,
        "decision": {
            "technical_training_blocked": bool(technical_blockers),
            "evaluation_integrity_blocked": bool(integrity_blockers),
            "training_blocked": bool(technical_blockers or integrity_blockers),
            "technical_blocking_reasons": technical_blockers,
            "integrity_blocking_reasons": integrity_blockers,
            "patient_overlap_policy": "Filename-only patient/stem overlaps are informational and do not independently block training or prove leakage; official splits remain unchanged.",
            "scope_limit": "A successful audit verifies file integrity and exact duplicate checks, not clinical pairing, label correctness, patient-disjointness, or paper-level reproduction.",
        },
        "files": files,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--split-root", type=Path, default=PROJECT_ROOT / "datasplit")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reproduction" / "data_integrity.json")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    report = run_audit(args.data_root, args.split_root, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "totals": report["totals"], "decision": report["decision"]}, ensure_ascii=False, indent=2))
    return 2 if report["decision"]["training_blocked"] else 0


if __name__ == "__main__":
    sys.exit(main())
