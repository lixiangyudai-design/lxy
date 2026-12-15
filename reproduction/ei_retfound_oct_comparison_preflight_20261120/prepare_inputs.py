"""Validate and register only the existing non-Test OCT record manifest; no image I/O."""
from pathlib import Path, PurePosixPath
from collections import Counter
import hashlib,json

H=Path(__file__).resolve().parent
S=H.parent/'ei_correction_calibration_protocol_20261118'
roles={
    "upstream_unique": ("upstream_ids",390,"ee3d2bfdc7ac6f1991bb1eff35e2e4d9b33534e558fed7427d04db29c170d60e"),
    "calibration97": ("calibration_ids",97,"31c2b17ceab18428b885c8c5cf2032f444518a58018e938266931ed3cb6b1f3e"),
    "development122": ("development_ids",122,"35f0d1347ea480735432fc7e850ee3af5f7738960b8ff2bca4adfdd661e98be2"),
}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

splitfile=S/"split_execution.json"
expected="1e6627a769e72218dfdeab8d6cb46bc46937b92e1135c108f193fac7f4a80aaa"
assert sha(splitfile)==expected
s=json.loads(splitfile.read_text(encoding="utf-8-sig"))
rows={}
manifest={}
seen_ids=set(); seen_paths=set()
for role,(key,total,digest) in roles.items():
    anno=S/"collections"/role/"anno.txt"
    assert sha(anno)==digest
    group=[]
    for line in anno.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():continue
        rid,label=line.rsplit("\t",1)
        assert label in {"no_amd","dry_amd","pcv","wet_amd"}
        paths=sorted(rid.split(",",1)[1].split())
        assert paths
        assert all(p.startswith("oct/") and not any(x in (".","..","test") for x in PurePosixPath(p.lower()).parts)
                   for p in paths)
        group.append(dict(record_id=rid,label=label,oct_candidates=paths))
    ids=[r["record_id"] for r in group]; octset={p for r in group for p in r["oct_candidates"]}
    assert ids==s[key] and len(ids)==len(set(ids))==total
    assert not set(ids)&seen_ids and not seen_paths&octset
    seen_ids.update(ids); seen_paths.update(octset)
    rows[role]=group
    manifest[role]=dict(records=len(group),oct_occurrences=sum(len(r["oct_candidates"]) for r in group),
                        labels=Counter(r["label"] for r in group),annotation_SHA256=digest)
with (H/"input_manifest.json").open("x",encoding="utf-8") as f:
    json.dump(dict(split_SHA256=expected,patient_independence="UNKNOWN",ordered_roles=manifest,
                   images_opened=0,test_opened=False,records=rows),f,indent=2)
print(json.dumps(manifest,indent=2))