"""Build one deterministic TOPCON-MM exam-level, shared-label cohort."""
import argparse,csv,re,json,hashlib
from collections import Counter,defaultdict
from pathlib import Path
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
p=argparse.ArgumentParser()
p.add_argument("dataset",type=Path)
p.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
a=p.parse_args()
cols=("Normal","dAMD","wAMD","DR","CSC","PED","MEM","FLD","EXU","CNV","RVO")
classes={"Normal":"no_amd","dAMD":"dry_amd","wAMD":"wet_amd"}
schema={ "fundus":re.compile(r"(\d+)-([LR])-(\d+)"), "oct":re.compile(r"(\d+)-([LR])-(\d+)-(\d+)") }
sets={};files={}
for modality in ("fundus","oct"):
    folder=a.dataset/f"{modality}_images"
    images={f.stem:f.relative_to(a.dataset).as_posix() for f in folder.iterdir() if f.is_file()}
    assert len(images)==sum(1 for f in folder.iterdir() if f.is_file()),"Ambiguous duplicate stems"
    tab=a.dataset/f"{modality}_labels.csv"
    with tab.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f);assert reader.fieldnames==["Image",*cols]
        d=defaultdict(list);seen=set()
        for r in reader:
            key=schema[modality].fullmatch(r["Image"])
            assert key and r["Image"] not in seen and r["Image"] in images,r["Image"]
            assert all(r[c] in ("0","1") for c in cols)
            seen.add(r["Image"])
            d["-".join(key.groups()[:3])].append((tuple(c for c in cols if r[c]=="1"),images[r["Image"]]))
        assert seen==set(images)
    sets[modality]=dict(d);files[tab.name]=sha(tab)
f=sets["fundus"];o=sets["oct"]; common=set(f)&set(o)
excluded=Counter(); chosen=[]
for k in sorted(common):
    assert len(f[k])==1
    y=f[k][0][0]
    if len(y)!=1 or y[0] not in classes:
        excluded["fundus_not_single_shared_label"]+=1;continue
    if any(z!=y for z,_ in o[k]):
        excluded["OCT_and_CFP_labels_not_unanimous_same_single_label"]+=1;continue
    oct=sorted(path for _,path in o[k])
    assert all(not re.search(r"\s|,",path) for path in [f[k][0][1],*oct])
    patient,eye,_=k.split("-")
    chosen.append(dict(id=k,patient=patient,eye=eye,truth=classes[y[0]],cfp=f[k][0][1],oct=oct))
assert len(chosen)+sum(excluded.values())==len(common)
assert len({r['cfp'] for r in chosen})==len(chosen)
with (a.out/"cohort.json").open("x",encoding="utf-8") as g: json.dump(chosen,g,indent=2)
target=a.out/"collections"/"topcon_external"
target.mkdir(parents=True)
with (target/"anno.txt").open("x",encoding="utf-8",newline="\n") as g:
    for r in chosen:
        g.write(r['cfp']+","+" ".join(r['oct'])+"\t"+r['truth']+"\n")
summary=dict(label_SHA256=files,readme_SHA256=sha(a.dataset/"README.md"),external_annotation_SHA256=sha(target/"anno.txt"),
    cohort_SHA256=sha(a.out/"cohort.json"),pairing="exact patient-eye-scan from CFP stem; OCT is same exact prefix plus slice suffix",
    unit="exam; account for repeat exams within patient in uncertainty; no fitted patient split for zero-shot",
    fundus_scan_keys=len(f),oct_scan_keys=len(o),exact_match_keys=len(common),
    excluded_among_exact_pairs=dict(excluded),exam_count=len(chosen),patient_count=len({r['patient'] for r in chosen}),
    distinct_eyes=len({(r['patient'],r['eye']) for r in chosen}),labels=dict(Counter(r['truth'] for r in chosen)),
    multiview=len([r for r in chosen if len(r['oct'])>1]),slice_counts=dict(Counter(len(r['oct']) for r in chosen)),
    multi_by_class=dict(Counter(r['truth'] for r in chosen if len(r['oct'])>1)),oct_slices=sum(len(r['oct']) for r in chosen),
    original_fourth_prediction="PCV remains possible, counts as error against supplied shared labels; not evaluated as a ground-truth class",
    read_image_bytes=False,trained=False)
with (a.out/"cohort_audit.json").open("x",encoding="utf-8") as g:json.dump(summary,g,indent=2)
print(json.dumps(summary,indent=2))