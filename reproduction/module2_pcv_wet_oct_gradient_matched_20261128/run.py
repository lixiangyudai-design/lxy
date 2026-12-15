from pathlib import Path
from io import BytesIO
import csv
import hashlib
import importlib.util
import json

import numpy as np
from PIL import Image
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAIR = ROOT / "ei_m3_calibration97_pair_build_20261123/server_results"
SPATIAL = ROOT / "ei_m3_spatial_evidence_matched_20261123/server_results"
HOLD = ROOT / "ei_m3_flip_only_holdout122_20261123/server_results"
CHAIN = ROOT / "ei_correction_calibration_protocol_20261118"
IMG = Path("D:/桌面文件/复现实验/数据集/mmc-amd-images/mmc-amd/ImageData").resolve()
WEIGHT_AUDIT = ROOT / "module2_pcv_wet_evidence_boundary_20261128/audit.py"
LABELS = ("no_amd", "dry_amd", "pcv", "wet_amd")
PCV, WET = 2, 3


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(path, expected, source):
    assert sha(path) == expected, path
    source[str(path.relative_to(ROOT))] = expected


def dump(name, content):
    with (HERE / name).open("x", encoding="utf-8") as f:
        json.dump(content, f, indent=2, ensure_ascii=False, allow_nan=False)


def table(name, rows):
    with (HERE / name).open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def oct_paths(rid):
    return sorted(rid.split(",")[1].split())


def sample(base_path, evidence_path, expected_ids):
    with np.load(base_path, allow_pickle=False) as b, np.load(evidence_path, allow_pickle=False) as p:
        assert all(np.array_equal(b[k],p[k]) for k in ("ids", "labels", "counts"))
        assert b["ids"].tolist() == expected_ids and len(set(expected_ids)) == len(expected_ids)
        counts, offsets = p["counts"], p["offsets"]
        assert offsets[0] == 0 and offsets[-1] == len(p["slice_scores"])
        assert np.array_equal(np.diff(offsets),counts)
        assert all(len(oct_paths(rid)) == c for rid,c in zip(expected_ids,counts))
        idx = np.flatnonzero(counts == 2)
        first_ix = offsets[idx]
        f,o,weights = (b[key][idx] for key in ("f","o","g"))
        assert np.array_equal((np.stack([f,o],axis=1)*weights[:,:,None]).sum(axis=1),b["base"][idx])
        s1,s2 = p["slice_scores"][first_ix],p["slice_scores"][first_ix+1]
        data = dict(ids=b["ids"][idx], y=b["labels"][idx], base=b["base"][idx], f=f, o=o, first=s1, second=s2,
                    x=np.concatenate([f,o,s1,s2],axis=1).astype(float))
        assert data["x"].shape == (len(idx),16) and np.isfinite(data["x"]).all()
        return data


def get_descriptor(p):
    raw = p.read_bytes()
    with Image.open(BytesIO(raw)) as image:
        image = image.convert("L")
        w,h = image.size
        box = (round(0.15*w),round(0.15*h),round(0.85*w),round(0.85*h))
        pix = np.asarray(image.crop(box).resize((256,128), Image.Resampling.BILINEAR),dtype=np.float64)
    gy,gx = np.gradient(pix)
    mag = np.hypot(gx,gy)
    orientation = 8 * (np.mod(np.arctan2(gy,gx), np.pi)/np.pi)
    rows = []
    for slab in (slice(0,64),slice(64,128)):
        angle = orientation[slab].ravel()
        lo = np.floor(angle).astype(int)
        frac = angle-lo
        weight = mag[slab].ravel()
        hist = np.bincount(lo%8, weights=(1-frac)*weight,minlength=8)
        hist += np.bincount((lo+1)%8,weights=frac*weight,minlength=8)
        rows.append(hist/max(hist.sum(),1e-12))
    return np.concatenate(rows),hashlib.sha256(raw).hexdigest(),w,h


def extract(roles):
    cache, membership = {}, {}
    rows = []
    for name,z in roles.items():
        features = []
        for rid in z["ids"]:
            bag = []
            for rel in oct_paths(rid):
                path = (IMG / rel).resolve()
                assert path.is_relative_to(IMG / "oct") and path.is_file()
                if rel not in cache:
                    cache[rel] = get_descriptor(path)
                x,digest,w,h = cache[rel]
                if digest in membership:
                    assert membership[digest] == name, "cross-role duplicate OCT content"
                membership[digest] = name
                rows.append(dict(role=name,record_id=rid,oct_path=rel,sha256=digest,width=w,height=h))
                bag.append(x)
            assert len(bag)==2
            features.append(np.mean(bag,axis=0))
        z["gradient"] = np.stack(features)
    table("image_manifest.csv",rows)


def writeback(base, delta):
    raw = base.astype(np.float64)
    order = np.argsort(-raw,axis=1,kind="stable")
    sorted_values = np.take_along_axis(raw,order,axis=1)
    entry = ((np.sort(order[:,:2],axis=1)==[PCV,WET]).all(1)
             & (sorted_values[:,0] > sorted_values[:,1]) & (sorted_values[:,1] > sorted_values[:,2]))
    mass = np.logaddexp(raw[:,PCV],raw[:,WET])
    margin = raw[:,PCV]-raw[:,WET]+delta
    proposed = raw.copy()
    proposed[:,PCV] = mass-np.logaddexp(0,-margin)
    proposed[:,WET] = mass-np.logaddexp(0,margin)
    top = proposed.argmax(1)
    flipped = entry & (top != order[:,0]) & (np.abs(margin)>1e-12) & ((top==PCV)|(top==WET))
    final = np.where(flipped[:,None],proposed,raw)
    assert np.array_equal(final[:, :2],raw[:,:2])
    assert np.allclose(np.logaddexp(final[:,PCV],final[:,WET]),mass,atol=1e-12,rtol=0)
    return final,entry,flipped


def evaluate(out,y,base,eligible,not_reachable):
    prob = softmax(out,axis=1)
    pred = out.argmax(1)
    fixed = (pred==y)&(base!=y)
    harm = (pred!=y)&(base==y)
    present = np.unique(y)
    ap = {i:average_precision_score(y==i,prob[:,i]) for i in present}
    auc = {i:roc_auc_score(y==i,prob[:,i]) for i in present if (y!=i).any()}
    return dict(N=len(y),correct=int((pred==y).sum()),changed=int((pred!=base).sum()),fix=int(fixed.sum()),harm=int(harm.sum()),
                fit_eligible_targets=int(eligible.sum()),PCV_to_wet=int(((y==PCV)&(pred==WET)).sum()),
                wet_to_PCV=int(((y==WET)&(pred==PCV)).sum()),
                repaired_with_no_convex_solution=int((fixed&not_reachable).sum()),
                PCV_AP=ap[PCV],wet_AP=ap[WET],PCV_AUC=auc[PCV],wet_AUC=auc[WET],
                macro_F1=f1_score(y,pred,labels=present,average="macro",zero_division=0),
                mAP=float(np.mean(list(ap.values()))),mAUC=float(np.mean(list(auc.values()))),
                macro_class_count=len(present))


def main():
    assert sha(HERE/"locked_protocol.json")=="39f47b05f4a701c6edfad55ed02877a1247b05be3679e38ac372045875bdec3b"
    assert IMG.is_dir()
    src={}
    split = read(CHAIN/"split_execution.json")
    prep=read(PAIR/"precheck.json")
    hold_receipt = read(HOLD/"export_complete.json")
    annotation_hashes = dict(prep["split_SHA256"])
    annotation_hashes["development122"] = hold_receipt["exports"]["development122"]["annotation_SHA256"]
    for role in ("upstream_unique","calibration97","development122"):
        anno = CHAIN/"collections"/role/"anno.txt"
        verify(anno,annotation_hashes[role],src)
    verify(CHAIN/"split_execution.json",prep["source_split_SHA256"],src)
    a = read(SPATIAL / "export_complete.json")
    b = read(HOLD / "export_complete.json")
    for key in ("checkpoint_sha256","adapter_sha256","frozen_state_SHA256"):
        assert a[key] == b[key]
    p = read(PAIR/"backbone_completed.json")
    assert a["frozen_state_SHA256"]==p["frozen_export_SHA256"]
    roles = {}
    all_paths = set()
    all_ids = set()
    for name,role,key,checkpoint_file,receipt in (
        ("fit390","upstream_unique","upstream_ids",PAIR/"fit390.npz",a),
        ("calibration97","calibration97","calibration_ids",PAIR/"calibration97.npz",a),
        ("development122","development122","development_ids",None,b),
    ):
        ids=split[key]
        assert not set(ids)&all_ids
        all_ids.update(ids)
        paths={s for rid in ids for m in rid.split(",") for s in m.split()}
        assert not paths&all_paths
        all_paths.update(paths)
        export=receipt["exports"][role]
        scores=(HOLD if name=="development122" else SPATIAL)/export["path"]
        verify(scores,export["sha256"],src)
        if checkpoint_file is not None:
            assert p["exports"][checkpoint_file.name]==export["baseline_sha256"]
            verify(checkpoint_file,export["baseline_sha256"],src)
        roles[name]=sample(checkpoint_file or scores,scores,ids)
        annotation={}
        for line in (CHAIN/"collections"/role/"anno.txt").read_text(encoding="utf-8-sig").splitlines():
            rid,label=line.rsplit(maxsplit=1)
            annotation[rid]=label
        z=roles[name]
        assert [annotation[rid] for rid in z["ids"]]==[LABELS[v] for v in z["y"]]
    train = roles["fit390"]
    valid = (train["y"]==PCV)|(train["y"]==WET)
    roles["fit390"]={key:value[valid] for key,value in train.items()}
    extract(roles)
    train = roles["fit390"]
    common = StandardScaler().fit(train["x"])
    square = StandardScaler().fit(common.transform(train["x"])**2)
    gradient = StandardScaler().fit(train["gradient"])

    def inputs(z,condition):
        x=common.transform(z["x"])
        add=square.transform(x**2) if condition=="scores_only" else gradient.transform(z["gradient"])
        return np.concatenate([x,add],axis=1)

    heads={}
    fit_info={}
    for condition in ("scores_only","scores_plus_gradient"):
        data=inputs(train,condition)
        assert data.shape[1]==32
        model = LogisticRegression(C=1.0,solver="lbfgs",tol=1e-9,max_iter=400,class_weight="balanced",random_state=0)
        model.fit(data,train["y"]==PCV)
        assert model.n_iter_[0]<400 and model.coef_.size+model.intercept_.size==33
        heads[condition]=model
        fit_info[condition]=dict(coef=model.coef_.ravel().tolist(),intercept=float(model.intercept_[0]),
                                 iterations=int(model.n_iter_[0]),design_rank=int(np.linalg.matrix_rank(data)))
    dump("fixed_heads.json",{
         "train_n":len(train["y"]),"train_PCV":int((train["y"]==PCV).sum()),"train_wet":int((train["y"]==WET).sum()),
         "scalers":{k:dict(mean=v.mean_.tolist(),scale=v.scale_.tolist()) for k,v in (("common",common),("square",square),("gradient",gradient))},
         "heads":fit_info})
    spec=importlib.util.spec_from_file_location("evidence_boundary",WEIGHT_AUDIT)
    audit=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    src[str(WEIGHT_AUDIT.relative_to(ROOT))]=sha(WEIGHT_AUDIT)
    summary,per_record,decisions=[],[],{}
    for name in ("calibration97","development122"):
        z=roles[name]
        y=z["y"]
        base=z["base"].argmax(1)
        mutually_wrong=((y==PCV)&(base==WET))|((y==WET)&(base==PCV))
        not_reachable=np.zeros(len(y),dtype=bool)
        for i in np.flatnonzero(mutually_wrong):
            vertices=np.stack([z[k][i] for k in ("f","o","first","second")])
            not_reachable[i]=audit.maximum_true_margin(vertices,y[i])<=audit.EPS
        branches={"baseline":z["base"]}
        entries,flipped={},{}
        for condition,model in heads.items():
            branches[condition],entries[condition],flipped[condition]=writeback(z["base"],model.decision_function(inputs(z,condition)))
        assert np.array_equal(entries["scores_only"],entries["scores_plus_gradient"])
        m={k:evaluate(out,y,base,entries["scores_only"],not_reachable) for k,out in branches.items()}
        preds={k:out.argmax(1) for k,out in branches.items()}
        a0,sc,gr=(m[k] for k in ("baseline","scores_only","scores_plus_gradient"))
        extra_unreachable=int((not_reachable&(preds["scores_plus_gradient"]==y)&(preds["scores_only"]!=y)).sum())
        decisions[name]=dict(pair_errors=int(mutually_wrong.sum()),unreachable_pair_errors=int(not_reachable.sum()),
             extra_unreachable_repairs=extra_unreachable,beats_scores_control=gr["correct"]>sc["correct"],
             no_directional_regression=all(gr[k]<=a0[k] for k in ("PCV_to_wet","wet_to_PCV")),
             no_new_errors=gr["harm"]==0, no_PCV_or_wet_AP_drop=all(gr[k]>=a0[k] for k in ("PCV_AP","wet_AP")))
        for k,row in m.items():
            summary.append(dict(role=name,condition=k,**row))
        for i,rid in enumerate(z["ids"]):
            per_record.append(dict(role=name,record_id=rid,truth=LABELS[y[i]],old_mutual_error=mutually_wrong[i],
                no_convex_solution=not_reachable[i],entry=entries["scores_only"][i],
                **{k:LABELS[value[i]] for k,value in preds.items()},
                **{f"{condition}_{label}_logit":out[i,j] for condition,out in branches.items() for j,label in enumerate(LABELS)}))
    table("metrics.csv",summary)
    table("predictions.csv",per_record)
    passes=all(all(v[k] for k in ("beats_scores_control","no_directional_regression","no_new_errors","no_PCV_or_wet_AP_drop"))
               for v in decisions.values()) and sum(v["extra_unreachable_repairs"] for v in decisions.values())>0
    dump("results.json",dict(decision="PASS_DEVELOPMENT_ONLY" if passes else "STOP_FIXED_DESCRIPTOR",
        train_n=len(train["y"]), folds=decisions, summary=summary, input_SHA256=src, patient_independence="UNKNOWN",
        two_readouts_fitted=True, original_model_updates=0, model_forward_runs=0, official_test_read=False))
    print(json.dumps(dict(train_n=len(train["y"]),summary=summary,decisions=decisions),ensure_ascii=False))


if __name__=="__main__":
    main()
