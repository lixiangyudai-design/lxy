"""Existing-cache evidence audit of EI module one B0, no model or weight fit."""
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
R = HERE.parent
F = "ei_pre_int_evidence_20261118"
E = "ei_correction_calibration_protocol_20261118/verified_download"
T = "ei_module2_pretrain_final_audit_20261119/server_results/results"
C = ("no_amd", "dry_amd", "pcv", "wet_amd")
INPUTS = {
    f"{F}/first_stage_calibration97.npz": "e1db26333ed650b79e644c3bfb4a48d56f9654727d0b2a1ee62b8d4e0e869add",
    f"{F}/completion.json": "44a7b77121f89cf2d5128752af2fc1317c722572d5af3ed7197c4c2acda1df4b",
    f"{E}/calibration97_outputs.npz": "c32bfe39b8f37177ae8adf8c2bd635ff13993501a611d6605005edd28e4aff2e",
    f"{E}/calibration_export_completed.json": "eb6b9ee12a3c7fa52a044b340d531842b51807b7a3c56a65439e71e27adf30ee",
    f"{T}/trial_per_record.csv": "f4067806744ce3cd9bd1eb43b6f5fe461cfe0ca56a263654e9a0e7ec3f9e8d9b",
    f"{T}/trial_completion.json": "b1a04d6953ff891f23e3ecc558b346c2cbc46b5096987976b14089663364e3d2",
    f"{T}/cache_integrity.json": "1876acb84f8cf19d0fabe6d3f310de817197d903b36f6c61cfb91dff0b41f163",
    "ei_module2_oct_patch_retrieval_20261119/module2.py": "b5cd255a74ff7f4e6b1b7a93387f47f29af934ce9b508c7d59ce0c9fd50c5148",
}
STAGES = ("first_OCT", "second_CFP", "second_OCT_mean", "second_EI")
EPS = 1e-8  # audit numeric tolerance for the feasibility check only


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(relative):
    return json.loads((R / relative).read_text(encoding="utf-8-sig"))


def save(name, obj):
    with (HERE / name).open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)


def table(name, rows):
    assert rows
    with (HERE / name).open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def strongest(scores, y):
    return max((j for j in range(4) if j != y), key=lambda j: (scores[j], -j))


def margin(scores, y):
    return float(scores[y] - scores[strongest(scores, y)])


def prob(logits):
    return softmax(np.asarray(logits, dtype=np.float64), axis=-1)


def reweighting_geometry(endpoints, y):
    """Optimistic per-record upper bound; no selected weights or rule are retained."""
    d = endpoints[:, y, None] - endpoints[:, [j for j in range(4) if j != y]]
    n = len(endpoints)
    ans = linprog(np.r_[np.zeros(n), -1.0], A_ub=np.c_[-d.T, np.ones(3)], b_ub=np.zeros(3),
                  A_eq=[np.r_[np.ones(n), 0.0]], b_eq=[1.0],
                  bounds=[(0, 1)] * n + [(None, None)], method="highs",
                  options={"dual_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9})
    assert ans.success, ans.message
    val = float(ans.x[-1])
    assert abs(float((ans.x[:-1] @ d).min()) - val) <= EPS
    # Independent primal/dual consistency: any convex combination of the three
    # competitor differences gives an upper bound on the minimum across them.
    dual = -ans.ineqlin.marginals
    assert dual.min() >= -EPS and abs(dual.sum()-1) <= EPS
    assert abs(float((d @ dual).max()) - val) <= EPS
    return val, "STRICTLY_FEASIBLE" if val > EPS else ("INFEASIBLE" if val < -EPS else "TIE_OR_NUMERIC_BOUNDARY")


def put_branch(row, key, logits, y):
    p = prob(logits)
    row.update({f"{key}_pred": C[int(p.argmax())], f"{key}_competitor": C[strongest(p, y)],
                f"{key}_true_margin_logit": margin(logits, y), f"{key}_true_margin_probability": margin(p, y)})
    row.update({f"{key}_{c}_logit": float(logits[j]) for j, c in enumerate(C)})
    row.update({f"{key}_{c}_probability": float(p[j]) for j, c in enumerate(C)})


def main():
    timer = perf_counter()
    for name, h in INPUTS.items():
        assert sha(R / name) == h, name
    a, b, t, cache = (read(x) for x in (f"{F}/completion.json", f"{E}/calibration_export_completed.json",
                                        f"{T}/trial_completion.json", f"{T}/cache_integrity.json"))
    ck = b["checkpoint_SHA256"]
    assert ck == cache["checkpoint_sha256"] and t["config_sha256"] == cache["config_sha256"]
    assert t["checkpoint_sha256"]["B1"] == "c3012b579c405d388287a4ed349b3d6ce90ba91159ed7e8c67eaf15e9318d978"
    assert ck in a["source_inputs_SHA256"].values()
    assert a["checkpoint_state"] == b["source_state_SHA256"] == t["original_state"] == cache["original_state_sha256"]
    assert a["output_SHA256"] == INPUTS[f"{F}/first_stage_calibration97.npz"]
    assert b["outputs_SHA256"]["calibration97_outputs.npz"] == INPUTS[f"{E}/calibration97_outputs.npz"]
    assert t["original_state_unchanged"] and b["model_parameters_and_buffers_unchanged"]
    with (R / f"{T}/trial_per_record.csv").open(encoding="utf-8-sig", newline="") as f:
        from_trial = list(csv.DictReader(f))
    fields = ("ids", "labels", "counts", "paths", "CFP", "OCT_mean", "route", "mean", "per_image_scores", "offsets")
    with np.load(R / f"{F}/first_stage_calibration97.npz", allow_pickle=False) as f:
        first = {k:f[k] for k in ("ids", "labels", "OCT_first")}
    with np.load(R / f"{E}/calibration97_outputs.npz", allow_pickle=False) as f:
        v = {k:f[k] for k in fields}
    ids = [r["record_id"] for r in from_trial]
    y = np.array([C.index(r["label"]) for r in from_trial])
    assert len(set(ids)) == len(ids) == 97
    assert first["ids"].tolist() == v["ids"].tolist() == ids
    assert np.array_equal(first["labels"], y) and np.array_equal(v["labels"], y)
    assert np.array_equal(v["counts"], [int(r["K"]) for r in from_trial])
    assert np.array_equal(np.diff(v["offsets"]), v["counts"]) and v["offsets"][-1] == len(v["paths"]) == 152
    score = dict(zip(STAGES, (first["OCT_first"], v["CFP"], v["OCT_mean"], v["mean"])))
    assert all(x.shape == (97,4) and np.isfinite(x).all() for x in score.values())
    route = v["route"]
    assert route.shape == (97,2) and (route >= 0).all() and np.allclose(route.sum(1), 1, rtol=0, atol=2e-7)
    assert np.array_equal(v["CFP"]*route[:,0,None]+v["OCT_mean"]*route[:,1,None], v["mean"])
    p0 = np.array([json.loads(r["B0_probabilities"]) for r in from_trial])
    p1 = np.array([json.loads(r["B1_probabilities"]) for r in from_trial])
    b0_replay = (prob(first["OCT_first"]) + prob(v["mean"]))*.5
    err = float(np.abs(b0_replay-p0).max())
    assert err <= 1e-15 and np.array_equal(b0_replay.argmax(1), p0.argmax(1))
    for arm,p in (("B0",p0), ("B1",p1)):
        assert np.isfinite(p).all() and np.all(p >= 0)
        assert np.allclose(p.sum(1),1, rtol=0, atol=1e-14)
        assert [C[j] for j in p.argmax(1)] == [r[f"{arm}_pred"] for r in from_trial]
    pred = p0.argmax(1)
    assert int((pred==y).sum()) == 84 and int(((y==2)&(pred==3)).sum()) == 7 and int(((y==3)&(pred==2)).sum()) == 5
    records, views = [], []
    for i, rid in enumerate(ids):
        yi = int(y[i])
        a,b = map(int,v["offsets"][i:i+2])
        paths = v["paths"][a:b].tolist()
        assert paths == sorted(rid.split(",", 1)[1].split())
        vl = v["per_image_scores"][a:b]
        vp = prob(vl)
        in3 = np.stack([prob(score[k][i]) for k in STAGES[:3]])
        stage2_prob = prob(score["second_EI"][i])
        # Include the existing second-stage fusion probability as a vertex:
        # softmax applied after route-weighted logits is not generally in the two standalone probability span.
        in_main = np.vstack((in3, stage2_prob))
        g0, r0 = reweighting_geometry(in_main, yi)
        g1, r1 = reweighting_geometry(np.vstack((in_main,vp)), yi)
        assert g1 >= g0 - EPS
        common_main = [C[j] for j in range(4) if j != yi and np.all(in_main[:, j] > in_main[:, yi])]
        common_all = [C[j] for j in range(4) if j != yi and np.all(np.vstack((in_main,vp))[:, j] > np.vstack((in_main,vp))[:, yi])]
        if common_main: assert r0 == "INFEASIBLE"
        if common_all: assert r1 == "INFEASIBLE"
        raw_support = [k for k in STAGES[:3] if score[k][i].argmax()==yi]
        kept_support = [k for k in STAGES if score[k][i].argmax()==yi]
        idx = int(np.argmax([margin(pp,yi) for pp in vp]))
        subset = "CURRENTLY_CORRECT_PROTECT" if pred[i]==yi else (
            "EXISTING_STAGE_TRUE_TOP1" if kept_support else (
            "MAIN_VECTORS_MIX_FEASIBLE" if r0=="STRICTLY_FEASIBLE" else (
            "ONLY_EXTENDED_WITH_SINGLE_OCT_SCORES_FEASIBLE" if r1=="STRICTLY_FEASIBLE" else
            ("NUMERIC_BOUNDARY" if "TIE_OR_NUMERIC_BOUNDARY" in (r0,r1) else "NO_ROOM_IN_TESTED_FAMILIES"))))
        row = dict(record_id=rid, truth=C[yi], num_oct=b-a, baseline_pred=C[pred[i]],
                   B0_correct=bool(pred[i]==yi), B1_pred=C[p1[i].argmax()],
                   B1_correct=bool(p1[i].argmax()==yi), category=subset,
                   route_cfp=float(route[i,0]),route_oct=float(route[i,1]),
                   standalone_true_top1_count=len(raw_support), standalone_true_top1=";".join(raw_support),
                   any_existing_stage_true_top1=bool(kept_support), existing_stage_true_top1=";".join(kept_support),
                   single_OCT_true_top1_count=int((vp.argmax(1)==yi).sum()),
                   most_favorable_single_oct_path=paths[idx], most_favorable_single_oct_true_margin=margin(vp[idx],yi),
                   main_probability_mix_status=r0, main_probability_mix_max_margin=g0,
                   including_single_OCT_mix_status=r1, including_single_OCT_mix_max_margin=g1,
                   common_higher_class_main=";".join(common_main),common_higher_class_including_single=";".join(common_all),
                   B0_true_margin_probability=margin(p0[i],yi), B1_true_margin_probability=margin(p1[i],yi))
        for k,ls in score.items():
            put_branch(row,k,ls[i],yi)
        for k,p in (("B0",p0),("B1",p1)):
            row.update({f"{k}_{c}_probability":float(p[i,j]) for j,c in enumerate(C)})
        records.append(row)
        for j,path in enumerate(paths):
            item=dict(record_id=rid,truth=C[yi],B0_correct=bool(pred[i]==yi),candidate_index=j,path=path)
            put_branch(item,"second_single_OCT",vl[j],yi)
            views.append(item)
    def summ(name, rr):
        return dict(group=name,n=len(rr),
            first_oct_correct=sum(r["first_OCT_pred"]==r["truth"] for r in rr),
            second_cfp_correct=sum(r["second_CFP_pred"]==r["truth"] for r in rr),
            second_oct_correct=sum(r["second_OCT_mean_pred"]==r["truth"] for r in rr),
            second_ei_correct=sum(r["second_EI_pred"]==r["truth"] for r in rr),
            any_standalone_correct=sum(r["standalone_true_top1_count"]>0 for r in rr),
            any_existing_stage_correct=sum(r["any_existing_stage_true_top1"] for r in rr),
            single_oct_true_top1=sum(r["single_OCT_true_top1_count"]>0 for r in rr),
            main_prob_mix_feasible=sum(r["main_probability_mix_status"]=="STRICTLY_FEASIBLE" for r in rr),
            augmented_mix_feasible=sum(r["including_single_OCT_mix_status"]=="STRICTLY_FEASIBLE" for r in rr),
            same_competitor_all_scored_views=sum(bool(r["common_higher_class_including_single"]) for r in rr),
            margin_min=min(r["B0_true_margin_probability"] for r in rr),
            margin_median=float(np.median([r["B0_true_margin_probability"] for r in rr])),
            margin_max=max(r["B0_true_margin_probability"] for r in rr))
    bad=[r for r in records if not r["B0_correct"]]
    groups = [summ("all_B0_errors",bad),summ("all_B0_correct",[r for r in records if r["B0_correct"]])]
    for c in C:
        for ok in (False,True):
            subset=[r for r in records if r["truth"]==c and r["B0_correct"]==ok]
            if subset: groups.append(summ(c+("_correct" if ok else "_errors"),subset))
    table("per_record_evidence.csv",records)
    table("b0_13_error_casebook.csv",bad)
    table("per_oct_candidate_evidence.csv",views)
    table("group_comparison.csv",groups)
    from collections import Counter
    for source,digest in INPUTS.items():
        assert sha(R/source)==digest
    result=dict(status="DIAGNOSTIC_COMPLETE", checkpoint_SHA256=ck, input_SHA256=INPUTS,
                first_stage_second_stage_ids_labels_order_aligned=True,
                split="historically reused 97-record developmental data",patient_independence=cache["patient_independence"],
                B0_max_abs_replay_error=err, B0_correct=int((pred==y).sum()),
                B0_error_buckets=dict(Counter(r["category"] for r in bad)), groups=groups,
                error_records_brief=[{k:r[k] for k in ("record_id","truth","baseline_pred","existing_stage_true_top1",
                    "single_OCT_true_top1_count","main_probability_mix_status","including_single_OCT_mix_status",
                    "common_higher_class_including_single","B0_true_margin_probability","B1_pred","category")} for r in bad],
                mix_tolerance_audit_only=EPS,model_forwards=0,optimizer_steps=0,opened_Test=False,
                opened_holdout122=False,opened_RAW_images=False,elapsed_seconds=perf_counter()-timer)
    save("execution_and_findings.json",result)
    print(json.dumps({"buckets":result["B0_error_buckets"],"groups":groups[:2],
                      "error_records_brief":result["error_records_brief"]},ensure_ascii=False))

if __name__=="__main__":
    main()