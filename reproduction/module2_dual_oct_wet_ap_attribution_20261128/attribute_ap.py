"""Attribute ranking changes of the already fixed, local Module 2 correction."""
from pathlib import Path
import csv
import importlib.util
import json

import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
R = HERE.parent
PREV = R / "module2_dual_oct_conflict_inplace_20261128"
spec = importlib.util.spec_from_file_location("fixed_m2_replay", PREV / "replay_inplace.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
PCV, WET = old.PCV, old.WET
LABELS = old.CLASSES

def table(name, rows):
    with (HERE/name).open("x", encoding="utf-8-sig", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def cohorts():
    prev=old.read(old.BR/"protocol.json")
    dev=R/prev["source_caches"]["dev79"]["path"]
    hold=R/prev["source_caches"]["holdout122"]["path"]
    pair=R/"ei_m3_calibration97_pair_build_20261123/server_results/calibration97.npz"
    patches=R/"ei_m3_spatial_evidence_matched_20261123/server_results/calibration97_responses.npz"
    hold390=R/"ei_m3_flip_only_holdout122_20261123/server_results/development122_responses.npz"
    anchor32=R/"module2_cfp_confirmation_locked_20261128/verified_remote/msra_dual32_outputs.npz"
    return {
       "legacy_dev79": old.from_cache(dev,dev,("CFP_logits","corrected_OCT_logits","route","baseline_logits","native_per_view_OCT_logits","single_logits")),
       "holdout122_fit488": old.from_cache(hold,hold,("CFP_logits","OCT_corrected_logits","route","new_EI_MSRA_median","OCT_per_view_logits","new_EI_MSRA_single")),
       "calibration97_fit390": old.from_cache(pair,patches,("f","o","g","base","slice_scores",None),anchor32),
       "holdout122_fit390": old.from_cache(hold390,hold390,("f","o","g","base","slice_scores",None)),
    }

def apply_existing(z):
    replay=(np.stack([z["cfp"],z["oct"]],axis=1)*z["g"][:,:,None]).sum(axis=1)
    assert np.array_equal(replay,z["base"])
    idx=z["idx"]
    revised,selected,_=old.dampen_oct_margin(z["oct"][idx],z["first"],z["second"])
    idx=idx[selected]
    logits=z["base"].astype(np.float64).copy()
    result=z["cfp"][idx].astype(float)*z["g"][idx,[0]][:,None]+revised[selected]*z["g"][idx,[1]][:,None]
    logits[idx,PCV]=result[:,PCV]
    logits[idx,WET]=result[:,WET]
    return logits

def attribution(base,only_changes,only_same,all_rows):
    changed=(only_changes-base+all_rows-only_same)/2.0
    same=(only_same-base+all_rows-only_changes)/2.0
    assert abs(changed+same-(all_rows-base))<1e-12
    return changed,same


def main():
    receipt=old.read(PREV/"result.json")
    checks={}
    for path,digest in receipt["input_SHA256"].items():
        old.check(R/path,digest,checks)
    with (PREV/"metrics.csv").open(encoding="utf-8-sig",newline="") as f:
        documented={(r["cohort"],r["condition"]):r for r in csv.DictReader(f)}
    with (PREV/"targeted_cases.csv").open(encoding="utf-8-sig",newline="") as f:
        cases={(r["cohort"],r["record_id"]):r for r in csv.DictReader(f)}
    metrics_rows, allocation_rows, per_record, pair_witnesses=[] ,[],[],[]
    for name,z in cohorts().items():
        base=z["base"].astype(float)
        revised=apply_existing(z)
        y=z["y"]
        start,finish=base.argmax(1),revised.argmax(1)
        change=np.any(revised!=base,axis=1)
        flip=start!=finish
        same=change&~flip
        assert np.all(change|~flip) and all((name,z["ids"][i]) in cases for i in np.flatnonzero(change))
        for i in np.flatnonzero(change):
            assert cases[name,z["ids"][i]]["damped"]==LABELS[finish[i]]
        ablations={
            "original_module2":base,
            "flip_rows_only":np.where(flip[:,None],revised,base),
            "nonflip_rows_only":np.where(same[:,None],revised,base),
            "full_previous_correction":revised,
        }
        assert np.array_equal(ablations["flip_rows_only"].argmax(1),finish)
        assert np.array_equal(ablations["nonflip_rows_only"].argmax(1),start)
        assert np.array_equal(ablations["flip_rows_only"][~flip],base[~flip])
        met={}
        for key,logits in ablations.items():
            met[key]=old.metrics(y,logits,start,z["anchor"])
            metrics_rows.append(dict(cohort=name,variant=key,flips=int(flip.sum()),no_flip_score_changes=int(same.sum()),**met[key]))
        for newkey,documented_key in (("original_module2","module2_existing"),("full_previous_correction","same_m2_conflict_damping")):
            known=documented[name,documented_key]
            assert all(abs(float(known[k])-v)<1e-12 for k,v in met[newkey].items())
        for key in ("wet_AP","PCV_AP","mAP","mAUC"):
            s,f,n,a=(met[v][key] for v in ablations)
            f_part,n_part=attribution(s,f,n,a)
            allocation_rows.append(dict(cohort=name,metric=key,baseline=s,full=a,
                full_change_pp=(a-s)*100,flip_rows_only_change_pp=(f-s)*100,nonflip_rows_only_change_pp=(n-s)*100,
                attributed_to_flips_pp=f_part*100,attributed_to_nonflips_pp=n_part*100))
        wet={k:softmax(logits,axis=1)[:,WET] for k,logits in ablations.items()}
        for i in np.flatnonzero(change):
            restored=wet["full_previous_correction"].copy()
            restored[i]=wet["original_module2"][i]
            ap_after_restoring=average_precision_score(y==WET,restored)
            per_record.append(dict(cohort=name,record_id=z["ids"][i],true_class=LABELS[y[i]],original=LABELS[start[i]],
                revised=LABELS[finish[i]],row_group="flip" if flip[i] else "nonflip",
                wet_prob_original=wet["original_module2"][i],wet_prob_corrected=wet["full_previous_correction"][i],
                wet_ap_delta_pp_if_row_restored_in_full=100*(ap_after_restoring-met["full_previous_correction"]["wet_AP"])))
        pos=np.flatnonzero(y==WET)
        neg=np.flatnonzero(y!=WET)
        for variant in ("flip_rows_only","nonflip_rows_only","full_previous_correction"):
            a=wet["original_module2"];b=wet[variant]
            qa=np.sign(a[pos,None]-a[neg]); qb=np.sign(b[pos,None]-b[neg])
            for p,n in zip(*np.nonzero(qa!=qb)):
                pair_witnesses.append(dict(cohort=name,variant=variant,wet_positive_record=z["ids"][pos[p]],
                  negative_record=z["ids"][neg[n]],negative_label=LABELS[y[neg[n]]],
                  old_pair_order=int(qa[p,n]),new_pair_order=int(qb[p,n])))
    table("ablation_metrics.csv",metrics_rows)
    table("metric_attribution.csv",allocation_rows)
    table("affected_records.csv",per_record)
    if pair_witnesses:
        table("wet_changed_pairs.csv",pair_witnesses)
    with (HERE/"execution.json").open("x",encoding="utf-8") as f:
        json.dump(dict(status="VERIFIED_CACHE_ATTRIBUTION",inputs=checks,prior_artifacts={
          n:old.digest(PREV/n) for n in ("replay_inplace.py","metrics.csv","targeted_cases.csv","result.json")},
          reproduced_original_and_corrected_metrics=True,new_training=False,new_model_forward=False,test_access=False,
          deployed_changes=False, attribution="two-order average with interaction split evenly",evidence_level="retrospective"),f,indent=2)
    for r in allocation_rows:
        if r["metric"]=="wet_AP":
            print(r)
    for r in metrics_rows:
        if r["variant"] in ("original_module2","flip_rows_only"):
            print(r["cohort"],r["variant"],r["correct"],r["PCV_to_wet"],r["wet_to_PCV"],int(r["new_wrong_vs_current"]),r["PCV_AP"],r["wet_AP"],r["mAP"],r["mAUC"])

if __name__=="__main__":
    main()
