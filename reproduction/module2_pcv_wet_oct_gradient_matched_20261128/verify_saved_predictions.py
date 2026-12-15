"""Independently verify saved predictions, without refitting either readout."""
from pathlib import Path
import csv
import json

import numpy as np

from run import HERE, ROOT, PAIR, SPATIAL, HOLD, CHAIN, LABELS, PCV, WET, read, sha, verify, evaluate


def main():
    assert sha(HERE/"locked_protocol.json")=="39f47b05f4a701c6edfad55ed02877a1247b05be3679e38ac372045875bdec3b"
    with (HERE/"predictions.csv").open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
    with (HERE/"metrics.csv").open(encoding="utf-8-sig",newline="") as f:
        original={(x["role"],x["condition"]):x for x in csv.DictReader(f)}
    fit = read(HERE/"fixed_heads.json")
    hashes={}
    fit_done=read(PAIR/"backbone_completed.json")
    upstream=read(SPATIAL/"export_complete.json")
    hold=read(HOLD/"export_complete.json")
    verify(PAIR/"fit390.npz",fit_done["exports"]["fit390.npz"],hashes)
    verify(SPATIAL/upstream["exports"]["upstream_unique"]["path"],upstream["exports"]["upstream_unique"]["sha256"],hashes)
    verify(SPATIAL/upstream["exports"]["calibration97"]["path"],upstream["exports"]["calibration97"]["sha256"],hashes)
    verify(CHAIN/"split_execution.json",read(PAIR/"precheck.json")["source_split_SHA256"],hashes)
    verify(PAIR/"calibration97.npz",fit_done["exports"]["calibration97.npz"],hashes)
    verify(HOLD/hold["exports"]["development122"]["path"],hold["exports"]["development122"]["sha256"],hashes)
    with np.load(PAIR/"fit390.npz",allow_pickle=False) as a:
        ii=(a["counts"]==2)&np.isin(a["labels"],(PCV,WET))
        assert int(ii.sum())==fit["train_n"]
    records, decisions, supports=[],{},{}
    flags = ("beats_scores_control","no_directional_regression","no_new_errors","no_PCV_or_wet_AP_drop")
    keys=("baseline","scores_only","scores_plus_gradient")
    for role, source in (("calibration97",PAIR/"calibration97.npz"),
                        ("development122",HOLD/"development122_responses.npz")):
        selected=[r for r in rows if r["role"]==role]
        y=np.array([LABELS.index(r["truth"]) for r in selected])
        supports[role]=dict(zip(LABELS,np.bincount(y,minlength=4).tolist()))
        z={name:np.array([[float(r[f"{name}_{l}_logit"]) for l in LABELS] for r in selected]) for name in keys}
        z["baseline"]=z["baseline"].astype(np.float32).astype(np.float64)
        with np.load(source,allow_pickle=False) as ref:
            mask=ref["counts"]==2
            assert [r["record_id"] for r in selected]==ref["ids"][mask].tolist()
            assert np.array_equal(y,ref["labels"][mask]) and np.array_equal(z["baseline"],ref["base"][mask])
        old=z["baseline"].argmax(1)
        entry=np.array([r["entry"]=="True" for r in selected])
        unreachable=np.array([r["no_convex_solution"]=="True" for r in selected])
        m={}
        for k in keys:
            pred=z[k].argmax(1)
            assert [r[k] for r in selected]==[LABELS[i] for i in pred]
            assert np.array_equal(z[k][pred==old],z["baseline"][pred==old])
            assert np.array_equal(z[k][:,:2],z["baseline"][:,:2])
            m[k]=evaluate(z[k],y,old,entry,unreachable)
            integ=("N","correct","fix","harm","PCV_to_wet","wet_to_PCV","repaired_with_no_convex_solution")
            assert all(m[k][item]==int(original[role,k][item]) for item in integ)
            assert all(abs(m[k][item]-float(original[role,k][item]))<1e-14 for item in ("PCV_AP","wet_AP","PCV_AUC","wet_AUC"))
            records.append(dict(role=role,condition=k,**m[k]))
        a,control,extra=(m[name] for name in keys)
        extra_repairs=int((unreachable&(z["scores_plus_gradient"].argmax(1)==y)&(z["scores_only"].argmax(1)!=y)).sum())
        decisions[role]=dict(beats_scores_control=extra["correct"]>control["correct"],
            no_directional_regression=all(extra[k]<=a[k] for k in ("PCV_to_wet","wet_to_PCV")),
            no_new_errors=extra["harm"]==0, no_PCV_or_wet_AP_drop=all(extra[k]>=a[k] for k in ("PCV_AP","wet_AP")),
            extra_unreachable_repairs=extra_repairs)
    with (HERE/"metrics_verified.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)
    result=dict(state="PASS_DEVELOPMENT_ONLY" if all(all(x[f] for f in flags) for x in decisions.values()) and any(x["extra_unreachable_repairs"] for x in decisions.values()) else "STOP_FIXED_DESCRIPTOR",
        fit_records=fit["train_n"], supports=supports, decisions=decisions, metrics=records, input_sha256=hashes,
        verification=dict(refits=0,unrepresented_classes="excluded from diagnostic macro averages; stored support and class count",
                          patient_independence="UNKNOWN",official_test_read=False,original_model_updates=0,new_model_forward_runs=0))
    with (HERE/"results_verified.json").open("x",encoding="utf-8") as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({k:result[k] for k in ("state","fit_records","supports","decisions")},indent=2))
    for row in records:
        print(row["role"],row["condition"],row["N"],row["correct"],row["fix"],row["harm"],
              row["PCV_to_wet"],row["wet_to_PCV"],row["repaired_with_no_convex_solution"],
              round(row["PCV_AP"]*100,4),round(row["wet_AP"]*100,4),round(row["mAP"]*100,4),round(row["mAUC"]*100,4))


if __name__=="__main__":
    main()
