"""Cache-level test of one local change to the existing Module 2 readout."""
from pathlib import Path
import csv
import hashlib
import json

import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score

HERE=Path(__file__).resolve().parent
R=HERE.parent
BR=R/"module2_oct_brightness_stability_20261128"
CLASSES=("no_amd","dry_amd","pcv","wet_amd")
PCV,WET=2,3


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(path, expected, inputs):
    assert digest(path)==expected, path
    inputs[str(path.relative_to(R))]=expected


def dampen_oct_margin(corrected_oct, first, second):
    """Only called for exactly two views. All unmodified logits are kept exactly."""
    result=corrected_oct.astype(np.float64).copy()
    a,b=first.argmax(1),second.argmax(1)
    x=first[:,PCV].astype(float)-first[:,WET]
    y=second[:,PCV].astype(float)-second[:,WET]
    target=((a==PCV)&(b==WET)&(x>0)&(y<0))|((a==WET)&(b==PCV)&(x<0)&(y>0))
    single=result[:,PCV]-result[:,WET]
    r=np.ones(len(x))
    r[target]=np.abs(x[target]+y[target])/(np.abs(x[target])+np.abs(y[target]))
    margin=x+r*(single-x)
    target &= margin!=single
    mass=np.logaddexp(result[target,PCV],result[target,WET])
    result[target,PCV]=mass-np.logaddexp(0,-margin[target])
    result[target,WET]=mass-np.logaddexp(0,margin[target])
    assert np.array_equal(result[~target],corrected_oct[~target])
    assert np.array_equal(result[:,:2],corrected_oct[:,:2])
    assert np.allclose(np.logaddexp(result[:,PCV],result[:,WET]),
                       np.logaddexp(corrected_oct[:,PCV].astype(float),corrected_oct[:,WET].astype(float)),
                       atol=1e-12,rtol=0)
    return result,target,r


def from_cache(score_path, view_path, keys, anchor_subset=None):
    cf,octkey,route,mean,views,anchor=keys
    with np.load(score_path,allow_pickle=False) as s,np.load(view_path,allow_pickle=False) as v:
        assert all(np.array_equal(s[k],v[k]) for k in ("ids","labels","counts"))
        assert np.array_equal(np.diff(v["offsets"]),s["counts"])
        i=np.flatnonzero(s["counts"]==2)
        off=v["offsets"][i]
        if "OCT_paths" in v:
            assert all(v["OCT_paths"][n:n+2].tolist()==sorted(s["ids"][j].split(",")[1].split()) for j,n in zip(i,off))
        d=dict(ids=s["ids"],y=s["labels"],counts=s["counts"],idx=i,cfp=s[cf],oct=s[octkey],g=s[route],
               base=s[mean],first=v[views][off],second=v[views][off+1])
        if anchor:
            d["anchor"]=s[anchor].argmax(1)
        elif anchor_subset is not None:
            with np.load(anchor_subset,allow_pickle=False) as q:
                assert np.array_equal(q["ids"],d["ids"][i]) and np.array_equal(q["labels"],d["y"][i])
                d["anchor"]=np.full(len(d["y"]),-1)
                d["anchor"][i]=q["anchor"].argmax(1)
        else:
            d["anchor"]=np.full(len(d["y"]),-1)
        return d


def metrics(y,raw,prior,anchor):
    pred=raw.argmax(1)
    post=softmax(raw.astype(float),axis=1)
    actual=np.unique(y)
    return dict(N=len(y),correct=int((pred==y).sum()),PCV_to_wet=int(((y==PCV)&(pred==WET)).sum()),
                wet_to_PCV=int(((y==WET)&(pred==PCV)).sum()),repair_vs_current=int(((prior!=y)&(pred==y)).sum()),
                new_wrong_vs_current=int(((prior==y)&(pred!=y)).sum()),
                lost_existing_corrections=int(((anchor>=0)&(anchor!=y)&(prior==y)&(pred!=y)).sum()),
                anchor_coverage=int((anchor>=0).sum()),
                PCV_AP=average_precision_score(y==PCV,post[:,PCV]),wet_AP=average_precision_score(y==WET,post[:,WET]),
                mAP=float(np.mean([average_precision_score(y==c,post[:,c]) for c in actual])),
                mAUC=float(np.mean([roc_auc_score(y==c,post[:,c]) for c in actual])),
                macro_F1=float(f1_score(y,pred,labels=actual,average="macro",zero_division=0)))


def table(name,entries):
    with (HERE/name).open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=entries[0].keys())
        w.writeheader()
        w.writerows(entries)


def main():
    assert digest(HERE/"locked_protocol.json")=="b53019655e2035c846306424b1518c3b7a88952ca90b5da4b82c40bc3cdab5a4"
    ins={}
    groups={}
    prev=read(BR/"protocol.json")
    for name,keys in (
        ("legacy_dev79",("CFP_logits","corrected_OCT_logits","route","baseline_logits","native_per_view_OCT_logits","single_logits")),
        ("holdout122_fit488",("CFP_logits","OCT_corrected_logits","route","new_EI_MSRA_median","OCT_per_view_logits","new_EI_MSRA_single")),
    ):
        original=prev["source_caches"]["dev79" if name=="legacy_dev79" else "holdout122"]
        path=R/original["path"]
        check(path,original["sha256"],ins)
        groups[name]=from_cache(path,path,keys)
    pair=R/"ei_m3_calibration97_pair_build_20261123/server_results"
    patches=R/"ei_m3_spatial_evidence_matched_20261123/server_results"
    hold=R/"ei_m3_flip_only_holdout122_20261123/server_results"
    cfp=R/"module2_cfp_confirmation_locked_20261128/verified_remote"
    a,b=read(patches/"export_complete.json"),read(hold/"export_complete.json")
    assert all(a[k]==b[k] for k in ("checkpoint_sha256","adapter_sha256","frozen_state_SHA256"))
    f=pair/"calibration97.npz";p=patches/"calibration97_responses.npz";h=hold/"development122_responses.npz"
    compared=cfp/"msra_dual32_outputs.npz"
    for path,hash_ in ((f,a["exports"]["calibration97"]["baseline_sha256"]),(p,a["exports"]["calibration97"]["sha256"]),
                       (h,b["exports"]["development122"]["sha256"]),(compared,read(cfp/"completed.json")["output_SHA256"])):
        check(path,hash_,ins)
    groups["calibration97_fit390"]=from_cache(f,p,("f","o","g","base","slice_scores",None),compared)
    groups["holdout122_fit390"]=from_cache(h,h,("f","o","g","base","slice_scores",None))
    totals,case_rows,decisions=[],[],[]
    for name,d in groups.items():
        native=(np.stack([d["cfp"],d["oct"]],axis=1)*d["g"][:,:,None]).sum(axis=1)
        assert np.array_equal(native,d["base"]), (name,np.abs(native-d["base"]).max())
        idx=d["idx"]
        patched,mask,factor=dampen_oct_margin(d["oct"][idx],d["first"],d["second"])
        revised=d["base"].astype(np.float64).copy()
        positions=idx[mask]
        updated=d["cfp"][positions].astype(float)*d["g"][positions,[0]][:,None]+patched[mask]*d["g"][positions,[1]][:,None]
        revised[positions,PCV]=updated[:,PCV]
        revised[positions,WET]=updated[:,WET]
        assert np.array_equal(revised[:, :2],d["base"][:,:2])
        unaffected=np.ones(len(revised),dtype=bool);unaffected[positions]=False
        assert np.array_equal(revised[unaffected],d["base"][unaffected])
        current=d["base"].argmax(1);choice=revised.argmax(1)
        before=metrics(d["y"],d["base"],current,d["anchor"])
        after=metrics(d["y"],revised,current,d["anchor"])
        for condition,row in (("module2_existing",before),("same_m2_conflict_damping",after)):
            totals.append(dict(cohort=name,condition=condition,applied=len(positions),K2=len(idx),**row))
        passes=bool(after["new_wrong_vs_current"]==0 and after["lost_existing_corrections"]==0
                    and all(after[k]<=before[k] for k in ("PCV_to_wet","wet_to_PCV"))
                    and all(after[k]+1e-12>=before[k] for k in ("PCV_AP","wet_AP")))
        decisions.append(dict(cohort=name,passes_protection=passes,difference_in_correct=after["correct"]-before["correct"]))
        for j,i in zip(np.flatnonzero(mask),positions):
            y=d["y"][i];anchor=d["anchor"][i]
            case_rows.append(dict(cohort=name,record_id=d["ids"][i],truth=CLASSES[y],
                anchor=CLASSES[anchor] if anchor>=0 else "NOT_AVAILABLE",original_module2=CLASSES[current[i]],
                damped=CLASSES[choice[i]],rho=factor[j],flag="fixed" if current[i]!=y and choice[i]==y else
                "harmed" if current[i]==y and choice[i]!=y else "same_prediction" if current[i]==choice[i] else "changed_wrong",
                first_oct_margin=float(d["first"][j,PCV])-float(d["first"][j,WET]),
                second_oct_margin=float(d["second"][j,PCV])-float(d["second"][j,WET]),
                native_oct_margin=float(d["oct"][i,PCV])-float(d["oct"][i,WET]),
                revised_oct_margin=patched[j,PCV]-patched[j,WET]))
        print(name, len(positions), "correct",before["correct"],after["correct"],"fix/harm",after["repair_vs_current"],after["new_wrong_vs_current"],
              "PCV to wet",before["PCV_to_wet"],after["PCV_to_wet"],"wet to PCV",before["wet_to_PCV"],after["wet_to_PCV"],
              "lost baseline corrections",after["lost_existing_corrections"],"guard",passes)
    table("metrics.csv",totals)
    table("targeted_cases.csv",case_rows)
    go=all(d["passes_protection"] for d in decisions) and any(d["difference_in_correct"]>0 for d in decisions)
    with (HERE/"result.json").open("x",encoding="utf-8") as f:
        json.dump(dict(status="PASS_DEVELOPMENT_ONLY" if go else "REJECT_FIXED_INPLACE_CHANGE",
            decisions=decisions,input_SHA256=ins,training=False,model_forward=False,official_Test=False,
            historical_outputs_unchanged=True,patient_independence="UNKNOWN"),f,indent=2)


if __name__=="__main__":
    main()
