"""Inspect candidate evidence without changing any predictions or thresholds."""
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
R = H.parent
PREV = R / "module3_preserve_module2_commits_20261129"
s = importlib.util.spec_from_file_location("frozen_prior", R / "module3_incremental_on_revised_module2_20261129/audit_incremental_module3.py")
a = importlib.util.module_from_spec(s)
s.loader.exec_module(a)
LABELS = a.CLASSES


def table(name, rows):
    with (H / name).open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    receipt = a.read(PREV/"protection_receipt.json")
    assert a.sha(PREV/"protection_receipt.json") == "a8cb14a5be12ab37d6c37e5059b074db2487d3afa30478b42bfd8c42616435aa"
    assert not receipt["test_access"]
    assert all(a.sha(R/p)==h for p,h in receipt["inputs_sha256"].items())
    anchor, param = a.verify_sources()
    plan = a.read(a.M2/"locked_protocol.json")
    assert anchor["ei_checkpoint_sha256"] == plan["checkpoint_sha256"]
    assert anchor["adapter_checkpoint_sha256"] == plan["adapter_sha256"]
    assert anchor["frozen_model_state_sha256"] == plan["frozen_state_sha256"]
    assert a.sha(a.M2/"scores_readout.py") == plan["readout_sha256"]
    assert a.sha(a.M2/"fixed_heads.json") == plan["fixed_head_sha256"]
    assert a.sha(a.LOCK) == plan["split_sha256"] == anchor["split_sha256"]
    groups=a.read(a.LOCK)
    guard=a.Module2ScoreReadout(a.M2/"fixed_heads.json").eval()
    cal=a.read(a.PATCH/"server_results/export_complete.json")
    hold=a.read(a.HOLD/"server_results/export_complete.json")
    rows=[]
    for role,key,file in (("upstream_unique","upstream_ids","fit390.npz"),
                          ("calibration97","calibration_ids","calibration97.npz"),
                          ("development122","development_ids",None)):
        desc,root=(cal,a.PATCH) if file else (hold,a.HOLD)
        rec=desc["exports"][role]
        bag=a.checked(root/"server_results"/rec["path"],rec["sha256"])
        z=a.checked(a.CAL/file,rec["baseline_sha256"]) if file else bag
        assert z["ids"].tolist()==groups[key]
        assert all(np.array_equal(z[k],bag[k]) for k in ("ids","labels","counts"))
        assert np.array_equal(np.diff(bag["offsets"]),z["counts"])
        revised=a.revise(guard,z,bag)
        proposals,final,accepted,delta=a.m3(bag,revised,param)
        pc,pn,pp=revised.argmax(1),z["base"].argmax(1),proposals.argmax(1)
        assert np.array_equal(accepted,final.argmax(1)!=pc)
        commits=pc!=pn
        keep=(pp!=pc)&~commits
        y=z["labels"]
        assert a.summary(y,pc,final.argmax(1))["changed"] == int(accepted.sum())
        assert int(commits.sum())==receipt["cohorts"][role]["m2_committed"]
        assert int((commits&accepted).sum())==receipt["cohorts"][role]["blocked"]
        # This is a decomposition of the same linear Patch residual, not a new readout.
        features=a.original.views(dict(maps=bag["maps"],offsets=np.arange(len(bag["maps"])+1)))["permuted_layout"]
        per_slice=((features-param["mean"])/param["scale"])@param["coefficients"]+param["intercept"]
        rebuild=np.asarray([per_slice[s:e].mean() for s,e in zip(bag["offsets"][:-1],bag["offsets"][1:])])
        assert np.allclose(rebuild,delta,atol=1e-12,rtol=0)
        for i in np.flatnonzero(keep):
            j,k=pc[i],pp[i]
            assert {j,k}=={2,3}
            s,e=bag["offsets"][i:i+2]
            direction=1 if k==2 else -1
            voxel=bag["slice_scores"][s:e,k].astype(float)-bag["slice_scores"][s:e,j]
            evidence=per_slice[s:e]*direction
            cap=abs(float(revised[i,j])-float(revised[i,k]))
            signed_cf=float(z["f"][i,k])-float(z["f"][i,j])
            signed_oc=float(z["o"][i,k])-float(z["o"][i,j])
            drop=None
            if len(evidence)>1:
                drop=float(np.delete(evidence,int(evidence.argmax())).mean())
            rows.append(dict(role=role,record_id=z["ids"][i],truth=LABELS[y[i]],from_class=LABELS[j],
                proposed_class=LABELS[k],effect="correction" if k==y[i] else "harm" if j==y[i] else "wrong_to_wrong",
                current_slice_gate=bool(accepted[i]),oct_count=int(e-s),oct_votes=int((voxel>0).sum()),
                cfp_margin_new_vs_old=signed_cf,oct_aggregate_margin_new_vs_old=signed_oc,
                cfp_weight=float(z["g"][i,0]),oct_weight=float(z["g"][i,1]),
                cfp_weighted_margin=signed_cf*float(z["g"][i,0]),oct_weighted_margin=signed_oc*float(z["g"][i,1]),
                baseline_gap=cap,new_class_patch_shift=float(np.mean(evidence)),
                patch_voting_slices=int((evidence>0).sum()),
                score_only_residual_after_dropping_strongest_patch_slice=drop,
                residual_still_exceeds_baseline_gap=drop>cap if drop is not None else None,
                patch_slice_residuals=json.dumps(evidence.tolist()),original_slice_margins=json.dumps(voxel.tolist())))
    table("case_evidence.csv",rows)
    checks = [
        ("CFP score preference",lambda x:x["cfp_margin_new_vs_old"]>0),
        ("Aggregate OCT score preference",lambda x:x["oct_aggregate_margin_new_vs_old"]>0),
        ("At least one OCT slice score preference",lambda x:x["oct_votes"]>0),
        ("Strict OCT slice majority",lambda x:2*x["oct_votes"]>x["oct_count"]),
        ("All OCT slices prefer proposal",lambda x:x["oct_votes"]==x["oct_count"]),
        ("At least one aggregate branch prefers proposal",lambda x:max(x["cfp_margin_new_vs_old"],x["oct_aggregate_margin_new_vs_old"])>0),
        ("Patch still exceeds baseline gap after removal",lambda x:x["residual_still_exceeds_baseline_gap"]),
    ]
    out=[]
    for scope,sub in (("all_proposals",rows),("currently_accepted",[x for x in rows if x["current_slice_gate"]])):
        for name,fn in checks:
            for group in ("correction","harm","wrong_to_wrong"):
                sel=[x for x in sub if x["effect"]==group]
                vals=[fn(x) for x in sel]
                out.append(dict(scope=scope,diagnostic=name,outcome=group,total=len(sel),
                                positive=sum(v is not None and bool(v) for v in vals),unavailable=vals.count(None)))
    table("evidence_counts.csv",out)
    source_files=[PREV/"protection_receipt.json",H/"locked_diagnostics.json"]
    with (H/"diagnostics_receipt.json").open("x",encoding="utf-8") as f:
        json.dump(dict(status="COMPLETE",n_proposals=len(rows),source_hashes={str(p.relative_to(R)):a.sha(p) for p in source_files},
                      cached_input_sha256=receipt["inputs_sha256"],patient_independence="UNKNOWN",
                      test_read=False,forwards=False,fitting=False,threshold_search=False,rule_changes=False),f,ensure_ascii=False,indent=2)
    for x in rows:
        print(x["role"],x["record_id"].split(",")[0],x["effect"],x["current_slice_gate"],
              "cfp",round(x["cfp_margin_new_vs_old"],3),"oct",round(x["oct_aggregate_margin_new_vs_old"],3),
              "votes",x["oct_votes"],x["oct_count"],"gap",round(x["baseline_gap"],3),
              "patch",round(x["new_class_patch_shift"],3),"drop",x["residual_still_exceeds_baseline_gap"])
    for x in out:
        if x["outcome"]!="wrong_to_wrong":
            print(x)

if __name__=="__main__":
    main()
