"""Frozen offline incremental check of historical M3 above the revised M2."""
from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np
import torch

H=Path(__file__).resolve().parent
R=H.parent
M2=R/"module2_scores_only_formal_Test_20261128"
PATCH=R/"ei_m3_spatial_evidence_matched_20261123"
CAL=R/"ei_m3_calibration97_pair_build_20261123"/"server_results"
HOLD=R/"ei_m3_flip_only_holdout122_20261123"
CONF=R/"ei_m3_confirmed_flip_independent_readiness_20261123"
LOCK=R/"ei_correction_calibration_protocol_20261118"/"split_execution.json"
sys.path[:0]=[str(M2),str(R/"ei_dsmil_patch_interface_20261108"),str(HOLD),str(CONF)]
from scores_readout import Module2ScoreReadout
from evaluate import verify_sources,candidate,original
from frozen_writeback import confirm_oct_flip
CLASSES=original.CLASS_NAMES


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path,digest):
    assert sha(path)==digest,str(path)
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def table(name, rows):
    with (H/name).open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summary(y,src,dst):
    hit=src==y
    right=dst==y
    flip=src!=dst
    return dict(base_correct=int(hit.sum()),correct=int(right.sum()),
        corrected=int((~hit&right).sum()),harmed=int((hit&~right).sum()),
        changed_wrong=int((flip&~hit&~right).sum()),changed=int(flip.sum()))


def revise(guard,z,bag):
    tf=lambda a:torch.from_numpy(a)
    blocks=[tf(bag["slice_scores"][i:j]) for i,j in zip(bag["offsets"][:-1],bag["offsets"][1:])]
    result,trace=guard.from_corrected(tf(z["f"]),tf(z["o"]),blocks,tf(z["g"]),diagnostics=True)
    assert np.array_equal(trace["original"].numpy(),z["base"])
    return result.numpy()


def m3(bag,logits,param):
    proposal,delta,_,_=candidate(bag,logits,param)
    patch=proposal["flip_only"]
    chosen,accept=confirm_oct_flip(logits,patch,bag["slice_scores"],bag["offsets"])
    return patch,chosen,accept,delta


def main():
    ancestor,par=verify_sources()
    m2_plan=read(M2/"locked_protocol.json")
    assert ancestor["ei_checkpoint_sha256"]==m2_plan["checkpoint_sha256"]
    assert ancestor["adapter_checkpoint_sha256"]==m2_plan["adapter_sha256"]
    assert ancestor["frozen_model_state_sha256"]==m2_plan["frozen_state_sha256"]
    assert sha(M2/"scores_readout.py")==m2_plan["readout_sha256"]
    assert sha(M2/"fixed_heads.json")==m2_plan["fixed_head_sha256"]
    assert sha(LOCK)==ancestor["split_sha256"]==m2_plan["split_sha256"]
    split=read(LOCK)
    guard=Module2ScoreReadout(M2/"fixed_heads.json").eval()
    cal_ref=read(PATCH/"server_results/export_complete.json")
    hold_ref=read(HOLD/"server_results/export_complete.json")
    upstream_ref=read(CAL/"backbone_completed.json")
    for r in (cal_ref,hold_ref):
        assert r["frozen_state_SHA256"]==ancestor["frozen_model_state_sha256"]
        assert r["checkpoint_sha256"]==ancestor["ei_checkpoint_sha256"]
        assert r["adapter_sha256"]==ancestor["adapter_checkpoint_sha256"]
    archived=read(CONF/"readiness.json")
    assert sum(x.numel() for x in guard.parameters())==0
    known_rows={}
    m2_ref=R/"module2_pcv_wet_oct_gradient_matched_20261128"
    m2_ref_manifest=read(R/"module2_mean_residual_ablation_20261128/scores_only_candidate_pins.json")
    assert sha(m2_ref/"predictions.csv")==m2_ref_manifest["inputs_SHA256"][str((m2_ref/"predictions.csv").relative_to(R))]
    with (m2_ref/"predictions.csv").open(encoding="utf-8-sig",newline="") as f:
        known_rows={(z["role"],z["record_id"]):z for z in csv.DictReader(f)}
    tally,details,cohorts=[],[],{}
    sources={}
    for role,split_key,n,basefile in (("upstream_unique","upstream_ids",390,"fit390.npz"),
                                    ("calibration97","calibration_ids",97,"calibration97.npz"),
                                    ("development122","development_ids",122,None)):
        is_hold=basefile is None
        export=(hold_ref if is_hold else cal_ref)["exports"][role]
        images=(HOLD if is_hold else PATCH)/"server_results"/export["path"]
        bag=checked(images,export["sha256"])
        sources[str(images.relative_to(R))]=export["sha256"]
        if is_hold:
            z=bag
        else:
            data=CAL/basefile
            assert export["baseline_sha256"]==upstream_ref["exports"][basefile]
            z=checked(data,export["baseline_sha256"])
            sources[str(data.relative_to(R))]=export["baseline_sha256"]
        assert len(set(z["ids"]))==n and z["ids"].tolist()==split[split_key]
        assert all(np.array_equal(z[k],bag[k]) for k in ("ids","labels","counts"))
        assert np.array_equal(np.diff(bag["offsets"]),z["counts"])
        old=z["base"]
        assert np.array_equal((np.stack((z["f"],z["o"]),axis=1)*z["g"][:,:,None]).sum(1), old)
        new=revise(guard,z,bag)
        y=z["labels"]
        if role!="upstream_unique":
            for i,rid in enumerate(z["ids"]):
                if z["counts"][i]==2:
                    record=known_rows[role,rid]
                    expected=np.array([float(record["scores_only_"+cls+"_logit"]) for cls in CLASSES],dtype=np.float32)
                    assert np.array_equal(new[i],expected) and record["truth"]==CLASSES[y[i]]
                else:
                    assert np.array_equal(new[i],old[i])
        before_patch,before_confirm,accept_old,d0=m3(bag,old,par)
        after_patch,after_confirm,accept_new,d1=m3(bag,new,par)
        assert np.array_equal(d0,d1)
        assert np.array_equal(after_confirm[~accept_new],new[~accept_new])
        p0,pn,poc,pnp,pnc=(x.argmax(1) for x in (old,new,before_confirm,after_patch,after_confirm))
        absorbed=(p0!=y)&(poc==y)&(pn==y)
        proposed=pnp!=pn
        assert np.array_equal(accept_new,pnc!=pn) and np.all(proposed|~accept_new)
        match={"original_M2":(old,old),"new_M2":(old,new),
               "old_M3_on_original_M2":(old,before_confirm),
               "old_M3_proposals_on_new_M2":(new,after_patch),
               "old_M3_confirmed_on_new_M2":(new,after_confirm)}
        for condition,(a,b) in match.items():
            result=original.evaluate(b,y)["metrics"]["softmax"]
            cm=result["confusion_matrix"]
            row=dict(role=role,condition=condition,n=n,**summary(y,a.argmax(1),b.argmax(1)),
                     Macro_F1=result["F1"],mAP=result["mAP"],mAUC=result["mAUC"],
                     pcv_as_wet=cm[2][3],wet_as_pcv=cm[3][2],
                     classifier_ap_pcv=result["class_AP"][2],classifier_ap_wet=result["class_AP"][3])
            tally.append(row)
        cohorts[role]=dict(n=n,absorbed_legacy_m3_repairs=int(absorbed.sum()),
                    new_M2_wrong=int((pn!=y).sum()),
                    proposed=summary(y,pn,pnp),confirmed=summary(y,pn,pnc),
                    rejected_correct_proposals=int((proposed&~accept_new&(pnp==y)).sum()),
                    rejected_harmful_proposals=int((proposed&~accept_new&(pn==y)).sum()))
        interesting=(p0!=pn)|(p0!=poc)|proposed
        for i in np.flatnonzero(interesting):
            s,e=bag["offsets"][i:i+2]
            slice_score=bag["slice_scores"][s:e]
            if pn[i]!=pnp[i]:
                view_margins=slice_score[:,pnp[i]]-slice_score[:,pn[i]]
                support=int((view_margins>0).sum())
            else:
                view_margins=[]
                support=None
            info=dict(role=role,record_id=z["ids"][i],oct_count=int(z["counts"][i]),truth=CLASSES[y[i]],
                    old_m2=CLASSES[p0[i]],old_m3=CLASSES[poc[i]],new_m2=CLASSES[pn[i]],
                    m3_proposed_class=CLASSES[pnp[i]],m3_confirmed_class=CLASSES[pnc[i]],
                    m3_proposed=bool(proposed[i]),m3_accepted=bool(accept_new[i]),
                    legacy_repair_absorbed_by_m2=bool(absorbed[i]),slice_votes=support,
                    slice_margin_new_vs_baseline=json.dumps([float(v) for v in view_margins]),
                    m3_proposal_effect="correction" if proposed[i] and pnp[i]==y[i] else "harm" if proposed[i] and pn[i]==y[i] else
                       "wrong_to_wrong" if proposed[i] else "unchanged",
                    baseline_final_pcv_minus_wet=float(new[i,2]-new[i,3]),frozen_patch_residual=float(d1[i]))
            details.append(info)
    table("cohort_metrics.csv",tally)
    table("changed_and_confirmed_cases.csv",details)
    result=dict(status="NONTEST_CACHED_REPLAY_COMPLETE",cohorts=cohorts,sources=sources,
                archived_readiness_sha256=sha(CONF/"readiness.json"),
                patient_independence="UNKNOWN",trained=False,fit=False,test_access=False,model_forward=False)
    with (H/"audit.json").open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,ensure_ascii=False)
    print(json.dumps(cohorts,indent=2,ensure_ascii=False))
    for row in details:
        if row["m3_proposed"] or row["legacy_repair_absorbed_by_m2"]:
            print(row["role"],row["record_id"].split(",")[0],row["truth"],row["new_m2"],row["m3_proposed_class"],
                  row["m3_proposal_effect"],row["m3_accepted"],row["slice_votes"],row["oct_count"],row["legacy_repair_absorbed_by_m2"])

if __name__=="__main__":
    main()
