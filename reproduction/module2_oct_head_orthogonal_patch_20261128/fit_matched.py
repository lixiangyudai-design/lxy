"""Run one capacity-matched pair of readouts on the frozen projected-Patch descriptors."""
import csv
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=ROOT/"module2_pcv_wet_oct_gradient_matched_20261128"
REMOTE=HERE/"verified_remote"
BOUNDARY=ROOT/"module2_pcv_wet_evidence_boundary_20261128"

def import_file(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

prior=import_file("fixed_binary_readout",BASE/"run.py")
boundary=import_file("existing_score_boundary",BOUNDARY/"audit.py")
PCV,WET=prior.PCV,prior.WET
LABELS=prior.LABELS


def save_json(name, obj):
    with (HERE/name).open("x",encoding="utf-8") as f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)


def save_table(name, rows):
    with (HERE/name).open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def inputs(source, extra):
    with np.load(source,allow_pickle=False) as expected,np.load(extra,allow_pickle=False) as features:
        roles={}
        for key,n in (("upstream_unique",107),("calibration97",32),("development122",41)):
            p=key+"_"
            idx=np.flatnonzero(expected[p+"counts"]==2)
            assert len(idx)==n
            off=expected[p+"offsets"][idx]
            ids=expected[p+"ids"][idx]
            y=expected[p+"labels"][idx]
            assert np.array_equal(ids,features[p+"ids"]) and np.array_equal(y,features[p+"labels"])
            desc=features[p+"desc"]
            assert desc.shape==(n,768) and np.isfinite(desc).all()
            f=expected[p+"f"][idx];o=expected[p+"o"][idx];route=expected[p+"g"][idx]
            s1=expected[p+"slice_scores"][off];s2=expected[p+"slice_scores"][off+1]
            base=expected[p+"base"][idx]
            assert np.array_equal((np.stack([f,o],axis=1)*route[:,:,None]).sum(axis=1),base)
            z=dict(ids=ids,y=y,base=base,extra=desc,common=np.concatenate([f,o,s1,s2],axis=1).astype(np.float64),
                   vertices=np.stack([f,o,s1,s2],axis=1))
            if key=="upstream_unique":
                mask=np.isin(y,[PCV,WET])
                z={k:v[mask] for k,v in z.items()}
            roles[key]=z
        return roles


def main():
    started=time.monotonic()
    sha=prior.sha
    pins=prior.read(HERE/"remote_pins.json")
    receipt=prior.read(REMOTE/"completed.json")
    assert sha(HERE/"locked_protocol.json")==pins["protocol"]=="5847d192eaaedc0fbeba7b6e40ca0e3a56c09ebd405fbe74e767b70baa92ed6d"
    frozen_fields=("checkpoint_SHA256","adapter_SHA256","frozen_state_SHA256")
    assert [receipt[k] for k in frozen_fields]==[pins[k] for k in ("checkpoint","adapter","state")]
    assert receipt["state"]=="COMPLETE" and receipt["exact_native_parity"] and receipt["weights_rank"]==4
    assert not receipt["training"] and receipt["parameter_updates"]==0 and not receipt["official_test_read"]
    assert receipt["max_abs_residual_head_projection"]<=1e-8
    assert sha(HERE/"remote_expected.npz")==pins["expected"]
    hashes=prior.read(REMOTE/"remote_SHA256.json")
    assert all(sha(REMOTE/name)==digest for name,digest in hashes.items())
    qualified=prior.read(HERE/"source_SHA256.json")
    assert all(sha(ROOT/name)==digest for name,digest in qualified.items())
    patch=REMOTE/"projected_patch_descriptor.npz"
    assert sha(patch)==receipt["output_SHA256"]
    groups=inputs(HERE/"remote_expected.npz",patch)
    train=groups["upstream_unique"]
    assert len(train["y"])==103
    standard=StandardScaler().fit(train["common"])
    powers=StandardScaler().fit(standard.transform(train["common"])**2)
    pca=PCA(n_components=16,svd_solver="full").fit(train["extra"])
    transform=StandardScaler().fit(pca.transform(train["extra"]))

    def design(z,condition):
        shared=standard.transform(z["common"])
        rest=(powers.transform(shared**2) if condition=="scores_only" else transform.transform(pca.transform(z["extra"])))
        return np.hstack((shared,rest))

    def state(obj):
        return dict(mean=obj.mean_.tolist(),scale=obj.scale_.tolist())

    models, heads={},{}
    for condition in ("scores_only","scores_plus_projected_patch"):
        design_train=design(train,condition)
        rank=int(np.linalg.matrix_rank(design_train))
        assert design_train.shape==(103,32) and rank==32, (condition,rank)
        learner=LogisticRegression(C=1.0,solver="lbfgs",tol=1e-9,max_iter=400,class_weight="balanced",random_state=0)
        learner.fit(design_train,train["y"]==PCV)
        assert learner.n_iter_[0]<400 and learner.coef_.size+learner.intercept_.size==33
        models[condition]=learner
        heads[condition]=dict(weights=learner.coef_.tolist(),intercept=learner.intercept_.tolist(),
                              dimensions=rank,iterations=int(learner.n_iter_[0]),parameters=33)
    save_json("fitted_readouts.json",dict(heads=heads,fit_n=103,fit_PCV=int((train["y"]==PCV).sum()),
             fit_wet=int((train["y"]==WET).sum()),input_scaler=state(standard),square_scaler=state(powers),
             patch_pca=dict(components=pca.components_.tolist(),mean=pca.mean_.tolist()),patch_scaler=state(transform)))
    with (BASE/"predictions.csv").open("r",encoding="utf-8-sig",newline="") as f:
        old={(r["role"],r["record_id"]):r for r in csv.DictReader(f)}
    table, details=[],[]
    outcomes={}
    for role in ("calibration97","development122"):
        z=groups[role];y=z["y"];start=z["base"].argmax(1)
        pair_error=((y==PCV)&(start==WET))|((y==WET)&(start==PCV))
        unreachable=np.zeros(len(y),dtype=bool)
        for i in np.flatnonzero(pair_error):
            unreachable[i]=boundary.maximum_true_margin(z["vertices"][i],int(y[i]))<=boundary.EPS
        score={"baseline":z["base"]}
        entries={}
        for k,m in models.items():
            score[k],entries[k],_=prior.writeback(z["base"],m.decision_function(design(z,k)))
        assert np.array_equal(entries["scores_only"],entries["scores_plus_projected_patch"])
        entry=entries["scores_only"]
        pred={k:v.argmax(1) for k,v in score.items()}
        for i,rid in enumerate(z["ids"]):
            old_row=old[role,rid]
            assert old_row["truth"]==LABELS[y[i]] and old_row["baseline"]==LABELS[start[i]]
            assert old_row["scores_only"]==LABELS[pred["scores_only"][i]]
            control_prior=[float(old_row["scores_only_"+c+"_logit"]) for c in LABELS]
            assert np.allclose(control_prior,score["scores_only"][i],rtol=0,atol=1e-12)
            details.append(dict(role=role,record_id=rid,truth=LABELS[y[i]],eligible=bool(entry[i]),unreachable=bool(unreachable[i]),
                               **{k:LABELS[v[i]] for k,v in pred.items()},
                               **{k+"_"+c+"_logit":float(out[i,j]) for k,out in score.items() for j,c in enumerate(LABELS)}))
        scores={k:prior.evaluate(v,y,start,entry,unreachable) for k,v in score.items()}
        table.extend(dict(role=role,condition=k,**value) for k,value in scores.items())
        a,b,c=map(scores.__getitem__,("baseline","scores_only","scores_plus_projected_patch"))
        outcome=dict(beat_control=c["correct"]>b["correct"],only_add_correct=c["harm"]==0,
            both_directions_protected=all(c[k]<=a[k] for k in ("PCV_to_wet","wet_to_PCV")),
            both_AP_protected=all(c[k]>=a[k] for k in ("PCV_AP","wet_AP")),
            unreachable=int(unreachable.sum()),entry_unreachable=int((unreachable&entry).sum()),
            extra_unreachable_corrections=int((unreachable&(pred["scores_plus_projected_patch"]==y)&(pred["scores_only"]!=y)).sum()))
        outcomes[role]=outcome
    guard_keys=("beat_control","only_add_correct","both_directions_protected","both_AP_protected")
    keep=all(all(o[k] for k in guard_keys) for o in outcomes.values()) and any(o["extra_unreachable_corrections"] for o in outcomes.values())
    save_table("metrics.csv",table)
    save_table("predictions.csv",details)
    save_json("result.json",dict(state="PASS_DEVELOPMENT_ONLY" if keep else "STOP_DESCRIPTOR",decisions=outcomes,
              metrics=table, fit=103,nominal_and_effective_parameters={"coefficients":32,"intercept":1,"input_rank":32},
              source_SHA256=qualified, model_forward="frozen feature export only",model_parameter_updates=0,test_access=False,
              paired_source_control_reproduced=True,runtime_seconds=time.monotonic()-started))
    print(json.dumps(dict(state="PASS_DEVELOPMENT_ONLY" if keep else "STOP_DESCRIPTOR",decisions=outcomes,metrics=table),ensure_ascii=False))


if __name__=="__main__":
    main()
