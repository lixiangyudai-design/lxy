"""Recover stage-two score margins from existing, aligned development probabilities."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

OUT = Path(__file__).resolve().parent
REPRO = OUT.parent
LABELS = ["no_amd", "dry_amd", "pcv", "wet_amd"]
FIRST = REPRO / "ei_pre_int_evidence_20261118/first_stage_calibration97.npz"
STAGE2 = (REPRO / "ei_correction_calibration_protocol_20261118/verified_download"
          / "calibration97_outputs.npz")
TRIAL = (REPRO / "ei_module2_pretrain_final_audit_20261119/server_results/results"
         / "trial_per_record.csv")
HASHES = {
    FIRST: "e1db26333ed650b79e644c3bfb4a48d56f9654727d0b2a1ee62b8d4e0e869add",
    STAGE2: "c32bfe39b8f37177ae8adf8c2bd635ff13993501a611d6605005edd28e4aff2e",
    TRIAL: "f4067806744ce3cd9bd1eb43b6f5fe461cfe0ca56a263654e9a0e7ec3f9e8d9b",
}


def stats(x):
    return dict(n=len(x), increases=int((x > 0).sum()), ties=int((x == 0).sum()),
                decreases=int((x < 0).sum()), median=float(np.median(x)),
                minimum=float(x.min()), maximum=float(x.max()))


def margin(p):
    return p[:, 3] - p[:, 2]


def main():
    for path, digest in HASHES.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
    with TRIAL.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    with np.load(FIRST,allow_pickle=False) as f, np.load(STAGE2,allow_pickle=False) as e:
        ids = [r["record_id"] for r in rows]
        labels = np.array([LABELS.index(r["label"]) for r in rows])
        assert len(set(ids)) == len(ids) == 97
        assert f["ids"].tolist() == e["ids"].tolist() == ids
        assert np.array_equal(f["labels"],labels) and np.array_equal(e["labels"],labels)
        p_first = softmax(f["OCT_first"].astype("float64"),axis=1)
        logits = e["mean"].astype("float64")
        p_ei_base = softmax(logits,axis=1)
        route = e["route"].astype("float64")[:,0]
    p0, p1 = (np.array([json.loads(r[f"{arm}_probabilities"]) for r in rows]) for arm in ("B0","B1"))
    reference_error = float(np.abs(p0-(p_first+p_ei_base)*.5).max())
    assert reference_error <= 1e-15 and min(route)>0
    # The 50% mixture can be reversed. A log-probability ratio removes the unknown score offset.
    base, trained = p0*2-p_first, p1*2-p_first
    for p in (base,trained):
        assert np.allclose(p.sum(1),1,atol=1e-14,rtol=0)
        assert np.isfinite(p).all() and p.min()>0
    log_ratio_base = np.log(base[:,3]) - np.log(base[:,2])
    assert np.allclose(log_ratio_base,margin(logits),atol=1e-9,rtol=0)
    log_ratio_trained = np.log(trained[:,3]) - np.log(trained[:,2])
    delta_ei = log_ratio_trained - log_ratio_base
    delta_cfp = delta_ei / route
    delta_final = margin(p1)-margin(p0)
    delta_ei_probability = margin(trained)-margin(base)
    assert np.allclose(delta_final, .5*delta_ei_probability, atol=1e-15, rtol=0)
    key_values = dict(inferred_cfp_logit_margin=delta_cfp, ei_logit_margin=delta_ei,
                      ei_probability_margin=delta_ei_probability, final_probability_margin=delta_final)
    record_path = OUT / "saved_dev97_stage_attribution.csv"
    with record_path.open("x",encoding="utf-8-sig",newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["record_id","truth","K","B0_pred","B1_pred","cfp_route",*key_values])
        for i,row in enumerate(rows):
            writer.writerow([row[k] for k in ("record_id","label","K","B0_pred","B1_pred")]
                            + [route[i],*(q[i] for q in key_values.values())])
    result = dict(status="DEV97_OFFLINE_ATTRIBUTION_PASS", baseline_probability_max_abs_error=reference_error,
                  baseline_log_ratio_max_abs_error=float(np.abs(log_ratio_base-margin(logits)).max()),
                  cfp_route_range=[float(route.min()),float(route.max())],
                  margin_sign_convention="wet_amd minus pcv", inferred_CFP_not_measured_directly=True,
                  groups={label: {k:stats(v[mask]) for k,v in key_values.items()} for label,mask in [
                      ("all",np.ones(97,dtype=bool)), *((label,labels==j) for j,label in enumerate(LABELS))]},
                  input_SHA256={str(path):h for path,h in HASHES.items()},
                  fit390_status="NOT_RUN_SERVER_UNAVAILABLE", model_forwards=0, optimizer_steps=0)
    with (OUT/"saved_dev97_stage_attribution.json").open("x",encoding="utf-8") as out:
        json.dump(result,out,ensure_ascii=False,allow_nan=False,indent=2)
    print(json.dumps(dict(result={k:result[k] for k in (
        "baseline_probability_max_abs_error","baseline_log_ratio_max_abs_error","cfp_route_range")},groups={
        k:result["groups"][k] for k in ("all","pcv","wet_amd")}),ensure_ascii=False))


if __name__ == "__main__":
    main()
