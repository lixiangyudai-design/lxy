"""Verify the saved metrics and exact frozen predictions without refitting."""
from pathlib import Path
import csv
import json
import numpy as np
from fit_matched import HERE, LABELS, PCV, WET, inputs, prior

result=prior.read(HERE/"result.json")
m={(x["role"],x["condition"]):x for x in result["metrics"]}
roles=inputs(HERE/"remote_expected.npz",HERE/"verified_remote/projected_patch_descriptor.npz")
with (HERE/"predictions.csv").open(encoding="utf-8-sig",newline="") as f: rec=list(csv.DictReader(f))
model=prior.read(HERE/"fitted_readouts.json")
assert model["fit_n"]==103 and all(a["parameters"]==33 and a["dimensions"]==32 for a in model["heads"].values())
for name in ("calibration97","development122"):
    z=roles[name]
    rows=[x for x in rec if x["role"]==name]
    assert [x["record_id"] for x in rows]==z["ids"].tolist()
    y=np.array([LABELS.index(row["truth"]) for row in rows])
    assert np.array_equal(y,z["y"])
    pred_base=z["base"].argmax(1)
    entry=np.array([row["eligible"]=="True" for row in rows])
    unreachable=np.array([row["unreachable"]=="True" for row in rows])
    for condition in ("baseline","scores_only","scores_plus_projected_patch"):
        raw=np.array([[float(row[condition+"_"+l+"_logit"]) for l in LABELS] for row in rows])
        pred=raw.argmax(1)
        assert [row[condition] for row in rows]==[LABELS[i] for i in pred]
        assert np.array_equal(raw[pred==pred_base],z["base"][pred==pred_base])
        assert np.array_equal(raw[:,[0,1]],z["base"][:,[0,1]])
        assert np.allclose(np.logaddexp(raw[:,PCV],raw[:,WET]),
                           np.logaddexp(z["base"][:,PCV].astype(float),z["base"][:,WET].astype(float)),rtol=0,atol=1e-12)
        values=prior.evaluate(raw,y,pred_base,entry,unreachable)
        assert all(abs(values[k]-m[(name,condition)][k])<1e-12 for k in values)
with (HERE/"verification.json").open("x",encoding="utf-8") as f:
    json.dump(dict(status="PASS",refits=0,rows=len(rec),patient_independence="UNKNOWN",
                   checks=["record IDs","frozen scores","retained-class score invariance","pair probability mass","metrics and direction counts"]),f,indent=2)
print("VERIFIED",len(rec),result["state"])
