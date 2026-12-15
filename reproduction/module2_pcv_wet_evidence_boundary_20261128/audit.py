"""Audit existing evidence, using true classes only to calculate optimistic ceilings."""
from pathlib import Path
import csv
import hashlib
import json

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
R = HERE.parent
BRIGHT = R / "module2_oct_brightness_stability_20261128"
CFP = R / "module2_cfp_confirmation_locked_20261128"
PATCH = R / "ei_m3_score_only_matched_20261123"
PCV, WET = 2, 3
CLASSES = ("no_amd", "dry_amd", "pcv", "wet_amd")
EPS = 1e-7


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(path, expected, sources):
    assert sha(path) == expected, str(path)
    sources[str(path.relative_to(R))] = expected


def maximum_true_margin(vertices, truth):
    """Maximize the smallest true-versus-competitor margin in the convex hull."""
    vertices = np.asarray(vertices, dtype=np.float64)
    k = len(vertices)
    rest = [j for j in range(4) if j != truth]
    margins = vertices[:, [truth]] - vertices[:, rest]
    result = linprog(np.r_[np.zeros(k), -1.0], A_ub=np.c_[-margins.T, np.ones(3)], b_ub=np.zeros(3),
                     A_eq=np.r_[np.ones(k), 0.0][None, :], b_eq=[1.0],
                     bounds=[(0.0, 1.0)] * k + [(None, None)], method="highs")
    assert result.success, result.message
    return float(-result.fun)


def dual(path, spec):
    with np.load(path, allow_pickle=False) as cache:
        ix = np.flatnonzero(cache["counts"] == 2)
        off = cache["offsets"][ix]
        assert np.array_equal(np.diff(cache["offsets"]), cache["counts"])
        assert all(cache["OCT_paths"][j:j+2].tolist()==sorted(rid.split(",")[1].split())
                   for j,rid in zip(off,cache["ids"][ix]))
        anchor, mean, views = spec
        return dict(ids=cache["ids"][ix], y=cache["labels"][ix], anchor=cache[anchor][ix],
                    mean=cache[mean][ix], cfp=cache["CFP_logits"][ix], oct=cache["OCT_mean_logits"][ix],
                    route=cache["route"][ix], first=cache[views][off], second=cache[views][off+1])


def main():
    sources = {}
    inputs = read(BRIGHT / "protocol.json")["source_caches"]
    cohorts = {}
    for name, spec in (
        ("holdout122", ("new_EI_MSRA_single", "new_EI_MSRA_mean", "OCT_per_view_logits")),
        ("dev79", ("single_logits", "native_mean_logits", "native_per_view_OCT_logits")),
    ):
        path = R / inputs[name]["path"]
        verify(path, inputs[name]["sha256"], sources)
        cohorts[name] = dual(path, spec)
    done = read(CFP / "verified_remote/completed.json")
    path = CFP / "verified_remote/msra_dual32_outputs.npz"
    aux = CFP / "remote_expected.npz"
    verify(path, done["output_SHA256"], sources)
    verify(aux, read(CFP / "remote_pins.json")["expected"], sources)
    assert not done["training"] and not done["test_read"]
    with np.load(path, allow_pickle=False) as z,np.load(aux, allow_pickle=False) as a:
        i = z["indices"]
        assert np.array_equal(i,np.flatnonzero(a["counts"]==2))
        assert np.array_equal(a["ids"][i],z["ids"]) and np.array_equal(a["labels"][i],z["labels"])
        assert np.array_equal(z["mean"],a["base"][i]) and np.array_equal(z["cfp"],a["f"][i])
        cohorts["calibration97"] = dict(ids=z["ids"],y=z["labels"],anchor=z["anchor"],mean=z["mean"],
                 cfp=z["cfp"],oct=a["o"][i],route=a["g"][i],first=z["first_view"],second=z["second_view"])
    all_ids = np.concatenate([cohort["ids"] for cohort in cohorts.values()])
    assert len(set(all_ids)) == len(all_ids) == 97

    patch_path = PATCH / "calibration_outputs.npz"
    patch_hash = next(line.split()[0] for line in (PATCH/"SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines()
                      if line.split()[-1] == "calibration_outputs.npz")
    verify(patch_path,patch_hash,sources)
    with np.load(patch_path,allow_pickle=False) as p:
        patch = dict(p)
    lookup = {key:i for i,key in enumerate(patch["ids"])}
    patch_ix = [lookup[key] for key in cohorts["calibration97"]["ids"]]
    assert np.array_equal(patch["labels"][patch_ix],cohorts["calibration97"]["y"])
    assert np.array_equal(patch["baseline"][patch_ix],cohorts["calibration97"]["mean"])

    rows = []
    summaries = []
    for name, z in cohorts.items():
        route = z["route"]
        assert np.isfinite(route).all() and (route >= 0).all()
        assert np.allclose(route.sum(axis=1),1.0,rtol=0.0,atol=1e-6)
        cfp_contrib = route[:, [0]] * z["cfp"]
        def fixed(oct_logits):
            return cfp_contrib + route[:, [1]] * oct_logits
        native = fixed(z["oct"])
        assert np.array_equal(native,z["mean"]), (name,float(np.abs(native-z["mean"]).max()))
        baseline = z["mean"].argmax(1)
        for truth,wrong in ((PCV,WET),(WET,PCV)):
            subset=[]
            for i in np.flatnonzero((z["y"]==truth)&(baseline==wrong)):
                oct_readouts = np.stack([z["first"][i],z["second"][i],z["oct"][i]])
                fixed_vertices = np.stack([fixed(z[k])[i] for k in ("first","second","oct")])
                free_vertices = np.vstack([z["cfp"][i],oct_readouts])
                m_fixed = maximum_true_margin(fixed_vertices,truth)
                m_free = maximum_true_margin(free_vertices,truth)
                assert m_free + 2e-5 >= m_fixed
                assert (m_fixed > EPS) or not (fixed_vertices.argmax(1)==truth).any()
                is_cal = name=="calibration97"
                j=patch_ix[i] if is_cal else None
                row=dict(cohort=name, record_id=z["ids"][i], actual=CLASSES[truth],
                         mean_prediction=CLASSES[wrong], anchor_prediction=CLASSES[z["anchor"][i].argmax()],
                         **{f"{k}_true_minus_wrong":float(z[k][i,truth])-float(z[k][i,wrong])
                            for k in ("cfp","first","second","oct","mean")},
                         cfp_weight=float(route[i,0]), fixed_route_best_margin=m_fixed,
                         free_route_best_margin=m_free, fixed_route_can_repair=m_fixed>EPS,
                         free_route_can_repair=m_free>EPS,
                         score_only_prediction=CLASSES[patch["score_only"][j].argmax()] if is_cal else "",
                         permuted_patch_prediction=CLASSES[patch["permuted_layout"][j].argmax()] if is_cal else "",
                         spatial_patch_prediction=CLASSES[patch["true_layout"][j].argmax()] if is_cal else "")
                subset.append(row)
                rows.append(row)
            summaries.append(dict(cohort=name, dual_records=len(z["y"]), actual=CLASSES[truth], misclassified_as=CLASSES[wrong],
                                  class_support=int((z["y"]==truth).sum()), pair_errors=len(subset),
                                  can_repair_with_fixed_route=sum(x["fixed_route_can_repair"] for x in subset),
                                  can_repair_only_with_free_route=sum(x["free_route_can_repair"] and not x["fixed_route_can_repair"] for x in subset),
                                  no_strict_winner_even_with_free_route=sum(not x["free_route_can_repair"] for x in subset),
                                  anchor_was_right=sum(x["anchor_prediction"]==x["actual"] for x in subset)))
    for name,batch in (("casewise.csv",rows),("cohort_counts.csv",summaries)):
        with (HERE/name).open("x",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=batch[0].keys())
            writer.writeheader()
            writer.writerows(batch)
    with (HERE/"execution.json").open("x",encoding="utf-8") as f:
        json.dump(dict(input_SHA256=sources, cohorts={k:len(v["y"]) for k,v in cohorts.items()},
            original_fused_logits_reproduced_exactly=True, optimization="optimistic 4-way convex margin certificate, not deployable patient weights",
            zero_margin_tolerance=EPS, weights_saved=False, training=False, inference=False, Test=False),f,indent=2)
    for row in summaries:
        print(row)
    for row in rows:
        if row["cohort"]=="calibration97":
            print(row["record_id"].split(",")[0],row["actual"],row["fixed_route_can_repair"],row["free_route_can_repair"],
                 row["score_only_prediction"],row["permuted_patch_prediction"],row["spatial_patch_prediction"])


if __name__=="__main__":
    main()
