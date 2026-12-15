"""Remove the existing median adjustment without fitting or running EI."""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BEFORE=ROOT/"module2_dual_oct_conflict_inplace_20261128"
HELPER=ROOT/"ei_dsmil_patch_interface_20261108"
sys.path.insert(0,str(HELPER))
from median_readout import CenteredMedianEvidence
spec=importlib.util.spec_from_file_location("previous_stage_metric_replay",BEFORE/"replay_inplace.py")
ref=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
PCV,WET=ref.PCV,ref.WET
LABELS=ref.CLASSES

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def csv_out(name, rows):
    with (HERE/name).open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def adjustment(scores):
    values=scores.astype(np.float64)
    e=values-values.mean(axis=1,keepdims=True)
    return np.asarray(np.median(e,axis=0)-e.mean(axis=0),dtype=np.float32)


def source_undo(corrected, bags):
    delta=np.stack([adjustment(bag) for bag in bags])
    assert np.all(delta[np.array([len(b) for b in bags])<=2]==0)
    bit_words=np.arange(65536,dtype=np.uint32)
    universe=(bit_words<<16).view(np.float32)
    universe=np.unique(universe[np.isfinite(universe)])
    recovered=np.empty_like(corrected)
    inverse_matches=0
    for index,target in np.ndenumerate(corrected):
        addition=delta[index]
        if addition==0:
            bits=target.view(np.uint32)
            assert (bits & 0xffff)==0
            recovered[index]=target
        else:
            match=universe[(universe+addition)==target]
            assert len(match)==1,(index,float(target),float(addition),len(match))
            recovered[index]=match[0]
            inverse_matches+=1
    original=CenteredMedianEvidence().eval()
    restored=original(torch.from_numpy(recovered),[torch.from_numpy(a) for a in bags]).numpy()
    assert np.array_equal(restored,corrected)
    return recovered,inverse_matches


def main():
    assert sha(HERE/"locked_protocol.json")=="c6d5aa172483a9f37d097ffd200ffcb24b7e568356c75bb06a413b8ca4f5a4af"
    verified=ref.read(BEFORE/"result.json")["input_SHA256"]
    old=ref.read(ROOT/"module2_oct_brightness_stability_20261128/protocol.json")["source_caches"]
    dev,hold=[ROOT/old[k]["path"] for k in ("dev79","holdout122")]
    m=ROOT/"ei_m3_calibration97_pair_build_20261123/server_results/calibration97.npz"
    b=ROOT/"ei_m3_spatial_evidence_matched_20261123/server_results/calibration97_responses.npz"
    h=ROOT/"ei_m3_flip_only_holdout122_20261123/server_results/development122_responses.npz"
    used={}
    for path in (dev,hold,m,b,h):
        k=str(path.relative_to(ROOT))
        assert sha(path)==verified[k]
        used[k]=verified[k]
    metrics,per_record,parity,decisions=[],[],{},{}
    for name,path,view,k in (
        ("legacy_dev79",dev,dev,("CFP_logits","corrected_OCT_logits","route","baseline_logits","native_per_view_OCT_logits","single_logits","OCT_mean_logits","native_mean_logits")),
        ("holdout122_fit488",hold,hold,("CFP_logits","OCT_corrected_logits","route","new_EI_MSRA_median","OCT_per_view_logits","new_EI_MSRA_single","OCT_mean_logits","new_EI_MSRA_mean")),
        ("calibration97_fit390",m,b,("f","o","g","base","slice_scores",None,None,None)),
        ("holdout122_fit390",h,h,("f","o","g","base","slice_scores",None,None,None)),
    ):
        z=ref.from_cache(path,view,k[:6])
        with np.load(view,allow_pickle=False) as ff:
            off=ff["offsets"]; flat=ff[k[4]]
            bags=[flat[i:j].astype(np.float32) for i,j in zip(off[:-1],off[1:])]
        recovered,n=source_undo(z["oct"],bags)
        baseline=(np.stack((z["cfp"],z["oct"]),axis=1)*z["g"][:,:,None]).sum(axis=1)
        alternative=(np.stack((z["cfp"],recovered),axis=1)*z["g"][:,:,None]).sum(axis=1)
        assert np.array_equal(baseline,z["base"])
        assert np.array_equal(baseline[z["counts"]<=2],alternative[z["counts"]<=2])
        if k[6]:
            with np.load(path,allow_pickle=False) as ff:
                assert np.array_equal(recovered,ff[k[6]])
                assert np.array_equal(alternative,ff[k[7]])
        parity[name]=dict(replayed_median=True,direct_native_reference=k[6] is not None,
                          unique_nonzero_adjustment_bf16_entries=n)
        a_pred=baseline.argmax(1); b_pred=alternative.argmax(1)
        ma=ref.metrics(z["y"],baseline,a_pred,z["anchor"])
        mb=ref.metrics(z["y"],alternative,a_pred,z["anchor"])
        good_at_holdout=(any(mb[k]>ma[k]+1e-12 for k in ("macro_F1","mAP")) and
                         all(mb[k]+1e-12>=ma[k] for k in ("macro_F1","mAP")) and
                         all(mb[k]<=ma[k] for k in ("PCV_to_wet","wet_to_PCV")))
        decisions[name]=dict(current=ma["correct"],mean_only=mb["correct"],meets_fixed_screen=good_at_holdout)
        for arm,values in (("original_mean_plus_median",ma),("mean_only",mb)):
            metrics.append(dict(cohort=name,condition=arm,**values))
        for i,item in enumerate(z["ids"]):
            per_record.append(dict(cohort=name,record_id=item,truth=LABELS[z["y"][i]],
                 K=int(z["counts"][i]),original=LABELS[a_pred[i]],mean_only=LABELS[b_pred[i]],
                 **{f"{arm}_{label}":float(scores[i,j]) for arm,scores in (("original",baseline),("mean",alternative))
                   for j,label in enumerate(LABELS)}))
        print(name,ma["correct"],mb["correct"],"core",ma["macro_F1"],mb["macro_F1"],ma["mAP"],mb["mAP"],
              "flip fix/harm",mb["repair_vs_current"],mb["new_wrong_vs_current"],"pcv/wet",ma["PCV_to_wet"],mb["PCV_to_wet"],
              ma["wet_to_PCV"],mb["wet_to_PCV"],"AP",ma["PCV_AP"],mb["PCV_AP"],ma["wet_AP"],mb["wet_AP"],
              "screen",good_at_holdout)
    csv_out("metrics.csv",metrics)
    csv_out("per_record.csv",per_record)
    result=dict(status="ELIGIBLE_FOR_FIXED_TEST_REVIEW" if decisions["holdout122_fit390"]["meets_fixed_screen"] else "STOP_MEAN_ONLY_ABLATION",
                decisions=decisions,parity=parity,input_SHA256=used,new_training=False,new_model_forward=False,
                official_test_read=False,patient_independence="UNKNOWN")
    with (HERE/"result.json").open("x",encoding="utf-8") as f:json.dump(result,f,ensure_ascii=False,indent=2)

if __name__=="__main__":
    main()
