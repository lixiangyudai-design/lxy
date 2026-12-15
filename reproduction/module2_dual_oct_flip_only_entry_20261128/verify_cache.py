"""Independent expected-output replay from audited inputs and previous exact arithmetic."""
import importlib.util
from pathlib import Path
import json
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
R=HERE.parent
HELPERS=R/"ei_dsmil_patch_interface_20261108"
PREV=R/"module2_dual_oct_wet_ap_attribution_20261128"
sys.path.insert(0,str(HELPERS))
from conflict_readout import Module2ConflictReadout, PCV, WET
spec=importlib.util.spec_from_file_location("prior_ap_attribution",PREV/"attribute_ap.py")
ref=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
old=ref.old

def write(name,data):
    with (HERE/name).open("x",encoding="utf-8") as f:json.dump(data,f,indent=2,allow_nan=False)

def main():
    exact=old.read(PREV/"execution.json")
    verified={}
    for p,h in exact["inputs"].items():old.check(R/p,h,verified)
    prior=Module2ConflictReadout().eval()
    assert sum(p.numel() for p in prior.parameters())==0 and not prior.state_dict()
    sources={
      "calibration97_fit390": R/"ei_m3_spatial_evidence_matched_20261123/server_results/calibration97_responses.npz",
      "holdout122_fit390": R/"ei_m3_flip_only_holdout122_20261123/server_results/development122_responses.npz",
    }
    receipts={}
    pack={}
    for name,z in ref.cohorts().items():
        expected=ref.apply_existing(z)
        base=z["base"]
        committed=expected.argmax(1)!=base.argmax(1)
        rounded=expected.astype(np.float32)
        assert np.array_equal(committed,rounded.argmax(1)!=base.argmax(1))
        gold=np.where(committed[:,None],rounded,base)
        tensors=lambda a:torch.from_numpy(a)
        j_by_index={i:j for j,i in enumerate(z["idx"])}
        bags=[tensors(np.stack([z["first"][j_by_index[i]],z["second"][j_by_index[i]]])) if k==2 else torch.zeros((k,4),dtype=torch.float32)
              for i,k in enumerate(z["counts"])]
        args=[tensors(z["cfp"]),tensors(z["oct"]),bags,tensors(z["g"])]
        off=prior.from_corrected(*args,enabled=False).numpy()
        out,detail=prior.from_corrected(*args,diagnostics=True)
        assert np.array_equal(off,base) and np.array_equal(detail["original"].numpy(),base)
        assert out.dtype==torch.float32 and np.array_equal(out.numpy(),gold)
        assert np.array_equal(detail["committed"].numpy(),committed)
        changed=np.any(expected!=base,axis=1)
        if changed.any():
            assert np.array_equal(detail["proposed_rows"].numpy(),np.flatnonzero(changed))
            assert np.array_equal(detail["proposed_pair_f64"].numpy(),expected[changed][:,[PCV,WET]])
        assert np.array_equal(out.numpy()[~committed],base[~committed])
        metrics=old.metrics(z["y"],out.numpy(),base.argmax(1),z["anchor"])
        prior_metric=old.metrics(z["y"],np.where(committed[:,None],expected,base),base.argmax(1),z["anchor"])
        assert all(abs(metrics[k]-prior_metric[k])<1e-12 for k in metrics)
        receipts[name]=dict(records=len(base),flips=int(committed.sum()),no_flip_exact=int((~committed).sum()),
                            candidate_f64_exact=True,native_float32_exact=True,metrics=metrics)
        if name in sources:
            role="calibration97" if name=="calibration97_fit390" else "development122"
            payload=dict(ids=z["ids"],labels=z["y"],f=z["cfp"],o=z["oct"],g=z["g"],base=base,counts=z["counts"],
                         expected_uncast=expected,expected_output=gold,expected_flip=committed)
            with np.load(sources[name],allow_pickle=False) as z0:
                assert np.array_equal(z0["ids"],z["ids"]) and np.array_equal(z0["labels"],z["y"])
                payload.update({k:z0[k] for k in ("slice_scores","offsets")})
            pack.update({role+"_"+k:v for k,v in payload.items()})
        print(name, len(base), int(committed.sum()), "float32 and pre-cast float64 exact")
    with (HERE/"live_expected.npz").open("xb") as f:np.savez_compressed(f,**pack)
    frozen=old.read(R/"ei_m3_flip_only_holdout122_20261123/server_results/export_complete.json")
    train=old.read(R/"ei_m3_calibration97_pair_build_20261123/server_results/precheck.json")
    annotation={"calibration97":train["split_SHA256"]["calibration97"],
                 "development122":frozen["exports"]["development122"]["annotation_SHA256"]}
    write("remote_pins.json",dict(checkpoint=frozen["checkpoint_sha256"],adapter=frozen["adapter_sha256"],
         state=frozen["frozen_state_SHA256"],protocol=old.digest(HERE/"locked_protocol.json"),
         expected=old.digest(HERE/"live_expected.npz"),annotation=annotation))
    write("cache_entry_verified.json",dict(state="PASS",receipts=receipts,source_sha256=verified,
          no_new_forward=True,training=False,test_access=False,parameters=0))

if __name__=="__main__":
    main()
