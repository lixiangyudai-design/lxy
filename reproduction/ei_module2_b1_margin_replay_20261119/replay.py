"""Compare frozen CFP and fusion scores on the 390 fitting records only."""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent / "ei_module2_pretrain_final_audit_20261119_run02"
sys.path.insert(0, str(AUDIT))
from common import OUT, STORE, Cache, assert_frozen, load_frozen, locked_config, new_unit, read, save, score, sha, state_hash

CLASSES = ("no_amd", "dry_amd", "pcv", "wet_amd")
CHECKPOINT = "c3012b579c405d388287a4ed349b3d6ce90ba91159ed7e8c67eaf15e9318d978"


def summary(rows):
    def stats(values):
        x = np.asarray(values)
        return dict(increases=int((x > 0).sum()), ties=int((x == 0).sum()), decreases=int((x < 0).sum()),
                    minimum=float(x.min()), q25=float(np.quantile(x,.25)), median=float(np.median(x)),
                    mean=float(x.mean()), q75=float(np.quantile(x,.75)), maximum=float(x.max()))

    groups = {"all": rows}
    groups.update({name: [row for row in rows if row["truth"] == name] for name in CLASSES})
    groups.update({"single_oct": [row for row in rows if row["K"] == 1],
                   "multiple_oct": [row for row in rows if row["K"] > 1]})
    levels = ("cfp_logits", "ei_logits", "ei_probability", "final_probability")
    return {name: dict(n=len(group),
                       stages={key: stats([row[key+"_wet_minus_pcv_change"] for row in group]) for key in levels},
                       correct_B0=sum(row["pred_B0"] == row["truth"] for row in group),
                       correct_B1=sum(row["pred_B1"] == row["truth"] for row in group),
                       corrected=sum(row["pred_B0"] != row["truth"] == row["pred_B1"] for row in group),
                       new_errors=sum(row["pred_B0"] == row["truth"] != row["pred_B1"] for row in group))
            for name, group in groups.items()}


@torch.inference_mode()
def main():
    started = time.monotonic()
    torch.set_grad_enabled(False)
    cfg = locked_config()
    cache_receipt = read(OUT / "cache_integrity.json")
    trial = read(OUT / "trial_completion.json")
    checkpoint = OUT / "B1_step0049.pt"
    meta = cache_receipt["cache"]["train"]
    runtime_inputs = {
        STORE / "train_patches.npy": meta["feature_sha256"],
        STORE / "train_base.npz": meta["baseline_fields_sha256"],
        OUT / "records_train.json": meta["record_map_sha256"],
        checkpoint: CHECKPOINT,
    }
    assert all(sha(p) == h for p,h in runtime_inputs.items())
    assert trial["checkpoint_sha256"]["B1"] == CHECKPOINT and trial["steps_per_arm"] == 49
    _, model, paths, before, original_state = load_frozen()
    assert original_state == trial["original_state"] == cache_receipt["original_state_sha256"]
    adapter = new_unit(cfg)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert (saved["arm"], saved["steps"], saved["seed"]) == ("B1", 49, cfg["seed"])
    assert saved["config_sha256"] == trial["config_sha256"]
    adapter.load_state_dict(saved["state"], strict=True)
    adapter.eval().requires_grad_(False)
    adapter_sha = state_hash(adapter)
    data = Cache("train")
    assert len(data.records) == 390
    head = model.second_backbones["0"].fc
    rows = []
    error_route = error_probability = 0.0
    for start in range(0,len(data.records),cfg["batch_size"]):
        indices = np.arange(start, min(start+cfg["batch_size"], len(data.records)))
        b = data.batch(indices)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            orig_cfp = head(b["cfp"])
        assert torch.equal(orig_cfp, b["cfp_logits"])
        base = score(adapter, head, b, "B0")
        new = score(adapter, head, b, "B1")
        assert torch.equal((torch.stack((orig_cfp,b["oct_logits"]),dim=1)*b["route"].unsqueeze(-1)).sum(1),
                           base.ei_logits)
        assert torch.isfinite(new.cfp_logits).all() and torch.isfinite(new.probabilities).all()
        a0, a1 = base.ei_logits.double().softmax(1), new.ei_logits.double().softmax(1)
        route = b["route"][:,0:1].double()
        cfp_change = new.cfp_logits.double() - base.cfp_logits.double()
        ei_change = new.ei_logits.double() - base.ei_logits.double()
        e = (ei_change-route*cfp_change).abs().max().item()
        p = ((new.probabilities-base.probabilities)-(a1-a0)*.5).abs().max().item()
        rounding_bound = 8*torch.finfo(base.ei_logits.dtype).eps * (
            1 + base.cfp_logits.float().abs().max().item() + new.cfp_logits.float().abs().max().item()
            + b["oct_logits"].float().abs().max().item())
        assert e <= rounding_bound and p <= 4*torch.finfo(torch.float64).eps
        error_route, error_probability = max(error_route,e),max(error_probability,p)
        all_values = {
            "cfp_logits": (base.cfp_logits,new.cfp_logits), "ei_logits": (base.ei_logits,new.ei_logits),
            "ei_probability": (a0,a1), "final_probability": (base.probabilities,new.probabilities)
        }
        arrays = {k: (v0.double().cpu().numpy(), v1.double().cpu().numpy()) for k,(v0,v1) in all_values.items()}
        fixed = {k: b[k].double().cpu().numpy() for k in ("oct_logits","first","route")}
        for j,i in enumerate(indices):
            record = data.records[i]
            row = dict(record_id=record["id"], truth=CLASSES[record["label"]], K=len(record["oct"]),
                       route_cfp=fixed["route"][j,0],route_oct=fixed["route"][j,1])
            for key,(a_before,a_after) in arrays.items():
                for tag,a in (("B0",a_before[j]),("B1",a_after[j])):
                    row.update({f"{key}_{tag}_{name}":a[k] for k,name in enumerate(CLASSES)})
                    row[f"{key}_{tag}_wet_minus_pcv"] = a[3]-a[2]
                    if key == "final_probability":
                        row[f"pred_{tag}"] = CLASSES[a.argmax()]
                row[key+"_wet_minus_pcv_change"] = row[key+"_B1_wet_minus_pcv"]-row[key+"_B0_wet_minus_pcv"]
            row.update({f"fixed_{key}_{name}":fixed[key][j,k] for key in ("oct_logits","first")
                        for k,name in enumerate(CLASSES)})
            rows.append(row)
    assert_frozen(model, paths, before, original_state)
    assert state_hash(adapter) == adapter_sha and all(p.grad is None for p in adapter.parameters())
    assert all(sha(p)==h for p,h in runtime_inputs.items())
    detail = HERE / "b1_fit390_per_record.csv"
    with detail.open("x",newline="",encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    save(HERE/"b1_fit390_summary.json", dict(status="PASS", split="upstream_unique", in_sample=True,
         summaries=summary(rows), fixed_EI_checkpoint=cache_receipt["checkpoint_sha256"],
         original_state_sha256=original_state, b1_weights_sha256=CHECKPOINT, b1_state_sha256=adapter_sha,
         precision="cached FP32 patches and original CUDA BF16 CFP head", frozen_unchanged=True,
         max_abs_EI_route_identity_error=error_route,max_abs_half_probability_identity_error=error_probability,
         input_SHA256={str(path.resolve()):h for path,h in runtime_inputs.items()},
         records_sha256=sha(detail), seconds=time.monotonic()-started, optimizer_steps=0,
         raw_image_reads=0, dev_forward=0, holdout_forward=0, formal_test_reads=0))
    print("390 fixed-cache forward records complete")


if __name__ == "__main__":
    main()
