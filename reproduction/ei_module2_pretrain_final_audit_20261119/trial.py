"""Three disposable optimizer steps or one preapproved short epoch per arm."""
import csv
import json
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from common import (CONFIG, HERE, OUT, STORE, Cache, assert_frozen, load_frozen, locked_config,
                    new_unit, optimizer, read, save, score, sha, state_hash)

sys.path.insert(0,str(HERE.parent/"ei_oct_cross_layer_cls_20261119"))
from compare import NAMES, metrics, save_csv


def update(unit, opt, head, batch, arm, capture=False):
    opt.zero_grad(set_to_none=True)
    result = score(unit,head,batch,arm)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        actual_logits = head(result.cfp_cls)
    assert torch.equal(result.cfp_logits,actual_logits)
    # Existing second-stage CFP classification CE, with the fixed original weight of 1.
    loss = F.cross_entropy(result.cfp_logits.float(),batch["labels"])
    assert torch.isfinite(loss)
    loss.backward()
    grads = {}
    for name,p in unit.named_parameters():
        assert p.grad is None or torch.isfinite(p.grad).all()
        if capture:
            grads[name] = dict(grad_norm=None if p.grad is None else float(p.grad.norm()),
                               before=p.detach().clone())
    assert all(p.grad is None and not p.requires_grad for p in head.parameters())
    opt.step()
    if capture:
        for name,p in unit.named_parameters():
            delta = p.detach() - grads[name].pop("before")
            grads[name]["weight_delta_max"] = float(delta.abs().max())
            grads[name]["weight_delta_norm"] = float(delta.norm())
    assert all(torch.isfinite(p).all() for p in unit.parameters())
    return float(loss.detach()), grads


def first_three_checks(log,arm):
    first = log[0]["groups"]
    assert first["output.weight"]["grad_norm"] > 0 and first["output.weight"]["weight_delta_max"] > 0
    for name,v in first.items():
        if name != "output.weight":
            assert v["grad_norm"] in (0,None) and v["weight_delta_max"] == 0
    for row in log[1:]:
        for name,v in row["groups"].items():
            if arm == "B1" and name in ("query.weight","key.weight"):
                assert v["grad_norm"] is None and v["weight_delta_max"] == 0
            else:
                assert v["grad_norm"] > 0 and v["weight_delta_max"] > 0


def epoch_order(cfg):
    return np.random.default_rng(cfg["seed"]).permutation(cfg["fit_records"])


def optimizer_audit(head,cfg,state):
    train = Cache("train")
    unit = new_unit(cfg)
    initial = state_hash(unit)
    opt = optimizer(unit,cfg)
    assert {id(p) for group in opt.param_groups for p in group["params"]} == {id(p) for p in unit.parameters()}
    assert not ({id(p) for group in opt.param_groups for p in group["params"]} & {id(p) for p in head.parameters()})
    order = epoch_order(cfg)
    log = []
    for i in range(3):
        b = train.batch(order[i*8:(i+1)*8])
        loss,g = update(unit,opt,head,b,"B2",capture=True)
        log.append(dict(step=i+1,loss=loss,groups=g))
    first_three_checks(log,"B2")
    # A separate scalar verifies decoupled weight decay for explicit zero versus None.
    decay = {}
    for wd in (0.0,0.0001,0.01):
        explicit = torch.nn.Parameter(torch.ones(()))
        absent = torch.nn.Parameter(torch.ones(()))
        explicit.grad=torch.zeros_like(explicit)
        control=torch.optim.AdamW([explicit,absent],lr=cfg["optimizer"]["lr"],weight_decay=wd)
        control.step()
        decay[str(wd)]=dict(explicit_zero_gradient_delta=float(explicit.detach()-1),
                            none_gradient_delta=float(absent.detach()-1))
    assert decay["0.0"]["explicit_zero_gradient_delta"]==0
    assert decay["0.01"]["explicit_zero_gradient_delta"]!=0
    assert all(v["none_gradient_delta"]==0 for v in decay.values())
    save(OUT/"optimizer_probe.json",dict(status="PASS", initialized=initial, state_sha256=state,
         optimizer="AdamW", lr=cfg["optimizer"]["lr"], weight_decay=cfg["optimizer"]["weight_decay"],
         objective=cfg["objective"], first_three=log, decay_control=decay, perturbation=False,
         diagnostic_checkpoint_saved=False, diagnostic_arms=["B2"]))


@torch.inference_mode()
def evaluate(unit,head,data,arm,bs):
    probs=[]
    for start in range(0,len(data.records),bs):
        indices=np.arange(start,min(start+bs,len(data.records)))
        batch=data.batch(indices)
        p=score(unit,head,batch,arm).probabilities
        assert torch.isfinite(p).all()
        probs.extend(p.cpu().numpy())
    return np.asarray(probs)


def main():
    start=time.monotonic()
    cfg=locked_config()
    receipt=read(OUT/"cache_integrity.json")
    audit=read(OUT/"optimizer_probe.json")
    signed=read(HERE/"approval_sha256.json")
    assert len(signed)==4 and signed[CONFIG.name]==sha(CONFIG)==receipt["config_sha256"]
    assert receipt["status"]=="CACHE_VERIFIED" and audit["status"]=="PASS"
    for part, meta in receipt["cache"].items():
        for filename, k in ((STORE/f"{part}_patches.npy","feature_sha256"),
                            (STORE/f"{part}_base.npz","baseline_fields_sha256"),
                            (OUT/f"records_{part}.json","record_map_sha256")):
            assert sha(filename)==meta[k]
    _,model,paths,before,state=load_frozen()
    assert state==receipt["original_state_sha256"]==audit["state_sha256"]
    head=model.second_backbones["0"].fc
    train,dev=Cache("train"),Cache("dev")
    assert len(train.records)==cfg["fit_records"] and len(dev.records)==cfg["dev_records"]
    bs=cfg["batch_size"]
    baseline=evaluate(new_unit(cfg),head,dev,"B0",bs)
    order=epoch_order(cfg)
    probs={"B0":baseline}
    weights={}
    for arm in ("B1","B2"):
        unit=new_unit(cfg)
        assert state_hash(unit)==audit["initialized"]
        if arm=="B1":
            unit.key.requires_grad_(False)
            unit.query.requires_grad_(False)
        assert np.array_equal(evaluate(unit,head,dev,arm,bs),baseline)
        updater=optimizer(unit,cfg)
        steps=[]
        with (OUT/f"{arm}_train.csv").open("x",newline="",encoding="utf-8") as file:
            log=csv.writer(file)
            log.writerow(("step","loss","batch_size"))
            for step,offset in enumerate(range(0,len(order),bs),1):
                indices=order[offset:offset+bs]
                batch=train.batch(indices)
                amount,groups=update(unit,updater,head,batch,arm,capture=step<=3)
                log.writerow((step,amount,len(indices)))
                if step<=3:
                    steps.append(dict(step=step,loss=amount,groups=groups))
                if step%16==0 or step==cfg["steps_per_arm"]:
                    print(arm,"step",step,flush=True)
        assert step==cfg["steps_per_arm"]
        first_three_checks(steps,arm)
        if arm=="B2":
            assert steps==audit["first_three"]
        save(OUT/f"{arm}_first3.json",steps)
        target=OUT/f"{arm}_step{step:04d}.pt"
        with target.open("xb") as file:
            torch.save(dict(state=unit.state_dict(),arm=arm,seed=cfg["seed"],steps=step,
                            config_sha256=sha(CONFIG)),file)
        weights[arm]=sha(target)
        probs[arm]=evaluate(unit,head,dev,arm,bs)
    labels=dev.base["labels"]
    totals,classes,cases=[],[],[]
    for arm, p in probs.items():
        s,c=metrics(p,labels,baseline.argmax(1))
        totals.append(dict(arm=arm,**s))
        classes.extend(dict(arm=arm,**row) for row in c)
    for i,row in enumerate(dev.records):
        line=dict(record_id=row["id"],label=NAMES[labels[i]],K=len(row["oct"]))
        for arm,p in probs.items():
            line[arm+"_pred"]=NAMES[p[i].argmax()]
            line[arm+"_probabilities"]=json.dumps(p[i].tolist())
        cases.append(line)
    save_csv(OUT/"trial_metrics.csv",totals)
    save_csv(OUT/"trial_class_metrics.csv",classes)
    save_csv(OUT/"trial_per_record.csv",cases)
    assert_frozen(model,paths,before,state)
    save(OUT/"trial_completion.json",dict(status="SHORT_TRIAL_COMPLETE",checkpoint_sha256=weights,
         original_state=state, original_state_unchanged=True, steps_per_arm=49, total_updates=98,
         formal_Test=False, development122=False,b1_pm_trained=False,b3_trained=False,
         one_seed=cfg["seed"], config_sha256=sha(CONFIG),seconds=time.monotonic()-start))
    print("short trial complete",flush=True)


if __name__=="__main__":
    main()
