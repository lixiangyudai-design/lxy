"""One FcaNet top16 trial using the original EI single-OCT input."""
from pathlib import Path
import csv
import json
import sys
import time
import copy

H = Path(__file__).resolve().parent
OLD = H.parent / "ei_fcanet_short_comparison_20261118"
sys.path.insert(0, str(OLD))
import run as base

import numpy as np
import torch
from torch.nn import functional as F
from nets import build_model
from nets.optimizer import Optimizer


def write(name, value):
    with (H / name).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def save_predictions(name, split, result):
    with (H / name).open("xb") as f:
        np.savez_compressed(f, ids=split.meta["ids"], labels=split.meta["labels"], **result)


def single_tail(model, name, role, split, verified):
    receipt = base.read(OLD / (name + "_cache_completed.json"))
    for label, key in (("tokens.npy", "tokens_SHA256"), ("metadata.npz", "metadata_SHA256")):
        path = OLD / (name + "_" + label)
        assert base.sha(path) == receipt[key]
        verified[path] = receipt[key]
    tail = base.CachedTail(model, name)
    assert tail.meta["ids"].tolist() == split[role]
    counts = tail.meta["counts"]
    assert np.all(counts >= 1)
    assert np.array_equal(np.diff(tail.meta["offsets"]), counts)
    assert tail.meta["offsets"][-1] == len(tail.tokens)
    # Keep the original record offsets. A single slot selects exactly the
    # original first sorted OCT candidate, even when a record has more.
    tail.meta["counts"] = np.ones_like(counts)
    return tail


def exact_single(tail, gate, name):
    out = base.evaluate_tail(tail, gate)
    base.bitwise(out["final"], tail.meta["single"], name)
    return out


def full_single_check(model, gate, tail, cfg):
    from data import build_dataloader
    sys.path.insert(0, str(base.ROOT / "reproduction/ei_dsmil_patch_interface_20261108"))
    from integration_helpers import controlled_readout, frozen_forward

    parameters = copy.deepcopy(cfg["training_params"])
    parameters["num_workers"] = 0
    loader = build_dataloader(cfg["paths"], parameters, cfg["augmentation_params"],
                              "upstream_unique", str(base.S / "mapping.json"), False)
    ids, xs, labels = next(iter(loader))
    idx = np.arange(len(ids))
    assert list(ids) == tail.meta["ids"][idx].tolist()
    assert labels.tolist() == tail.meta["labels"][idx].tolist()
    x = {k: v.float().contiguous().cuda() for k, v in xs.items()}

    def apply_gate(module, args):
        z = args[0]
        return (torch.cat((z[:, :5], gate(z[:, 5:1029]), z[:, 1029:]), dim=1),) + args[1:]

    handle = model.second_backbones["1"].backbone.blocks[-1].register_forward_pre_hook(apply_gate)
    try:
        with torch.inference_mode(), controlled_readout(model) as capture:
            out, cls, _ = frozen_forward(model, x, capture)
    finally:
        handle.remove()
    with torch.no_grad():
        cached = tail.forward(gate, idx)
    for key, value in (("final", out[0]), ("OCT", out[2][1]), ("route", out[3]), ("pooled", cls["1"])):
        base.bitwise(cached[key], value, "trained single full forward " + key)
    return len(ids)


def main():
    started = time.monotonic()
    base.seed()
    locked = base.read(OLD / "protocol_locked.json")
    original = base.read(OLD / "completed.json")
    cfg = base.config("EI", base.read(base.S / "runtime_verified.json"))
    tp = cfg["training_params"]
    original_split = base.S / "split_execution.json"
    split = base.read(original_split)
    verified = {
        original_split: locked["source_split_SHA256"],
        base.checkpoint("EI"): original["source_checkpoint_SHA256"],
        OLD / "gate.py": locked["gate_source_SHA256"],
        OLD / "FcaNet_layer.py": locked["author_source_SHA256"],
    }
    assert all(base.sha(path) == value for path, value in verified.items())
    model = build_model(tp["net"], tp, False, "mmc", 0).model
    model.load_state_dict(torch.load(base.checkpoint("EI"), map_location="cpu", weights_only=True), strict=True)
    model.cuda().eval().requires_grad_(False)
    state = base.state_hash(model)
    assert state == original["source_state_SHA256"] and not hasattr(model, "smsa_adapters")
    torch.cuda.reset_peak_memory_stats()
    train = single_tail(model, "fit390", "upstream_ids", split, verified)
    cal = single_tail(model, "calibration97", "calibration_ids", split, verified)
    assert len(train.meta["ids"]) == 390 and len(cal.meta["ids"]) == 97
    assert not set(train.meta["ids"]) & set(split["calibration_ids"] + split["development_ids"] + split["quarantine_ids"])
    exact_single(train, None, "train original EI single")
    gate = base.OCTFrequencyGate("top16").cuda().eval()
    initial_hash = base.state_hash(gate)
    assert initial_hash == base.read(OLD / "freeze_checks.json")["MULTISPECTRAL"]["gate_initial_SHA256"]
    initial = exact_single(cal, gate, "calibration original EI single")
    save_predictions("step0000_predictions.npz", cal, initial)
    assert base.state_hash(model) == state
    schedule_path = OLD / "fixed_training_batches.json"
    schedule = base.read(schedule_path)
    assert train.meta["ids"].tolist() == schedule["training_IDs"]
    batches = schedule["balanced_record_indices"]
    assert len(batches) == 147 and sum(map(len, batches)) == 1172
    write("initial_equivalence.json", dict(train_records=390, calibration_records=97, max_final_difference=0,
          initial_gate_SHA256=initial_hash, schedule_SHA256=base.sha(schedule_path), optimizer_steps=0))

    optimizer = Optimizer([gate], copy.deepcopy(tp))
    assert {id(p) for group in optimizer.optim.param_groups for p in group["params"]} == {id(p) for p in gate.parameters()}
    dct = gate.author.dct_layer.weight.detach().clone()
    gate.train()
    rows = []
    begin_training = time.monotonic()
    for step, batch in enumerate(batches, 1):
        indices = np.asarray(batch)
        labels = torch.from_numpy(train.meta["labels"][indices]).cuda()
        optimizer.z_grad()
        out = train.forward(gate, indices)
        loss = F.cross_entropy(out["OCT"].float(), labels)
        assert torch.isfinite(loss)
        loss.backward()
        gradients = [p.grad for p in gate.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in gradients)
        norms = [float(g.norm()) for g in gradients]
        assert norms[1] > 0
        assert all(p.grad is None and not p.requires_grad for p in model.parameters())
        assert all(not m.training for m in model.modules())
        rows.append(dict(step=step, batch_size=len(batch), loss=float(loss.detach()),
                         lr=optimizer.get_lr(), inner_norm=norms[0], outer_norm=norms[1]))
        optimizer.g_step()
        optimizer.update_lr()
        assert all(torch.isfinite(p).all() for p in gate.parameters())
        if step % 25 == 0 or step == 147:
            base.emit(dict(step=step, loss=rows[-1]["loss"]))
    assert rows[0]["inner_norm"] == 0 and any(row["inner_norm"] > 0 for row in rows[1:])
    gate.eval()
    terminal = base.evaluate_tail(cal, gate)
    checked = full_single_check(model, gate, train, cfg)
    assert base.state_hash(model) == state and base.state_hash(gate) != initial_hash
    assert torch.equal(dct, gate.author.dct_layer.weight)
    assert all(base.sha(path) == digest for path, digest in verified.items())
    save_predictions("step0147_predictions.npz", cal, terminal)
    with (H / "step0147_gate.pt").open("xb") as f:
        torch.save(gate.state_dict(), f)
    with (H / "training.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write("completion.json", dict(status="COMPLETE", optimizer_steps=len(rows), elapsed_seconds=time.monotonic()-started,
        training_and_evaluation_seconds=time.monotonic()-begin_training, original_state_SHA256=state,
        gate_checkpoint_SHA256=base.sha(H/"step0147_gate.pt"), dct_buffer_unchanged=True, full_forward_train_records=checked,
        full_forward_max_difference=0, peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
        Test=False, development122=False, input_SHA256={str(k): v for k, v in verified.items()}))
    base.emit(dict(status="COMPLETE", updates=len(rows)))


if __name__ == "__main__":
    main()
