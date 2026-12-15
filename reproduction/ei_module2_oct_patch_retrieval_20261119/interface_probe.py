"""Run pure forward/backward prechecks without constructing an optimizer."""
import copy
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from audit_scope import CHAIN, HERE, hashes, protected_paths, read, save, sha
from runtime_probe import build_model, checkpoint, config, seed, state_hash
from module2 import OCTPatchRetrieval, frozen_cfp_readout, n_macs

CONFIGS = {"B1": ("mean", False), "B2": ("attention", False), "B3": ("attention", True)}


def call(layer, head, batch, arm, enabled=True):
    mode, excluded = CONFIGS[arm]
    return frozen_cfp_readout(
        layer, head, batch["cfp"], batch["patches"], batch["valid"],
        native_cfp_logits=batch["cfp_logits"], native_oct_logits=batch["oct_logits"],
        native_route=batch["route"], native_ei_logits=batch["fusion"],
        first_oct_logits=batch["first"], enable_module2=enabled, mode=mode, exclude_first=excluded)


def benchmark(layer, head, batch, arm):
    duration = {"forward_ms": [], "backward_ms": []}
    peak = {"forward_incremental_bytes": 0, "backward_incremental_bytes": 0}
    after = torch.cuda.Event(enable_timing=True)
    before = torch.cuda.Event(enable_timing=True)
    for i in range(15):
        layer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        initial = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        before.record()
        out = call(layer, head, batch, arm)
        loss = F.cross_entropy(out.cfp_logits.float(), batch["labels"])
        after.record()
        after.synchronize()
        if i >= 4:
            duration["forward_ms"].append(before.elapsed_time(after))
            peak["forward_incremental_bytes"] = max(
                torch.cuda.max_memory_allocated() - initial, peak["forward_incremental_bytes"])
        initial_back = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        before.record()
        loss.backward()
        after.record()
        after.synchronize()
        if i >= 4:
            duration["backward_ms"].append(before.elapsed_time(after))
            peak["backward_incremental_bytes"] = max(
                torch.cuda.max_memory_allocated() - initial_back, peak["backward_incremental_bytes"])
        del out, loss
    layer.zero_grad(set_to_none=True)
    return {**{name: float(np.median(t)) for name, t in duration.items()}, **peak,
            "measured_iterations": len(duration["forward_ms"]),
            "forward_includes_CE": True}


def main():
    started = time.monotonic()
    out = HERE / "interface_audit"
    out.mkdir()
    stage = HERE / "runtime_audit"
    source = read(stage / "completion.json")
    assert source["status"] == "SOURCE_RUNTIME_PASS" and source["historical_cuda_fields_bitwise"]
    before = hashes(protected_paths(local=False))
    assert before == source["protected"]
    seed()
    tp = config("EI", read(CHAIN / "runtime_verified.json"))["training_params"]
    assert tp["loss_func"] == "ce" and tp["second_single_loss_weight"] == 1
    model = build_model(tp["net"], tp, False, "mmc", 0).model
    model.load_state_dict(torch.load(checkpoint("EI"), map_location="cpu", weights_only=True), strict=True)
    model.cuda().eval().requires_grad_(False)
    state = state_hash(model)
    assert state == source["original_state"]
    head = model.second_backbones["0"].fc
    feature_file = stage / "real_batch.npz"
    with np.load(feature_file, allow_pickle=False) as file:
        batch = {k: torch.from_numpy(v.copy()).cuda() for k, v in file.items() if k != "ids"}
    for name in ("cfp", "patches", "route", "fusion", "cfp_logits", "oct_logits", "first"):
        batch[name] = batch[name].to(getattr(torch, source["original_dtypes"][name].split(".")[-1]))
    old_batch = {key: value.clone() for key, value in batch.items()}
    assert batch["valid"].sum(1).tolist() == source["source_batch"]["K"]
    initial = OCTPatchRetrieval().cuda()
    assert sum(p.numel() for p in initial.parameters()) == 196609
    off = call(initial, head, batch, "B2", False)
    assert torch.equal(off.ei_logits, batch["fusion"])
    report = {}
    for arm in CONFIGS:
        initial.zero_grad(set_to_none=True)
        value = call(initial, head, batch, arm)
        assert all(torch.equal(a, b) for a,b in zip(value, off))
        F.cross_entropy(value.cfp_logits.float(), batch["labels"]).backward()
        zero_start = {n: None if p.grad is None else float(p.grad.norm())
                      for n,p in initial.named_parameters()}
        assert zero_start["output.weight"] > 0
        assert all(z in (None, 0) for n,z in zero_start.items() if n != "output.weight")
        probe = copy.deepcopy(initial)
        probe.zero_grad(set_to_none=True)
        # A diagnostic parameter perturbation, with no optimizer or model update.
        with torch.no_grad():
            torch.nn.init.normal_(probe.output.weight, std=.015)
        value = call(probe, head, batch, arm)
        assert all(torch.isfinite(item).all() for item in value)
        if arm == "B3":
            one = batch["valid"].sum(1) == 1
            assert all(torch.equal(p[one], q[one]) for p,q in zip(value, off))
        F.cross_entropy(value.cfp_logits.float(), batch["labels"]).backward()
        connected = {n: None if p.grad is None else float(p.grad.norm()) for n,p in probe.named_parameters()}
        valid_names = set(connected) - ({"key.weight", "query.weight"} if arm == "B1" else set())
        assert all(np.isfinite(connected[n]) and connected[n] > 0 for n in valid_names)
        assert all(connected[n] is None for n in set(connected) - valid_names)
        report[arm] = dict(init_logits_probabilities_bitwise=True, initial_gradient_norms=zero_start,
                           diagnostic_gradient_norms=connected, active_parameters=sum(
                               p.numel() for n,p in probe.named_parameters() if n in valid_names),
                           forward_backward_real=benchmark(probe, head, batch, arm))
    worst = dict(batch)
    worst["patches"] = torch.randn((8, 5, 1024, 768), device="cuda", dtype=batch["patches"].dtype)
    worst["valid"] = torch.ones((8, 5), device="cuda", dtype=torch.bool)
    stress = OCTPatchRetrieval().cuda()
    with torch.no_grad():
        torch.nn.init.normal_(stress.output.weight, std=.015)
    timings = benchmark(stress, head, worst, "B2")
    assert all(torch.equal(batch[key], old_batch[key]) for key in batch)
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert not any(m.training for m in model.modules())
    assert state_hash(model) == state and hashes(protected_paths(local=False)) == before
    save(out / "completion.json", dict(status="INTERFACE_GRADIENT_PASS", Test=False,
                   optimizer_steps=0, original_parameter_and_buffer_changes=[],
                   original_state=state, feature_batch_SHA256=sha(feature_file),
                   K=source["source_batch"]["K"], head_frozen=True, route_frozen=True,
                   parameters_attention=196609, parameters_mean_active=98305,
                   attention_MACs_per_record={str(k): n_macs(k*1024) for k in range(1, 6)},
                   mean_MACs_per_record=n_macs(1024, mode="mean"), arms=report,
                   worst_dense_B8_K5=timings, device=torch.cuda.get_device_name(), 
                   seconds=time.monotonic()-started))
    print("forward, masks, gradients, integrity and resources verified", flush=True)


if __name__ == "__main__":
    main()
