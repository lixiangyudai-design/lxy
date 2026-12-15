"""Frozen-prefix gradient comparison at the two fixed top16 states."""
import json
import sys
import time
from pathlib import Path

H = Path(__file__).resolve().parent
PREVIOUS = H.parent / "ei_fcanet_short_comparison_20261118"
sys.path.insert(0, str(PREVIOUS))
import run as reference

import numpy as np
import torch
import torch.nn.functional as F
from nets import build_model

CLASSES = ("no_amd", "dry_amd", "pcv", "wet_amd")


def write(name, data):
    with (H / name).open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def cosine(left, right):
    denom = float(left.norm() * right.norm())
    return float(left @ right) / denom if denom else None


def flatten(scores, parameters, retain_graph):
    gradients = torch.autograd.grad(scores, parameters, retain_graph=retain_graph)
    return torch.cat([g.detach().reshape(-1).double() for g in gradients])


def differentiable_output(model, cached, cfp_logits, cfp_cls):
    # Match original forward operations while permitting the OCT score gradient.
    # In the supervision readout the native routing weight remains detached.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        scores = torch.stack((cfp_logits.to(cached["OCT"].dtype), cached["OCT"]), dim=1)
        fusion = (scores * cached["route"].detach().unsqueeze(-1)).sum(1)
        # Only this diagnostic statistic includes the derivative through the
        # frozen router. A gate change naturally changes its input at inference.
        route = model.route(torch.cat((cfp_cls, cached["pooled"]), dim=1)).softmax(1)
        deployed = (scores * route.unsqueeze(-1)).sum(1)
    assert torch.equal(fusion, cached["final"])
    assert torch.equal(deployed, cached["final"])
    return fusion, deployed


def inspect_state(model, tail, gate, name):
    start = time.monotonic()
    before = reference.state_hash(gate)
    parameters = tuple(gate.parameters())
    labels = tail.meta["labels"]
    counts = np.bincount(labels, minlength=4)
    dimension = sum(p.numel() for p in parameters)
    concepts = ("oct_ce", "fusion_ce", "oct_margin", "fusion_margin", "fusion_fixed_route_margin")
    sums = {key: torch.zeros((4, dimension), device="cuda", dtype=torch.float64) for key in concepts}
    means = {key: np.zeros(4, dtype=np.float64) for key in concepts}
    correct = np.zeros((2, 4), dtype=int)
    for start_at in range(0, len(labels), 8):
        indices = np.arange(start_at, min(start_at + 8, len(labels)))
        y = torch.from_numpy(labels[indices]).long().cuda()
        out = tail.forward(gate, indices)
        cfp_logits = torch.from_numpy(tail.meta["CFP"][indices].copy()).cuda()
        cfp_cls = torch.from_numpy(tail.meta["CFP_CLS"][indices].copy()).cuda()
        fuse, deployed = differentiable_output(model, out, cfp_logits, cfp_cls)
        if name == "step0000":
            for key, stored in [("final", "mean"), ("OCT", "OCT_mean"), ("route", "route"), ("pooled", "OCT_mean_CLS")]:
                reference.bitwise(out[key], tail.meta[stored][indices], f"{name} {key}")
        oct_logits = out["OCT"].float()
        fuse = fuse.float()
        deployed = deployed.float()
        metrics = {
            "oct_ce": F.cross_entropy(oct_logits, y, reduction="none"),
            "fusion_ce": F.cross_entropy(fuse, y, reduction="none"),
            "oct_margin": oct_logits[:, 2] - oct_logits[:, 3],
            "fusion_margin": deployed[:, 2] - deployed[:, 3],
            "fusion_fixed_route_margin": fuse[:, 2] - fuse[:, 3],
        }
        present = np.unique(labels[indices])
        tasks = [(key, int(c), value[y == c].sum()) for key, value in metrics.items() for c in present]
        for index, (key, c, value) in enumerate(tasks):
            means[key][c] += float(value.detach())
            sums[key][c] += flatten(value, parameters, retain_graph=index + 1 < len(tasks))
        for c in present:
            correct[0, c] += int(((oct_logits.argmax(1) == y) & (y == c)).sum())
            correct[1, c] += int(((fuse.argmax(1) == y) & (y == c)).sum())
        if (start_at + 8) % 128 == 0 or start_at + 8 >= len(labels):
            reference.emit(dict(state=name, records=min(start_at + 8, len(labels)), seconds=time.monotonic() - start))
    assert reference.state_hash(gate) == before
    assert all(p.grad is None for p in list(model.parameters()) + list(parameters))
    assert all(not m.training for m in model.modules())
    for key in concepts:
        sums[key] /= torch.tensor(counts, device="cuda")[:, None]
        means[key] /= counts
        assert torch.isfinite(sums[key]).all(), key
    objective = {key: sums[key].mean(0) for key in ("oct_ce", "fusion_ce")}
    assert all(float(g.norm()) > 0 for g in objective.values())
    projections = {}
    contributions = {}
    for key, gradient in objective.items():
        length = float(gradient.norm())
        projections[key] = {
            metric: {
                "per_unit": (-sums[metric] @ gradient / length).tolist(),
                "raw_gradient_step": (-sums[metric] @ gradient).tolist(),
            }
            for metric in concepts
        }
        contributions[key] = (-sums["fusion_margin"] @ sums[key].T / (4 * length)).tolist()
    return {
        "state": name,
        "N": len(labels),
        "support": counts.tolist(),
        "elapsed_seconds": time.monotonic() - start,
        "state_SHA256_before_and_after": before,
        "objectives": {key: float(gradient.norm()) for key, gradient in objective.items()},
        "gradient_cosine": cosine(objective["oct_ce"], objective["fusion_ce"]),
        "class_loss_gradient_cosines": {key: [[cosine(g, h) for h in sums[key]] for g in sums[key]] for key in objective},
        "fusion_PCV_and_wet_margin_gradient_cosine": cosine(sums["fusion_margin"][2], sums["fusion_margin"][3]),
        "classwise_means": {key: value.tolist() for key, value in means.items()},
        "classwise_correct_oct_and_fusion": correct.tolist(),
        "projections": projections,
        "balanced_objective_class_contributions_to_fusion_margin_per_unit": contributions,
    }


def main():
    start = time.monotonic()
    previous = reference.read(PREVIOUS / "completed.json")
    locked = reference.read(PREVIOUS / "protocol_locked.json")
    reference.seed()
    split = reference.read(reference.S / "split_execution.json")
    fit_receipt = reference.read(PREVIOUS / "fit390_cache_completed.json")
    gate_checkpoint = PREVIOUS / "MULTISPECTRAL/gate_step0147.pt"
    inputs = {
        PREVIOUS / "fit390_tokens.npy": fit_receipt["tokens_SHA256"],
        PREVIOUS / "fit390_metadata.npz": fit_receipt["metadata_SHA256"],
        reference.checkpoint("EI"): previous["source_checkpoint_SHA256"],
        gate_checkpoint: reference.read(PREVIOUS / "freeze_checks.json")["MULTISPECTRAL"]["checkpoint_SHA256"],
        reference.S / "split_execution.json": locked["source_split_SHA256"],
    }
    for path, digest in inputs.items():
        assert reference.sha(path) == digest, str(path)
    frozen_config = reference.config("EI", reference.read(reference.S / "runtime_verified.json"))
    model = build_model(frozen_config["training_params"]["net"], frozen_config["training_params"], False, "mmc", 0).model
    model.load_state_dict(torch.load(reference.checkpoint("EI"), map_location="cpu", weights_only=True), strict=True)
    model.cuda().eval().requires_grad_(False)
    model_state = reference.state_hash(model)
    assert model_state == previous["source_state_SHA256"]
    torch.cuda.reset_peak_memory_stats()
    tail = reference.CachedTail(model, "fit390")
    assert tail.meta["ids"].tolist() == split["upstream_ids"]
    assert len(tail.meta["ids"]) == 390
    assert not set(tail.meta["ids"]) & set(split["calibration_ids"] + split["development_ids"] + split["quarantine_ids"])
    state_results = []
    gate = reference.OCTFrequencyGate("top16").cuda().eval()
    state_results.append(inspect_state(model, tail, gate, "step0000"))
    gate.load_state_dict(torch.load(gate_checkpoint, map_location="cpu", weights_only=True), strict=True)
    assert reference.state_hash(gate) == reference.read(PREVIOUS / "freeze_checks.json")["MULTISPECTRAL"]["gate_terminal_state_SHA256"]
    state_results.append(inspect_state(model, tail, gate, "step0147"))
    assert reference.state_hash(model) == model_state
    for path, digest in inputs.items():
        assert reference.sha(path) == digest, str(path)
    write("projection_vectors_and_receipt.json", {
        "status": "COMPLETE", "class_order": CLASSES, "states": state_results,
        "source_inputs_SHA256": {str(p): h for p, h in inputs.items()},
        "original_state_SHA256": model_state, "elapsed_seconds": time.monotonic() - start,
        "peak_GPU_allocated_bytes": torch.cuda.max_memory_allocated(),
        "optimizer_steps": 0, "calibration_forward": False, "development122_forward": False, "Test": False,
        "objective_averaging": "equal weight class means; expected balanced row objective",
        "projection_definition": "derivative of class-mean statistic in negative loss-gradient direction",
    })
    reference.emit(dict(status="COMPLETE", seconds=time.monotonic() - start))


if __name__ == "__main__":
    main()
