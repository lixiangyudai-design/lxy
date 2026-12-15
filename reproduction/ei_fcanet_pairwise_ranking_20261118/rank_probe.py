"""FcaNet pairwise supervision probe and one conditional, fixed-budget comparison."""
from pathlib import Path
import csv
import json
import sys
import time

H = Path(__file__).resolve().parent
PREVIOUS = H.parent / "ei_fcanet_short_comparison_20261118"
sys.path.insert(0, str(PREVIOUS))
import run as ref

import numpy as np
import torch
import torch.nn.functional as F
from nets import build_model
from nets.optimizer import Optimizer
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate

CLASSES = ("no_amd", "dry_amd", "pcv", "wet_amd")


def write_json(name, result):
    with (H / name).open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)


def write_csv(name, rows):
    with (H / name).open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fuse(model, tail, indices, out, measure_route):
    cfp = torch.from_numpy(tail.meta["CFP"][indices].copy()).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        scores = torch.stack((cfp.to(out["OCT"].dtype), out["OCT"]), dim=1)
        weight = out["route"].detach()
        if measure_route:
            cfp_cls = torch.from_numpy(tail.meta["CFP_CLS"][indices].copy()).cuda()
            weight = model.route(torch.cat((cfp_cls, out["pooled"]), dim=1)).softmax(1)
        logits = (scores * weight.unsqueeze(-1)).sum(1)
    assert torch.equal(logits, out["final"])
    return logits.float()


def margins(logits):
    return logits[:, 2] - logits[:, 3]


def pair_loss(margin, labels):
    pcv = margin[labels == 2]
    wet = margin[labels == 3]
    if len(pcv) and len(wet):
        return F.softplus(wet[None, :] - pcv[:, None]).mean()
    return margin.sum() * 0


def schedule_derivatives(saved_margin, labels, schedule):
    """Differentiate all existing scheduled pairs as a function of record scores."""
    margin = torch.tensor(saved_margin, dtype=torch.float64, requires_grad=True)
    oct_weights = np.zeros(len(labels), dtype=np.float64)
    losses = []
    n_pairs = 0
    for batch in schedule:
        index = np.asarray(batch)
        batch_labels = labels[index]
        np.add.at(oct_weights, index, 1.0 / (len(schedule) * len(index)))
        count = int((batch_labels == 2).sum() * (batch_labels == 3).sum())
        if count:
            n_pairs += count
            losses.append(pair_loss(margin[index], torch.from_numpy(batch_labels)))
    loss = torch.stack(losses).sum() / len(schedule)
    gradient, = torch.autograd.grad(loss, margin)
    assert abs(float(gradient.sum())) < 1e-12
    assert abs(oct_weights.sum() - 1) < 1e-12
    return oct_weights, gradient.detach().numpy(), float(loss.detach()), len(losses), n_pairs


def flat_grad(loss, params, retain):
    parts = torch.autograd.grad(loss, params, retain_graph=retain)
    return torch.cat([g.reshape(-1).detach().double() for g in parts])


def state_probe(model, tail, gate, schedule, state, expected_state):
    begin = time.monotonic()
    assert ref.state_hash(gate) == expected_state
    params = tuple(gate.parameters())
    y_all = tail.meta["labels"]
    batches = [np.arange(i, min(i + 8, len(y_all))) for i in range(0, len(y_all), 8)]
    margin_parts = []
    with torch.no_grad():
        for indices in batches:
            out = tail.forward(gate, indices)
            if state == "step0000":
                for key, cached in (("final", "mean"), ("route", "route"), ("OCT", "OCT_mean"), ("pooled", "OCT_mean_CLS")):
                    ref.bitwise(out[key], tail.meta[cached][indices], key)
            margin_parts.append(margins(out["final"].float()).cpu().numpy())
    cached_margin = np.concatenate(margin_parts)
    ce_weight, rank_weight, initial_rank_loss, covered, n_pairs = schedule_derivatives(cached_margin, y_all, schedule)
    groups = np.bincount(y_all, minlength=4)
    keys = ("oct_ce", "ranking", "pcv_margin", "wet_margin", "deployed_pair_loss")
    grads = {key: torch.zeros(sum(p.numel() for p in params), dtype=torch.float64, device="cuda") for key in keys}
    for indices in batches:
        y = torch.from_numpy(y_all[indices]).cuda()
        out = tail.forward(gate, indices)
        ranking = margins(fuse(model, tail, indices, out, measure_route=False))
        deployed = margins(fuse(model, tail, indices, out, measure_route=True))
        ref.bitwise(ranking, cached_margin[indices], state + " paired scores")
        rank_coeff = torch.from_numpy(rank_weight[indices]).cuda()
        ce_coeff = torch.from_numpy(ce_weight[indices]).cuda()
        losses = {
            "oct_ce": (F.cross_entropy(out["OCT"].float(), y, reduction="none") * ce_coeff).sum(),
            "ranking": (ranking * rank_coeff).sum(),
            "pcv_margin": deployed[y == 2].sum() / int(groups[2]),
            "wet_margin": deployed[y == 3].sum() / int(groups[3]),
            "deployed_pair_loss": (deployed * rank_coeff).sum(),
        }
        for j, (key, value) in enumerate(losses.items()):
            grads[key] += flat_grad(value, params, retain=j < len(losses) - 1)
    assert ref.state_hash(gate) == expected_state
    assert all(p.grad is None for p in list(model.parameters()) + list(params))
    assert all(torch.isfinite(value).all() for value in grads.values())
    assert all(float(grads[key].norm()) > 0 for key in ("oct_ce", "ranking"))
    ref.emit(dict(state=state, records=len(y_all), pair_batches=covered, pair_visits=n_pairs, elapsed=time.monotonic()-begin))
    return grads, dict(state=state, pair_batches=covered, pair_visits=n_pairs, pair_loss=initial_rank_loss,
                       gate_state_SHA256=expected_state, records=len(y_all), elapsed_seconds=time.monotonic()-begin)


def directions(grads, alpha):
    result = {}
    for key, vector in (("oct_ce", grads["oct_ce"]), ("ranking", grads["ranking"]),
                        ("combined", grads["oct_ce"] + alpha * grads["ranking"])):
        norm = float(vector.norm())
        effects = {name: -float(grads[name] @ vector) for name in ("pcv_margin", "wet_margin", "deployed_pair_loss")}
        effects["class_margin_separation"] = effects["pcv_margin"] - effects["wet_margin"]
        result[key] = dict(norm=norm, per_unit={name: value / norm for name, value in effects.items()}, raw=effects)
    return result


def train_one(model, train, cal, schedule, weight, config, base_state, initial_gate_hash):
    from sklearn.metrics import roc_auc_score

    gate = ref.OCTFrequencyGate("top16").cuda().eval()
    assert ref.state_hash(gate) == initial_gate_hash
    initial = ref.evaluate_tail(cal, gate, exact=True)
    for k in ("final", "OCT", "route", "pooled"):
        assert np.isfinite(initial[k]).all()
    optimizer = Optimizer([gate], config)
    assert {id(p) for g in optimizer.optim.param_groups for p in g["params"]} == {id(p) for p in gate.parameters()}
    gate.train()
    history = []
    for step, indices in enumerate(schedule, 1):
        indices = np.asarray(indices, dtype=int)
        y = torch.from_numpy(train.meta["labels"][indices]).cuda()
        optimizer.z_grad()
        out = train.forward(gate, indices)
        ce = F.cross_entropy(out["OCT"].float(), y)
        rank = pair_loss(margins(fuse(model, train, indices, out, measure_route=False)), y)
        loss = ce + weight * rank
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in gate.parameters())
        assert all(p.grad is None and not p.requires_grad for p in model.parameters())
        assert all(not m.training for m in model.modules())
        history.append(dict(step=step, batch=len(indices), oct_ce=float(ce.detach()), pair_loss=float(rank.detach()),
                            lr=optimizer.get_lr(), grad_norm=float(torch.sqrt(sum(p.grad.square().sum() for p in gate.parameters())))))
        optimizer.g_step()
        optimizer.update_lr()
        assert all(torch.isfinite(p).all() for p in gate.parameters())
        if step % 25 == 0 or step == len(schedule):
            ref.emit(dict(step=step, loss=float(loss.detach())))
    gate.eval()
    terminal = ref.evaluate_tail(cal, gate)
    assert ref.state_hash(model) == base_state
    assert ref.state_hash(gate) != initial_gate_hash
    assert torch.equal(gate.author.dct_layer.weight, ref.OCTFrequencyGate("top16").author.dct_layer.weight.cuda())
    with (H / "paired_step0147_predictions.npz").open("xb") as f:
        np.savez_compressed(f, ids=cal.meta["ids"], labels=cal.meta["labels"], **terminal)
    with (H / "paired_step0147_gate.pt").open("xb") as f:
        torch.save(gate.state_dict(), f)
    write_csv("training_loss.csv", history)
    y = cal.meta["labels"]
    mask = (y == 2) | (y == 3)
    previous = dict(np.load(PREVIOUS / "MULTISPECTRAL/step0147_predictions.npz", allow_pickle=False))
    assert np.array_equal(previous["ids"], cal.meta["ids"]) and np.array_equal(previous["labels"], y)
    rows = []
    baseline_ok = initial["final"].argmax(1) == y
    old_ok = previous["final"].argmax(1) == y
    for name, pred in (("original_mean", initial["final"]), ("original_top16_147", previous["final"]), ("paired_top16_147", terminal["final"])):
        metric = evaluate(pred, y)["metrics"]["softmax"]
        ok = pred.argmax(1) == y
        margin = pred.astype(np.float64)[:, 2] - pred.astype(np.float64)[:, 3]
        rows.append(dict(condition=name, correct=int(ok.sum()), PCV_vs_wet_AUC=roc_auc_score(y[mask] == 2, margin[mask]),
            corrected_vs_mean=int((ok & ~baseline_ok).sum()), new_errors_vs_mean=int((~ok & baseline_ok).sum()),
            corrected_vs_previous_top16=int((ok & ~old_ok).sum()), new_errors_vs_previous_top16=int((~ok & old_ok).sum()),
            **metric))
    write_json("comparison_metrics.json", rows)
    return rows


def main():
    start = time.monotonic()
    ref.seed()
    locked = ref.read(PREVIOUS / "protocol_locked.json")
    done = ref.read(PREVIOUS / "completed.json")
    cache = ref.read(PREVIOUS / "fit390_cache_completed.json")
    checks = ref.read(PREVIOUS / "freeze_checks.json")["MULTISPECTRAL"]
    path = PREVIOUS / "MULTISPECTRAL/gate_step0147.pt"
    previous_check = ref.read(H.parent / "ei_fcanet_fusion_supervision_review_20261118_retry/projection_vectors_and_receipt.json")
    sources = {
        ref.checkpoint("EI"): done["source_checkpoint_SHA256"],
        PREVIOUS / "fit390_tokens.npy": cache["tokens_SHA256"],
        PREVIOUS / "fit390_metadata.npz": cache["metadata_SHA256"],
        path: checks["checkpoint_SHA256"],
        ref.S / "split_execution.json": locked["source_split_SHA256"],
    }
    assert all(ref.sha(p) == digest for p, digest in sources.items())
    schedule = ref.read(PREVIOUS / "fixed_training_batches.json")
    config = ref.config("EI", ref.read(ref.S / "runtime_verified.json"))["training_params"]
    model = build_model(config["net"], config, False, "mmc", 0).model
    model.load_state_dict(torch.load(ref.checkpoint("EI"), map_location="cpu", weights_only=True), strict=True)
    model.cuda().eval().requires_grad_(False)
    base_state = ref.state_hash(model)
    assert base_state == done["source_state_SHA256"]
    torch.cuda.reset_peak_memory_stats()
    tail = ref.CachedTail(model, "fit390")
    split = ref.read(ref.S / "split_execution.json")
    assert tail.meta["ids"].tolist() == split["upstream_ids"] == schedule["training_IDs"]
    assert not set(tail.meta["ids"]) & set(split["calibration_ids"] + split["development_ids"] + split["quarantine_ids"])
    batches = schedule["balanced_record_indices"]
    assert len(batches) == 147 and sum(map(len, batches)) == 1172
    gate = ref.OCTFrequencyGate("top16").cuda().eval()
    initial_hash = checks["gate_initial_SHA256"]
    at_zero, zero = state_probe(model, tail, gate, batches, "step0000", initial_hash)
    alpha = float(at_zero["oct_ce"].norm() / at_zero["ranking"].norm())
    assert np.isfinite(alpha) and alpha > 0
    gate.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    at_terminal, terminal = state_probe(model, tail, gate, batches, "step0147", checks["gate_terminal_state_SHA256"])
    for result, vectors in ((zero, at_zero), (terminal, at_terminal)):
        result["directions"] = directions(vectors, alpha)
    assert ref.state_hash(model) == base_state
    # Compare the same length of parameter movement at each common checkpoint.
    # Require improved separation and less movement against wet at initialization
    # and against PCV at the prior endpoint, where the previous probe reversed.
    a = zero["directions"]["combined"]["per_unit"]
    b = zero["directions"]["oct_ce"]["per_unit"]
    c = terminal["directions"]["combined"]["per_unit"]
    d = terminal["directions"]["oct_ce"]["per_unit"]
    admission = dict(initial_separation_improves=a["class_margin_separation"] > b["class_margin_separation"],
                     initial_wet_protected=a["wet_margin"] <= b["wet_margin"],
                     endpoint_separation_improves=c["class_margin_separation"] > d["class_margin_separation"],
                     endpoint_pcv_protected=c["pcv_margin"] >= d["pcv_margin"])
    # Prior completed probe is required to identify the sign reversal used above.
    assert previous_check["status"] == "COMPLETE"
    assert previous_check["states"][0]["projections"]["oct_ce"]["fusion_margin"]["per_unit"][3] > 0
    assert previous_check["states"][1]["projections"]["oct_ce"]["fusion_margin"]["per_unit"][2] < 0
    write_json("zero_update_probe.json", dict(weight=alpha, weight_rule="match ranking and OCT CE gradient norms at initialization",
        states=[zero, terminal], admission=admission, model_state_SHA256=base_state, optimizer_steps=0,
        input_SHA256={str(p): v for p,v in sources.items()}, schedule_SHA256=ref.sha(PREVIOUS / "fixed_training_batches.json"),
        ranking_loss="mean softplus(wet margin - PCV margin) over all pairs within each eligible fixed batch; zero if absent",
        gradient_statistics="mean of batch gradients in the fixed 147-step schedule at fixed states",
        protocol_SHA256=ref.sha(H / "protocol.json"), calibration_forward=False, development122=False, Test=False))
    ref.emit(dict(preflight=admission, weight=alpha))
    trained = all(admission.values())
    if trained:
        cal_cache = ref.read(PREVIOUS / "calibration97_cache_completed.json")
        for suffix, key in (("tokens.npy", "tokens_SHA256"), ("metadata.npz", "metadata_SHA256")):
            assert ref.sha(PREVIOUS / ("calibration97_" + suffix)) == cal_cache[key]
        cal = ref.CachedTail(model, "calibration97")
        assert cal.meta["ids"].tolist() == split["calibration_ids"]
        write_json("training_started.json", dict(steps=147, weight=alpha, time_unix=time.time()))
        train_one(model, tail, cal, batches, alpha, config, base_state, initial_hash)
    assert ref.state_hash(model) == base_state
    assert all(ref.sha(p) == digest for p, digest in sources.items())
    write_json("completion.json", dict(status="TRAINED_ONE_ARM" if trained else "STOPPED_AFTER_PREFLIGHT",
        optimizer_steps=147 if trained else 0, calibration_forward=trained, development122=False, Test=False,
        elapsed_seconds=time.monotonic()-start, peak_GPU_bytes=torch.cuda.max_memory_allocated()))
    ref.emit(dict(complete=True, trained=trained))


if __name__ == "__main__":
    main()
