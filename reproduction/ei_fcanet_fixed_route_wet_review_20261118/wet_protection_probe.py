"""Training-cache probe for preserving wet-vs-PCV margins with fixed EI routing."""
import json
from pathlib import Path
import sys
import time


def protect_direction(descent, protected_gradient):
    """Project onto the half-space where the protected loss does not increase."""
    derivative = descent @ protected_gradient
    if float(derivative) <= 0:
        return descent, False
    return descent - derivative * protected_gradient / (protected_gradient @ protected_gradient), True


def main():
    H = Path(__file__).resolve().parent
    previous = H.parent / "ei_fcanet_short_comparison_20261118"
    sys.path.insert(0, str(previous))
    import run as base
    import numpy as np
    import torch
    import torch.nn.functional as F
    from nets import build_model

    start = time.monotonic()
    base.seed()
    protocol = base.read(previous / "protocol_locked.json")
    cache = base.read(previous / "fit390_cache_completed.json")
    checks = base.read(previous / "freeze_checks.json")["MULTISPECTRAL"]
    terminal = previous / "MULTISPECTRAL/gate_step0147.pt"
    split_path = base.S / "split_execution.json"
    files = {
        previous / "fit390_tokens.npy": cache["tokens_SHA256"],
        previous / "fit390_metadata.npz": cache["metadata_SHA256"],
        terminal: checks["checkpoint_SHA256"],
        split_path: protocol["source_split_SHA256"],
        base.checkpoint("EI"): protocol["source_checkpoint_SHA256"],
    }
    assert all(base.sha(path) == digest for path, digest in files.items())
    config = base.config("EI", base.read(base.S / "runtime_verified.json"))["training_params"]
    model = build_model(config["net"], config, False, "mmc", 0).model
    model.load_state_dict(torch.load(base.checkpoint("EI"), map_location="cpu", weights_only=True), strict=True)
    model.cuda().eval().requires_grad_(False)
    state = base.state_hash(model)
    assert state == protocol["source_state_SHA256"]
    tail = base.CachedTail(model, "fit390")
    split = base.read(split_path)
    labels = tail.meta["labels"]
    assert len(labels) == 390 and tail.meta["ids"].tolist() == split["upstream_ids"]
    assert not set(tail.meta["ids"]) & set(split["calibration_ids"] + split["development_ids"] + split["quarantine_ids"])
    counts = np.bincount(labels, minlength=4)
    gate = base.OCTFrequencyGate("top16").cuda().eval()
    params = tuple(gate.parameters())
    dim = sum(p.numel() for p in params)
    audit = []
    for name, expected in (("step0000", checks["gate_initial_SHA256"]), ("step0147", checks["gate_terminal_state_SHA256"])):
        if name == "step0147":
            gate.load_state_dict(torch.load(terminal, map_location="cpu", weights_only=True), strict=True)
        assert base.state_hash(gate) == expected
        loss_grads = {k: torch.zeros(dim, device="cuda", dtype=torch.float64) for k in ("oct_ce", "wet_loss")}
        case_gradients = {2: [], 3: []}
        measured_margins = {2: [], 3: []}
        for offset in range(0, len(labels), 8):
            indices = np.arange(offset, min(offset + 8, len(labels)))
            y = torch.from_numpy(labels[indices]).cuda()
            out = tail.forward(gate, indices)
            cfp = torch.from_numpy(tail.meta["CFP"][indices].copy()).cuda()
            native_route = torch.from_numpy(tail.meta["route"][indices].copy()).cuda()
            logits = (torch.stack([cfp.to(out["OCT"].dtype), out["OCT"]], 1) * native_route.unsqueeze(-1)).sum(1)
            if name == "step0000":
                base.bitwise(logits, tail.meta["mean"][indices], "fixed original route parity")
            margin = logits[:, 2].float() - logits[:, 3].float()
            weight = torch.from_numpy((1. / (4 * counts[labels[indices]])).astype(np.float64)).cuda()
            losses = [("oct_ce", (F.cross_entropy(out["OCT"].float(), y, reduction="none") * weight).sum()),
                      ("wet_loss", F.softplus(margin[y == 3]).sum() / int(counts[3]))]
            observations = [(int(label), margin[i]) for i, label in enumerate(labels[indices]) if label in (2, 3)]
            targets = losses + observations
            for index, (key, scalar) in enumerate(targets):
                g = torch.autograd.grad(scalar, params, retain_graph=index + 1 < len(targets))
                flat = torch.cat([v.detach().reshape(-1).double() for v in g])
                if key in loss_grads:
                    loss_grads[key] += flat
                else:
                    case_gradients[key].append(flat)
                    measured_margins[key].append(float(scalar.detach()))
        before = -loss_grads["oct_ce"]
        protected = loss_grads["wet_loss"]
        assert float(before.norm()) > 0 and float(protected.norm()) > 0
        after, activated = protect_direction(before, protected)
        norms = [float(x.norm()) for x in (before, after)]
        summaries = {}
        for kind, vector in (("OCT_CE", before), ("projected", after)):
            scale = float(vector.norm())
            unit = vector / scale if scale else vector
            scores = {}
            for label, name_label in ((2, "PCV"), (3, "wet")):
                jac = torch.stack(case_gradients[label])
                changes = (jac @ unit).tolist()
                signed = changes if label == 2 else [-x for x in changes]
                scores[name_label] = dict(n=len(signed), improved=sum(x > 0 for x in signed), worsened=sum(x < 0 for x in signed),
                    mean_true_class_margin_change=float(np.mean(signed)),
                    median_true_class_margin_change=float(np.median(signed)),
                    mean_at_current_state=float(np.mean(measured_margins[label])))
            summaries[kind] = dict(per_unit_margin=scores, CE_directional_derivative=float(loss_grads["oct_ce"] @ unit),
                wet_loss_directional_derivative=float(protected @ unit))
        assert base.state_hash(gate) == expected
        assert all(p.grad is None for p in list(model.parameters()) + list(params))
        audit.append(dict(state=name, protection_triggered=activated, direction_norms=norms, summaries=summaries))
        base.emit(audit[-1])
    assert base.state_hash(model) == state
    assert all(base.sha(path) == digest for path, digest in files.items())
    with (H / "wet_protection_probe.json").open("x", encoding="utf-8") as f:
        json.dump(dict(status="COMPLETE", states=audit, fit_records=390, optimizer_steps=0,
            calibration97=False, development122=False, Test=False, elapsed_seconds=time.monotonic()-start,
            input_SHA256={str(path): digest for path, digest in files.items()}), f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
