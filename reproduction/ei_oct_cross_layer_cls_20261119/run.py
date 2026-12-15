"""Extract matched OCT readouts without changing the frozen EI forward."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

os.environ.setdefault("EI_USE_SDPA", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHAIN = HERE.parent / "ei_correction_calibration_protocol_20261118"
OLD = HERE.parent / "ei_pre_int_oct_holdout122_20261118"
HELPERS = HERE.parent / "ei_dsmil_patch_interface_20261108"
sys.path[:0] = [str(ROOT), str(HELPERS), str(CHAIN)]

import numpy as np
import torch
from torch.nn import functional as F

from data import build_dataloader
from nets import build_model
import integration_helpers as helpers
from run_chain import state_hash
from compare import probabilities, screen

FIELDS = ("native_single", "EI_mean", "OCT_first", "OCT_second_mean", "CFP_second", "route")


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)


def score_fields(direct, pooled):
    return dict(zip(FIELDS, (direct[0], pooled[0], direct[1][1], pooled[2][1],
                             pooled[2][0], pooled[3])))


@contextmanager
def capture_cross_layer(model):
    backbone = model.second_backbones["1"].backbone
    assert len(backbone.blocks) == 12 and model.proj_dim == 768
    collected, tokens, handles = [], {}, []
    original = helpers.frozen_forward

    def hook(index):
        def record(_module, _inputs, output):
            assert output.ndim == 3 and output.shape[-1] == 768 and index not in tokens
            tokens[index] = output[:, 0].detach().clone()
        return record

    def observe(*args, **kwargs):
        tokens.clear()
        result = original(*args, **kwargs)
        assert sorted(tokens) == [8, 9, 10]
        if kwargs.get("pooled") is None:
            norm = backbone.norm
            layers = [F.layer_norm(tokens[i].float(), norm.normalized_shape, norm.weight.float(),
                                   norm.bias.float(), norm.eps) for i in sorted(tokens)]
            collected.append(torch.stack(layers).mean(0))
        return result

    try:
        for i in (8, 9, 10):
            handles.append(backbone.blocks[i].register_forward_hook(hook(i)))
        with patch.object(helpers, "frozen_forward", observe):
            yield collected
    finally:
        for handle in handles:
            handle.remove()


def compute_batch(model, loader, ids, x, check):
    if check:
        with helpers.controlled_readout(model) as ctx:
            native, native_pooled, native_bags, _, _ = helpers.collect_bags(model, loader, ids, x, ctx)
    with helpers.controlled_readout(model) as ctx, capture_cross_layer(model) as layers:
        direct, pooled, bags, _, _ = helpers.collect_bags(model, loader, ids, x, ctx)
    scores = score_fields(direct, pooled)
    if check:
        assert all(torch.equal(val, scores[key])
                   for key, val in score_fields(native, native_pooled).items())
        assert all(torch.equal(left, right) for left, right in zip(native_bags, bags))
    assert len(layers) == max(map(len, bags))
    assert all(len(bag) == len(rid.split(",")[1].split()) for rid, bag in zip(ids, bags))
    merged = torch.stack([torch.stack([layer[i] for layer in layers[:len(bag)]]).mean(0)
                          for i, bag in enumerate(bags)])
    final = torch.stack([bag.mean(0) for bag in bags])
    assert final.shape == merged.shape == (len(ids), 768)
    assert not torch.equal(final.float(), merged)
    return {**scores, "final_cls": final, "cross_cls": merged,
            "counts": torch.tensor([len(bag) for bag in bags])}


def export(model, loader, allowed, device, one_batch=False):
    rows = {"ids": [], "labels": []}
    with torch.inference_mode():
        for batch, (ids, data, labels) in enumerate(loader):
            start = len(rows["ids"])
            assert list(ids) == allowed[start:start + len(ids)]
            data = {k: tensor.float().contiguous().to(device) for k, tensor in data.items()}
            assert data[1].shape[1] == 1
            with patch.object(helpers.torch, "autocast", cpu_autocast) if device == "cpu" else context_null():
                results = compute_batch(model, loader, ids, data, check=batch == 0)
            rows["ids"].extend(ids)
            rows["labels"].extend(labels.tolist())
            for field, value in results.items():
                assert torch.isfinite(value).all()
                rows.setdefault(field, []).extend(value.cpu().numpy() if field == "counts"
                                                   else value.float().cpu().numpy())
            if one_batch:
                break
            if len(rows["ids"]) % 32 == 0:
                print(f"{len(rows['ids'])}/{len(allowed)}", flush=True)
    assert one_batch or rows["ids"] == allowed
    return {key: np.asarray(value) for key, value in rows.items()}


from contextlib import nullcontext as context_null


def cpu_autocast(*_args, **_kwargs):
    return context_null()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu-probe", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    out = args.out
    out.mkdir()
    started = time.monotonic()
    torch.manual_seed(0)
    torch.set_num_threads(5)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = "cpu" if args.cpu_probe else "cuda"
    if device == "cuda":
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    protocol = read(HERE / "protocol.json")
    lock = read(CHAIN / "execution_lock.json")
    evidence = CHAIN / "verified_download"
    if not (evidence / "checkpoints").is_dir():
        evidence = CHAIN
    split_file = CHAIN / "split_execution.json"
    scores_file = OLD / "fixed_holdout122_scores.npz"
    checkpoint = evidence / "checkpoints/EI/runs_0/best_model.pkl"
    foundation = ROOT / "weights/dinov2_vitb14_reg4_pretrain.pth"
    sources = {split_file: protocol["split_SHA256"], scores_file: protocol["historical_122_SHA256"],
               checkpoint: protocol["original_checkpoint_SHA256"],
               foundation: read(CHAIN / "protocol_locked.json")["foundation_SHA256"],
               HELPERS / "integration_helpers.py": "2b21f49fa0670651bbb3819921ce2e1a0123b6010cb2ab0a8f4f1ccff68daeae"}
    sources.update({ROOT / relative: digest for relative, digest in lock["source_SHA256"].items()})
    for branch in ("CFP", "OCT"):
        receipt = read(evidence / f"stages/{branch}/completed.json")
        sources[evidence / f"checkpoints/{branch}/runs_0/best_model.pkl"] = receipt["checkpoint_SHA256"]
    assert all(sha(path) == digest for path, digest in sources.items())
    for file in ("configs/CFP.json", "configs/OCT.json", "configs/EI.json", "mapping.json",
                 "collections/upstream_unique/anno.txt", "collections/development122/anno.txt"):
        assert sha(CHAIN / file) == lock["payload_SHA256"][file]
    os.environ["DINOV2_B_CKPT"] = str(foundation)
    cfg = read(CHAIN / "configs/EI.json")
    tp = cfg["training_params"]
    tp["dinov2_b_ckpt"] = str(foundation)
    tp["model_params"]["pretrained_configs"] = [str(CHAIN / f"configs/{name}.json") for name in ("CFP", "OCT")]
    tp["model_params"]["pretrained_ckpts"] = [str(evidence / f"checkpoints/{name}") for name in ("CFP", "OCT")]
    tp.update(num_workers=0, batch_size=1 if args.cpu_probe else args.batch_size)
    cfg["paths"].update(image_root=str(args.image_root.resolve()), collection_root=str(CHAIN / "collections"))
    split = read(split_file)
    fit_ids, held_ids = split["upstream_ids"], split["development_ids"]
    assert len(set(fit_ids)) == 390 and len(set(held_ids)) == 122 and not set(fit_ids) & set(held_ids)
    assert not (set(fit_ids) | set(held_ids)) & set(split["calibration_ids"] + split["quarantine_ids"])

    def loader(name, allowed):
        obj = build_dataloader(cfg["paths"], tp, cfg["augmentation_params"], name,
                               str(CHAIN / "mapping.json"), False)
        assert [row[0] for row in obj.dataset.lst] == allowed
        return obj

    model = build_model(tp["net"], tp, False, "mmc", 0).model
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"), strict=True)
    state = state_hash(model)
    stage = read(evidence / "stages/EI/completed.json")
    assert state == stage["final_state_SHA256"] and stage["unique_seen"] == 390
    model.to(device).eval().requires_grad_(False)
    print(f"Frozen checkpoint verified; mode={device}", flush=True)
    held = export(model, loader("development122", held_ids), held_ids, device, args.cpu_probe)
    base = probabilities(held)
    assert np.array_equal(base, probabilities(held, np.zeros_like(base)))
    precheck = dict(device=device, torch=torch.__version__, captured_records=len(base),
                    hook_on_off_bitwise=True, zero_head_bitwise=True, checkpoint_state_SHA256=state,
                    feature_shapes={k: list(held[k].shape) for k in ("final_cls", "cross_cls")},
                    feature_difference_max=float(np.max(np.abs(held["final_cls"] - held["cross_cls"]))))
    if not args.cpu_probe:
        with np.load(scores_file, allow_pickle=False) as file:
            historical = dict(file)
        assert all(np.array_equal(held[k], historical[k]) for k in ("ids", "labels", "counts"))
        changed = base.argmax(1) != probabilities(historical).argmax(1)
        precheck["archived_predictions_changed"] = int(changed.sum())
        precheck["cross_runtime_max_abs"] = {
            key: float(np.max(np.abs(held[key] - historical[key]))) for key in FIELDS
        }
    save(out / "precheck.json", precheck)
    print(precheck, flush=True)
    if not args.cpu_probe:
        if changed.any():
            raise RuntimeError("The local baseline changes previously archived predicted classes")
        fit = export(model, loader("upstream_unique", fit_ids), fit_ids, device)
    assert state_hash(model) == state
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert not any(m.training for m in model.modules())
    assert sha(checkpoint) == protocol["original_checkpoint_SHA256"]
    if not args.cpu_probe:
        for name, data in (("fit390", fit), ("held122", held)):
            with (out / f"{name}.npz").open("xb") as file:
                np.savez_compressed(file, **data)
        screen(fit, held, out)
    save(out / "completion.json", dict(status="CPU_PROBE" if args.cpu_probe else "COMPLETE",
                                        seconds=time.monotonic() - started, frozen_state_unchanged=True,
                                        Test=False, EI_updates=0))


if __name__ == "__main__":
    main()
