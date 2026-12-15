"""Verify actual EI token provenance and archive one non-Test feature batch."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

from audit_scope import CHAIN, EARLY, HERE, HELPER, ROOT, audit_records, hashes, protected_paths, read, save

sys.path[:0] = [str(ROOT), str(CHAIN), str(HELPER.parent)]
from run_chain import checkpoint, config, seed, state_hash
from data import build_dataloader
from data.dataset import read_rgb_image
from nets import build_model
import integration_helpers as helper
import torch

PATCHES = 1024
WIDTH = 768
PREFIX = 5


@contextmanager
def inspect_tokens(model):
    primary = model.second_backbones["1"].backbone
    auxiliary = model.first_backbones["1"]
    assert primary.num_register_tokens == auxiliary.backbone.num_register_tokens == 4
    snapshots = []
    values = {}

    def prim_hook(_model, _args, out):
        assert out.shape[1:] == (1030, WIDTH)
        values["primary"] = out[:, PREFIX:PREFIX + PATCHES].detach().clone()

    def aux_hook(_model, _args, out):
        logits, tokens = out
        assert logits.shape[-1] == 4 and tokens.shape[1:] == (1029, WIDTH)
        values["auxiliary"] = tokens[:, PREFIX:].detach().clone()

    handles = [primary.norm.register_forward_hook(prim_hook), auxiliary.register_forward_hook(aux_hook)]
    original = helper.frozen_forward

    def record(*args, **kwargs):
        values.clear()
        result = original(*args, **kwargs)
        assert set(values) == {"primary", "auxiliary"}
        if kwargs.get("pooled") is None:
            snapshots.append(values.copy())
        return result

    try:
        with patch.object(helper, "frozen_forward", record):
            yield snapshots
    finally:
        for h in handles:
            h.remove()


def aligned_bags(model, loader, ids, x, device):
    with helper.controlled_readout(model) as ctx, inspect_tokens(model) as captured:
        direct, pooled, octave, cls, prompts = helper.collect_bags(model, loader, ids, x, ctx)
    assert len(captured) == max(map(len, octave))
    aux = model.first_backbones["1"]
    # First slot already ran the auxiliary encoder in EI's ordinary forward.
    bags = [[captured[0]["auxiliary"][i]] for i in range(len(ids))]
    paths = [sorted(r.split(",")[1].split()) for r in ids]
    assert all(torch.equal(view["auxiliary"], captured[0]["auxiliary"]) for view in captured)
    elapsed_ms = 0.0
    use_cuda = device == "cuda"
    if use_cuda:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
    for slot in range(1, len(captured)):
        active = [i for i, images in enumerate(paths) if slot < len(images)]
        views = np.stack([loader.dataset.aug_img(
            read_rgb_image(Path(loader.dataset.img_root) / paths[i][slot]), 1) for i in active])
        views = torch.from_numpy(views).float().contiguous().to(device)
        before = time.perf_counter()
        if use_cuda:
            start.record()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            features = aux.forward_features(views)
        if use_cuda:
            end.record()
            end.synchronize()
            elapsed_ms += start.elapsed_time(end)
        else:
            elapsed_ms += (time.perf_counter() - before) * 1000
        assert features.shape == (len(active), 1029, WIDTH)
        for j, i in enumerate(active):
            bags[i].append(features[j, PREFIX:].detach().clone())
    for i, bag in enumerate(bags):
        assert len(bag) == len(octave[i]) == len(paths[i])
        assert all(x.shape == (PATCHES, WIDTH) and torch.isfinite(x).all() for x in bag)
    prim = captured[0]["primary"]
    anch = captured[0]["auxiliary"]
    source_delta = float((prim.float() - anch.float()).abs().max().item())
    assert source_delta > 0
    patches = torch.zeros((len(ids), len(captured), PATCHES, WIDTH), device=x[1].device, dtype=anch.dtype)
    valid = torch.zeros(patches.shape[:2], device=x[1].device, dtype=torch.bool)
    for i, bag in enumerate(bags):
        patches[i, :len(bag)] = torch.stack(bag)
        valid[i, :len(bag)] = True
    return direct, pooled, cls["0"], patches, valid, elapsed_ms, source_delta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-image-root", type=Path)
    args = parser.parse_args()
    cpu = args.cpu_image_root is not None
    device = "cpu" if cpu else "cuda"
    evidence = CHAIN / "verified_download" if cpu else CHAIN
    start = time.monotonic()
    out = HERE / ("runtime_cpu" if cpu else "runtime_audit")
    out.mkdir()
    paths = protected_paths(local=cpu)
    before = hashes(paths)
    cfg = config("EI", read(evidence / "runtime_verified.json"))
    cp = checkpoint("EI")
    if cpu:
        cfg["paths"].update(collection_root=str(CHAIN / "collections"),
                            image_root=str(args.cpu_image_root))
        params = cfg["training_params"]
        foundation = ROOT / "weights/dinov2_vitb14_reg4_pretrain.pth"
        os.environ["DINOV2_B_CKPT"] = str(foundation)
        params["dinov2_b_ckpt"] = str(foundation)
        params["model_params"].update(
            pretrained_configs=[str(CHAIN / f"configs/{m}.json") for m in ("CFP", "OCT")],
            pretrained_ckpts=[str(evidence / f"checkpoints/{m}") for m in ("CFP", "OCT")],
        )
        cp = evidence / "checkpoints/EI/runs_0/best_model.pkl"
    save(out / "data_audit.json", audit_records(Path(cfg["paths"]["image_root"])))
    tp = cfg["training_params"]
    tp["num_workers"] = 0
    loader = build_dataloader(cfg["paths"], tp, cfg["augmentation_params"], "calibration97",
                              str(CHAIN / "mapping.json"), False)
    seed()
    if not cpu:
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = build_model(tp["net"], tp, False, "mmc", 0).model
    model.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True), strict=True)
    model.to(device).eval().requires_grad_(False)
    baseline_hash = state_hash(model)
    assert baseline_hash == read(evidence / "stages/EI/completed.json")["final_state_SHA256"]
    with np.load(evidence / "calibration97_outputs.npz", allow_pickle=False) as file:
        expected = dict(file)
    with np.load(EARLY / "first_stage_calibration97.npz", allow_pickle=False) as file:
        early = dict(file)
    assert np.array_equal(expected["ids"], early["ids"]) and np.array_equal(expected["labels"], early["labels"])
    assert [r for r, _ in loader.dataset.lst] == expected["ids"].tolist()
    timing, total = [], 0
    example = None
    if not cpu:
        torch.cuda.reset_peak_memory_stats()
    selected_cpu = [int(np.flatnonzero(expected["counts"] == 1)[0]),
                    int(np.flatnonzero(expected["counts"] > 1)[0])]
    iterable = loader
    if cpu:
        subset = torch.utils.data.Subset(loader.dataset, selected_cpu)
        iterable = torch.utils.data.DataLoader(subset, batch_size=2)
    with torch.inference_mode():
        for ids, data, labels in iterable:
            selected = selected_cpu if cpu else slice(total, total + len(ids))
            x = {k: v.float().contiguous().to(device) for k, v in data.items()}
            assert x[1].shape[1:] == (1, 3, 448, 448)
            if example is None:
                # The first fixed batch measures both sources. The remaining
                # batches verify B0 with the same native path and precision.
                direct, pooled, q, patches, valid, aux_ms, delta = aligned_bags(model, loader, ids, x, device)
                example = dict(ids=np.asarray(ids), labels=labels.numpy(),
                               cfp=q.float().cpu().numpy(), patches=patches.float().cpu().numpy(),
                               valid=valid.cpu().numpy(), first=direct[1][1].float().cpu().numpy(),
                               cfp_logits=pooled[2][0].float().cpu().numpy(),
                               oct_logits=pooled[2][1].float().cpu().numpy(),
                               route=pooled[3].float().cpu().numpy(), fusion=pooled[0].float().cpu().numpy())
                timing.append(dict(batch=len(ids), K=valid.sum(1).cpu().tolist(),
                                   primary_aux_max_abs=delta, extra_aux_encoder_ms=aux_ms))
            else:
                with helper.controlled_readout(model) as ctx:
                    direct, pooled, _, _, _ = helper.collect_bags(model, loader, ids, x, ctx)
            assert list(ids) == expected["ids"][selected].tolist()
            assert labels.tolist() == expected["labels"][selected].tolist()
            actual = (direct[0], pooled[0], direct[1][1], pooled[2][0], pooled[2][1], pooled[3])
            if cpu:
                with helper.controlled_readout(model) as ctx:
                    native, base, _, _, _ = helper.collect_bags(model, loader, ids, x, ctx)
                original = (native[0], base[0], native[1][1], base[2][0], base[2][1], base[3])
                assert all(torch.equal(a,b) for a,b in zip(actual, original))
            else:
                for value, reference in ((direct[0], expected["single"]), (pooled[0], expected["mean"]),
                                     (direct[1][1], early["OCT_first"]), (pooled[2][0], expected["CFP"]),
                                     (pooled[2][1], expected["OCT_mean"]), (pooled[3], expected["route"])):
                    assert np.array_equal(value.float().cpu().numpy(), reference[selected])
            total += len(ids)
            if total % 32 == 0 or total == 97:
                print("B0 verified", total, flush=True)
    assert total == (2 if cpu else 97) and state_hash(model) == baseline_hash
    assert hashes(paths) == before
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert example is not None
    assert len(set(timing[0]["K"])) >= 2
    with (out / "real_batch.npz").open("xb") as file:
        np.savez_compressed(file, **example)
    save(out / "completion.json", dict(status="SOURCE_RUNTIME_CPU_PASS" if cpu else "SOURCE_RUNTIME_PASS",
                                      baseline_records=total, same_runtime_fields_bitwise=True,
                                      historical_cuda_fields_bitwise=not cpu, original_state=baseline_hash,
                                      changed_original_files=[], protected=before, optimizer_steps=0,
                                      original_gradients_none=True, Test=False, shapes={
                                          k: list(v.shape) for k,v in example.items()},
                                      original_dtypes={"cfp": str(q.dtype), "patches": str(patches.dtype),
                                          "route": str(pooled[3].dtype), "fusion": str(pooled[0].dtype),
                                          "oct_logits": str(pooled[2][1].dtype), "cfp_logits": str(pooled[2][0].dtype),
                                          "first": str(direct[1][1].dtype)},
                                      source_batch=timing[0], device="cpu" if cpu else torch.cuda.get_device_name(), torch=torch.__version__,
                                      peak_gpu_bytes=None if cpu else torch.cuda.max_memory_allocated(),
                                      seconds=time.monotonic()-start))


if __name__ == "__main__":
    main()
