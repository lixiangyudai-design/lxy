"""Frozen EI forward on the known 97 records, extracting existing pre-INT heads."""
import copy
import json
from pathlib import Path
import sys
import time

H = Path(__file__).resolve().parent
PREVIOUS = H.parent / "ei_fcanet_short_comparison_20261118"
sys.path.insert(0, str(PREVIOUS))
import run as baseline

import numpy as np
import torch
from data import build_dataloader
from nets import build_model


def main():
    start = time.monotonic()
    baseline.seed()
    cfg = baseline.config("EI", baseline.read(baseline.S / "runtime_verified.json"))
    tp = copy.deepcopy(cfg["training_params"])
    tp["num_workers"] = 0
    receipt = baseline.read(baseline.S / "calibration_export_completed.json")
    cache = baseline.S / "calibration97_outputs.npz"
    checkpoint = baseline.checkpoint("EI")
    split_path = baseline.S / "split_execution.json"
    split = baseline.read(split_path)
    protocol = baseline.read(PREVIOUS / "protocol_locked.json")
    sources = {
        str(cache): receipt["outputs_SHA256"][cache.name],
        str(checkpoint): receipt["checkpoint_SHA256"],
        str(split_path): protocol["source_split_SHA256"],
        str(baseline.ROOT / "nets/ei_fusion.py"):
            baseline.read(baseline.S / "execution_lock.json")["source_SHA256"]["nets/ei_fusion.py"],
    }
    assert all(baseline.sha(path) == digest for path, digest in sources.items())
    with np.load(cache, allow_pickle=False) as f:
        native = {key: f[key] for key in ("ids", "labels", "single", "mean")}
    assert native["ids"].tolist() == split["calibration_ids"]
    assert not set(native["ids"]) & set(split["upstream_ids"] + split["development_ids"] + split["quarantine_ids"])
    loader = build_dataloader(cfg["paths"], tp, cfg["augmentation_params"], "calibration97",
                              str(baseline.S / "mapping.json"), False)
    assert len(loader.dataset) == 97
    assert [record for record, label in loader.dataset.lst] == split["calibration_ids"]
    model = build_model(tp["net"], tp, False, "mmc", 0).model
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.cuda().eval().requires_grad_(False)
    state_before = baseline.state_hash(model)
    assert state_before == receipt["source_state_SHA256"]
    scores = {key: [] for key in ("CFP_first", "OCT_first", "CFP_second_single", "OCT_second_single")}
    offset = 0
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for ids, xs, y in loader:
            end = offset + len(ids)
            assert list(ids) == native["ids"][offset:end].tolist() and y.tolist() == native["labels"][offset:end].tolist()
            xb = {key: value.float().contiguous().cuda() for key, value in xs.items()}
            assert xb[1].shape[1] == 1
            fused, first, second, weights = model(xb)
            baseline.bitwise(fused, native["single"][offset:end], "native original EI single")
            for key, value in (("CFP_first", first[0]), ("OCT_first", first[1]),
                               ("CFP_second_single", second[0]), ("OCT_second_single", second[1])):
                assert tuple(value.shape) == (len(ids), 4)
                assert torch.isfinite(value).all()
                scores[key].append(value.float().cpu().numpy())
            offset = end
    assert offset == 97
    assert baseline.state_hash(model) == state_before
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert all(baseline.sha(path) == digest for path, digest in sources.items())
    output = H / "first_stage_calibration97.npz"
    with output.open("xb") as f:
        np.savez_compressed(f, ids=native["ids"], labels=native["labels"], **{k: np.concatenate(v) for k, v in scores.items()})
    with (H / "completion.json").open("x", encoding="utf-8") as f:
        json.dump(dict(N=97, source_inputs_SHA256=sources, checkpoint_state=state_before, original_single_bitwise=True,
            optimizer_steps=0, development122=False, Test=False, seconds=time.monotonic()-start,
            peak_GPU_bytes=torch.cuda.max_memory_allocated(), output_SHA256=baseline.sha(output)), f, indent=2)
    baseline.emit(dict(status="COMPLETE_NO_TRAINING", N=97))


if __name__ == "__main__":
    main()
