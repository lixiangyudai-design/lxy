"""Shared lineage and cached input helpers for the module-two short trial."""
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent / "ei_module2_oct_patch_retrieval_20261119"
sys.path.insert(0, str(STAGE))
from audit_scope import CHAIN, EARLY, HELPER, ROOT, audit_records, hashes, protected_paths, read, save, sha
from runtime_probe import aligned_bags, build_model, checkpoint, config, seed, state_hash
from data import build_dataloader
from module2 import OCTPatchRetrieval, frozen_cfp_readout

OUT = HERE / "results"
STORE = HERE / "cache_store"
CONFIG = HERE / "模块二_训练配置.yaml"
FP32_FIELDS = ("cfp", "route", "fusion")
BF16_FIELDS = ("cfp_logits", "oct_logits", "first")


def locked_config():
    with CONFIG.open(encoding="utf-8") as file:
        c = yaml.safe_load(file)
    assert c["optimizer"]["name"] == "AdamW" and c["optimizer"]["weight_decay"] == 0
    assert c["steps_per_arm"] == 49 and c["arms"] == ["B0", "B1", "B2"]
    assert c["objective"] == "existing_stage2_CFP_cross_entropy"
    assert c["objective_weight"] == 1 and c["formal_Test"] == "not_used"
    assert c["full_training_approved"] is False
    return c


def load_frozen():
    seed()
    source = read(STAGE / "runtime_audit/completion.json")
    interface = read(STAGE / "interface_audit/completion.json")
    assert source["historical_cuda_fields_bitwise"] and interface["status"] == "INTERFACE_GRADIENT_PASS"
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    c = config("EI", read(CHAIN / "runtime_verified.json"))
    p = c["training_params"]
    p["num_workers"] = 0
    assert p["batch_size"] == locked_config()["batch_size"]
    assert p["loss_func"] == "ce" and p["second_single_loss_weight"] == locked_config()["objective_weight"]
    paths = protected_paths(local=False)
    paths.update({STAGE / name: sha(STAGE / name) for name in ("module2.py", "runtime_probe.py", "interface_probe.py")})
    before = hashes(paths)
    for key, digest in source["protected"].items():
        assert before[key] == digest
    model = build_model(p["net"], p, False, "mmc", 0).model
    model.load_state_dict(torch.load(checkpoint("EI"), weights_only=True, map_location="cpu"), strict=True)
    model.cuda().eval().requires_grad_(False)
    assert state_hash(model) == source["original_state"]
    return c, model, paths, before, source["original_state"]


def loader(cfg, collection):
    return build_dataloader(cfg["paths"], cfg["training_params"], cfg["augmentation_params"], collection,
                            str(CHAIN / "mapping.json"), False)


def assert_frozen(model, paths, before, state):
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert not any(m.training for m in model.modules())
    assert state_hash(model) == state and hashes(paths) == before


def reading(direct, pooled):
    return dict(first=direct[1][1], cfp_logits=pooled[2][0], oct_logits=pooled[2][1],
                route=pooled[3], fusion=pooled[0])


class Cache:
    def __init__(self, part):
        self.records = read(OUT / f"records_{part}.json")
        self.features = np.load(STORE / f"{part}_patches.npy", mmap_mode="r", allow_pickle=False)
        with np.load(STORE / f"{part}_base.npz", allow_pickle=False) as file:
            self.base = dict(file)
        assert self.base["ids"].tolist() == [row["id"] for row in self.records]
        assert self.base["labels"].tolist() == [row["label"] for row in self.records]
        assert self.features.dtype == np.float32
        assert self.features.shape == (sum(len(r["oct"]) for r in self.records), 1024, 768)

    def batch(self, indices):
        n = len(indices)
        width = max(len(self.records[i]["oct"]) for i in indices)
        patches = np.zeros((n, width, 1024, 768), dtype=np.float32)
        valid = np.zeros((n, width), dtype=np.bool_)
        for j, i in enumerate(indices):
            row = self.records[i]
            start, count = row["start"], len(row["oct"])
            patches[j,:count] = self.features[start:start+count]
            valid[j,:count] = True
        batch = dict(patches=torch.from_numpy(patches).cuda(), valid=torch.from_numpy(valid).cuda(),
                     labels=torch.from_numpy(self.base["labels"][indices]).cuda())
        for k in FP32_FIELDS + BF16_FIELDS:
            batch[k] = torch.from_numpy(self.base[k][indices]).cuda()
            if k in BF16_FIELDS:
                batch[k] = batch[k].bfloat16()
        return batch


def score(unit, head, b, arm):
    return frozen_cfp_readout(unit, head, b["cfp"], b["patches"], b["valid"],
                              native_cfp_logits=b["cfp_logits"], native_oct_logits=b["oct_logits"],
                              native_route=b["route"], native_ei_logits=b["fusion"],
                              first_oct_logits=b["first"], enable_module2=arm != "B0",
                              mode="mean" if arm == "B1" else "attention")


def optimizer(unit, cfg):
    o = cfg["optimizer"]
    return torch.optim.AdamW((p for p in unit.parameters() if p.requires_grad),
                             lr=o["lr"], betas=tuple(o["betas"]),
                             eps=o["eps"], weight_decay=o["weight_decay"])


def new_unit(cfg):
    torch.manual_seed(cfg["seed"])
    result = OCTPatchRetrieval().cuda()
    assert result.gamma.item() == 1 and not result.output.weight.count_nonzero()
    return result
