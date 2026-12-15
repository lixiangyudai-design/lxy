"""Source/interface audit only: synthetic CPU tensors; no EI models or data."""
import ast
import datetime
import hashlib
import importlib.util
import json
import math
import pathlib
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent
torch.set_num_threads(2)
torch.manual_seed(20261021)
result = {"time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
          "scope": "CPU synthetic interface audit only; no datasets, weights, training, or EI efficacy test"}


def load_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


syntax = []
for folder in ROOT.iterdir():
    if folder.is_dir():
        for path in folder.rglob("*.py"):
            try:
                ast.parse(path.read_text(encoding="utf-8-sig"))
            except SyntaxError as exc:
                syntax.append({"path": str(path.relative_to(ROOT)), "line": exc.lineno,
                               "error": exc.msg})
result["downloaded_python_syntax_errors"] = syntax

demo = load_file(ROOT / "DeMo/modeling/moe/AttnMOE.py", "demo_audit")
cfg = SimpleNamespace(MODEL=SimpleNamespace(HDM=True, ATM=True))
fusion = demo.GeneralFusion(64, 7, 1, dropout=0, cfg=cfg)
patch = [torch.randn(2, 4, 64) for _ in range(3)]
cls = [torch.randn(2, 64) for _ in range(3)]
out, reg = fusion(*patch, *cls)
out.square().mean().backward()
demo_result = {"original_three_modal_dim64_output": list(out.shape),
               "finite": bool(torch.isfinite(out).all()),
               "parameters_dim64": sum(p.numel() for p in fusion.parameters()),
               "returned_regularization": reg}
try:
    fusion(*[x[:1] for x in patch], *[x[:1] for x in cls])
    demo_result["batch1_training"] = "passed"
except Exception as exc:
    demo_result["batch1_training"] = str(exc)
large = demo.GeneralFusion(768, 7, 12, dropout=0, cfg=cfg)
demo_result["original_three_modal_dim768_head12_parameters_excluding_classifier"] = sum(p.numel() for p in large.parameters())
del large
result["DeMo"] = demo_result

fuml = load_file(ROOT / "FUML/2025-ICML-FUML/model.py", "fuml_audit")
model = fuml.net(2, 1, [[64], [64]], 4).eval()
a, b = torch.rand(3, 4), torch.rand(3, 4)
d0 = model.get_ConflictDegree(a, a) + model.get_ConflictDegree(a, b)
d1 = model.get_ConflictDegree(b, a) + model.get_ConflictDegree(b, b)
cred, combined, uncertainty = model([torch.randn(3, 64), torch.randn(3, 64)], test=True)
zero = model.MembershipCollectors[0].get_norm_outputs(torch.zeros(3, 4))
result["FUML"] = {"two_view_conflict_max_asymmetry": float((d0-d1).abs().max()),
                  "normal_random_forward_finite": bool(torch.isfinite(combined).all()),
                  "combined_shape": list(combined.shape),
                  "exact_zero_unnormalized_output_finite": bool(torch.isfinite(zero).all()),
                  "normalization_epsilon_in_source": False}

ds = load_file(ROOT / "ECoLaF/src/Dempster_Shafer_utils.py", "ecolaf_audit")
mass = torch.randn(3, 5, 2, 1, 1, requires_grad=True).softmax(dim=1)
discount = ds.Discounting_layer(4, 2)
discounted, conflicts, coefs = discount(mass, True, True)
prob = ds.DSmP(1e-5)(ds.Dempster_layer()(discounted))
prob[:, 0].sum().backward()
result["ECoLaF"] = {"input_shape": list(mass.shape), "output_shape": list(prob.shape),
                    "finite": bool(torch.isfinite(prob).all()),
                    "probability_sum_max_error": float((prob.sum(dim=1)-1).abs().max().detach()),
                    "two_view_discount_max_asymmetry": float((coefs[:, 0]-coefs[:, 1]).abs().max().detach()),
                    "fusion_core_trainable_parameters": sum(p.numel() for p in discount.parameters())}

path = ROOT / "CoRiM/src/models/latefusion_fw.py"
tree = ast.parse(path.read_text(encoding="utf-8"))
selected = [node for node in tree.body if isinstance(node, ast.FunctionDef)
            or isinstance(node, ast.ClassDef) and node.name == "FWWeightOptimizer"]
namespace = {"torch": torch, "nn": nn, "F": F, "math": math}
exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
fw = namespace["FWWeightOptimizer"]()
z = [torch.randn(12, 4), torch.randn(12, 4)]
temps = [nn.Parameter(torch.ones(1)), nn.Parameter(torch.ones(1))]
weights = fw(z, temps, 1., .1, .1, .2)
shifted = [z[0]+50, z[1]]
weights_shifted = fw(shifted, temps, 1., .1, .1, .2)
w0 = fw(z, temps, 1., .1, .1, 0.)
w0_shift = fw(shifted, temps, 1., .1, .1, 0.)
learn_z = [item.clone().requires_grad_() for item in z]
fused = sum(weights[:, i:i+1] * item for i, item in enumerate(learn_z))
F.cross_entropy(fused, torch.arange(12) % 4).backward()
corim = {"weight_shape": list(weights.shape), "minimum_weight": float(weights.min()),
         "weight_sum_max_error": float((weights.sum(1)-1).abs().max()),
         "fusion_core_parameters": sum(p.numel() for p in fw.parameters()),
         "max_weight_change_logit_constant50_energy_on": float((weights-weights_shifted).abs().max()),
         "max_weight_change_logit_constant50_energy_off": float((w0-w0_shift).abs().max()),
         "temperature_gradient_from_fused_ce": [p.grad is not None for p in temps]}
try:
    with torch.inference_mode():
        fw(z, [1., 1.], 1., .1, .1, .2)
    corim["torch_inference_mode"] = "passed"
except Exception as exc:
    corim["torch_inference_mode"] = type(exc).__name__ + ": " + str(exc)
result["CoRiM"] = corim

for name in ["CoRiM"]:
    folder = ROOT/name
    metadata = json.loads((folder/"source_metadata.json").read_text(encoding="utf-8"))
    commit = metadata.get("commit_sha", metadata.get("commit"))
    manifest = []
    for p in folder.rglob("*"):
        if p.is_file() and p.name not in ["source_metadata.json", "download_manifest.json"] and "__pycache__" not in p.parts:
            rel = p.relative_to(folder).as_posix()
            data = p.read_bytes()
            manifest.append({"path": rel, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                             "url": f"https://raw.githubusercontent.com/{metadata['repository']}/{commit}/{rel}"})
    (folder/"download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

(ROOT/"cpu_interface_audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(result, indent=2, ensure_ascii=False))
