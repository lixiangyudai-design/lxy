"""Compare opt-in SDPA with the original dense math attention, without weights.

CPU FP32: python reproduction/check_attention_backend.py
CUDA FP32, efficient kernel only: python reproduction/check_attention_backend.py --device cuda
Optional model-scale probe: --dim 768 --heads 12 --tokens 1030 --batch 1
No checkpoint/data downloads or model/dataset changes are made.
"""
import argparse
import contextlib
import copy
import importlib.util
import inspect
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch


def load_attention():
    path = Path(__file__).resolve().parents[1] / "nets/dinov2/layers/attention.py"
    spec = importlib.util.spec_from_file_location("ei_attention_backend_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def backend_flag(enabled):
    previous = os.environ.get("EI_USE_SDPA")
    try:
        if enabled:
            os.environ["EI_USE_SDPA"] = "1"
        else:
            os.environ.pop("EI_USE_SDPA", None)
        yield
    finally:
        if previous is None:
            os.environ.pop("EI_USE_SDPA", None)
        else:
            os.environ["EI_USE_SDPA"] = previous


def efficient_only(device):
    if device.type != "cuda":
        return contextlib.nullcontext()
    # Works with torch 2.3; disable cuDNN as well on versions exposing that flag.
    kwargs = dict(enable_flash=False, enable_math=False, enable_mem_efficient=True)
    if "enable_cudnn" in inspect.signature(torch.backends.cuda.sdp_kernel).parameters:
        kwargs["enable_cudnn"] = False
    return torch.backends.cuda.sdp_kernel(**kwargs)


def math_attention(module, x):
    """Unchanged upstream dense math, independent of the environment flag."""
    batch, tokens, channels = x.shape
    qkv = module.qkv(x).reshape(
        batch, tokens, 3, module.num_heads, channels // module.num_heads
    ).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0] * module.scale, qkv[1], qkv[2]
    attention = (q @ k.transpose(-2, -1)).softmax(dim=-1)
    attention = module.attn_drop(attention)
    out = (attention @ v).transpose(1, 2).reshape(batch, tokens, channels)
    return module.proj_drop(module.proj(out))


def set_seed(seed, device):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def compare_case(attention, args, device, name, training, attn_drop, proj_drop, sdpa):
    set_seed(73, device)
    reference = attention.MemEffAttention(
        args.dim, num_heads=args.heads, qkv_bias=True, proj_bias=True,
        attn_drop=attn_drop, proj_drop=proj_drop,
    ).to(device=device, dtype=torch.float32)
    reference.train(training)
    candidate = copy.deepcopy(reference)
    x = torch.randn(args.batch, args.tokens, args.dim, device=device, requires_grad=True)
    xc = x.detach().clone().requires_grad_(True)
    cotangent = torch.randn_like(x)

    set_seed(101, device)
    expected = math_attention(reference, x)
    expected.backward(cotangent)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    set_seed(101, device)
    # If opt-in SDPA accidentally delegates to xformers this test must fail.
    with backend_flag(sdpa), patch.object(attention, "XFORMERS_AVAILABLE", sdpa), patch.object(
        attention, "memory_efficient_attention",
        side_effect=AssertionError("The SDPA path must take priority over xformers"), create=True,
    ):
        with efficient_only(device) if sdpa else contextlib.nullcontext():
            actual = candidate(xc)
            actual.backward(cotangent)

    torch.testing.assert_close(actual, expected, atol=args.atol, rtol=args.rtol)
    torch.testing.assert_close(xc.grad, x.grad, atol=args.atol, rtol=args.rtol)
    deltas = {"output": float((actual.detach() - expected.detach()).abs().max()),
              "input_gradient": float((xc.grad - x.grad).abs().max())}
    candidate_params = dict(candidate.named_parameters())
    for param_name, param in reference.named_parameters():
        other = candidate_params[param_name]
        if param.grad is None or other.grad is None:
            raise AssertionError(f"Missing gradient for {param_name}")
        torch.testing.assert_close(other.grad, param.grad, atol=args.atol, rtol=args.rtol)
        deltas[param_name + ".gradient"] = float((other.grad - param.grad).abs().max())
    result = {"name": name, "pass": True, "sdpa": sdpa,
              "max_absolute_differences": deltas}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    return result


def check_dropout_and_bias(attention, args, device):
    module = attention.MemEffAttention(args.dim, args.heads, attn_drop=0.25).to(device)
    x = torch.randn(1, args.tokens, args.dim, device=device, requires_grad=True)
    original_sdpa = attention.F.scaled_dot_product_attention
    calls = []

    def record(*positional, **kwargs):
        calls.append({"dropout_p": kwargs["dropout_p"], "scale": kwargs["scale"]})
        return original_sdpa(*positional, **kwargs)

    with backend_flag(True), patch.object(attention.F, "scaled_dot_product_attention", record):
        for training in (True, False):
            module.train(training)
            with efficient_only(device):
                out = module(x)
                out.sum().backward()
            if not torch.isfinite(out).all() or not torch.isfinite(x.grad).all():
                raise AssertionError("Nonfinite values in dropout forward/backward")
            module.zero_grad(set_to_none=True)
            x.grad = None
        try:
            module(x, attn_bias=object())
        except AssertionError as exc:
            bias_error = str(exc)
        else:
            raise AssertionError("Unsupported nested attention bias was not rejected")
    assert [call["dropout_p"] for call in calls] == [0.25, 0.0]
    assert all(call["scale"] == module.scale for call in calls)
    return {"pass": True, "training_and_eval_calls": calls,
            "nested_bias_error": bias_error,
            "note": "Nonzero attention-dropout masks differ by kernel; only deterministic cases compare elementwise."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=31)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--atol", type=float)
    parser.add_argument("--rtol", type=float)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but this PyTorch runtime has no usable CUDA device")
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if min(args.batch, args.tokens, args.dim, args.heads) <= 0 or args.dim % args.heads:
        parser.error("Positive dimensions and dim divisible by heads are required")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    args.atol = args.atol if args.atol is not None else (2e-5 if device.type == "cuda" else 2e-6)
    args.rtol = args.rtol if args.rtol is not None else (2e-4 if device.type == "cuda" else 2e-5)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    attention = load_attention()
    results = [
        compare_case(attention, args, device, "flag_off_original_math", True, 0.0, 0.0, False),
        compare_case(attention, args, device, "sdpa_training", True, 0.0, 0.0, True),
        compare_case(attention, args, device, "sdpa_training_projection_dropout", True, 0.0, 0.2, True),
        compare_case(attention, args, device, "sdpa_eval_disables_dropout", False, 0.35, 0.2, True),
    ]
    report = {"pass": True, "torch": torch.__version__, "device": str(device),
              "dtype": "float32", "shape": [args.batch, args.tokens, args.dim],
              "heads": args.heads, "atol": args.atol, "rtol": args.rtol,
              "cuda_sdpa_backend": "efficient_only; math/flash/cuDNN disabled" if device.type == "cuda" else None,
              "comparisons": results,
              "dropout_and_bias": check_dropout_and_bias(attention, args, device)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
