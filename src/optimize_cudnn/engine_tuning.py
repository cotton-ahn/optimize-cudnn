"""Offline timing and numerical checks for captured cuDNN convolution graphs."""
from __future__ import annotations

import hashlib
import json
import math

from .frontend import _modules, autotune_plan, prepare_plan


_CONV = {
    "CONV_FORWARD": ("X", "W", "Y"),
    "CONV_BWD_DATA": ("dX", "W", "dY"),
    "CONV_BWD_FILTER": ("X", "dW", "dY"),
}


def _config(engine):
    if not isinstance(engine, dict):
        raise ValueError("Expected an engine descriptor")
    index = engine["engineId"]
    raw = engine.get("knobChoices")
    if raw is None:
        raw = {}
    if type(index) is not int or index < 0 or not isinstance(raw, dict):
        raise ValueError("Invalid engine ID or knobs")
    knobs = {}
    for key, value in raw.items():
        if not isinstance(key, str) or type(value) is not int:
            raise ValueError("Expected named integer knob choices")
        name = key.removeprefix("CUDNN_KNOB_TYPE_")
        if not name or name in knobs:
            raise ValueError("Missing or duplicate knob name")
        knobs[name] = value
    return index, knobs


def _describe(graph):
    """Validate the dimensions before allocating scratch buffers on the GPU."""
    mode = graph["finalizeMode"]
    op, = graph["nodes"]
    if (mode not in _CONV or op["mode"] != "CUDNN_CROSS_CORRELATION"
            or op["mathPrec"] != "CUDNN_DATA_FLOAT" or (op["alpha"], op["beta"]) != (1, 0)):
        raise ValueError("Expected one unscaled FP32 accumulation cross-correlation")
    names = {t["name"]: t for t in graph["tensors"]}
    x, w, y = (names[op[key]] for key in _CONV[mode])
    if len(names) != 3 or len({x["name"], w["name"], y["name"]}) != 3:
        raise ValueError("Expected three distinct convolution tensors")
    if x["dataType"] not in ("CUDNN_DATA_HALF", "CUDNN_DATA_FLOAT"):
        raise ValueError("Expected FP16 or FP32 tensors")
    for desc in (x, w, y):
        if (desc["dataType"] != x["dataType"] or desc.get("isVirtual") or desc.get("isByValue")
                or desc.get("vectCount", 1) != 1
                or desc.get("reordering", "CUDNN_TENSOR_REORDERING_NONE") != "CUDNN_TENSOR_REORDERING_NONE"):
            raise ValueError("Unsupported tensor type or packing")
        for key in ("dim", "stride"):
            if len(desc[key]) != 4 or any(type(n) is not int or n < 1 for n in desc[key]):
                raise ValueError("Invalid 4D tensor dimensions or strides")
        # Accept dense permutations, including noncanonical strides on singleton axes.
        expected_stride = 1
        for stride, dim in sorted(zip(desc["stride"], desc["dim"])):
            if dim > 1 and stride != expected_stride:
                raise ValueError("Expected dense non-overlapping tensor layout")
            expected_stride *= dim

    attrs = dict(stride=op["stride"], dilation=op["dilation"], padding=op["pad"])
    for key, pair in attrs.items():
        if len(pair) != 2 or any(type(n) is not int or n < (0 if key == "padding" else 1) for n in pair):
            raise ValueError("Invalid 2D convolution parameters")
    groups, remainder = divmod(x["dim"][1], w["dim"][1])
    if not groups or remainder or w["dim"][0] % groups:
        raise ValueError("Invalid convolution groups")
    shape = [x["dim"][0], w["dim"][0]]
    for size, filt, pad, dil, step in zip(x["dim"][2:], w["dim"][2:], op["pad"], op["dilation"], op["stride"]):
        shape.append((size + 2 * pad - dil * (filt - 1) - 1) // step + 1)
    if shape != y["dim"]:
        raise ValueError("Inconsistent convolution output dimensions")
    return mode, (x, w, y), attrs, groups


def _build(torch, cudnn, spec, device, generator):
    mode, tensors, attrs, groups = spec
    dtype = torch.float16 if tensors[0]["dataType"] == "CUDNN_DATA_HALF" else torch.float32
    image, weight, grad = (
        torch.empty_strided(t["dim"], t["stride"], dtype=dtype, device=device).normal_(0, .05, generator=generator)
        for t in tensors
    )
    graph = cudnn.pygraph(io_data_type=dtype, intermediate_data_type=torch.float32, compute_data_type=torch.float32)
    # cuDNN infers the group count from the input and filter channel dimensions.
    if mode == "CONV_FORWARD":
        call, a, b, out = graph.conv_fprop, image, weight, grad
        ref = torch.nn.functional.conv2d(image, weight, groups=groups, **attrs)
    elif mode == "CONV_BWD_DATA":
        call, a, b, out = graph.conv_dgrad, grad, weight, image
        ref = torch.nn.grad.conv2d_input(image.shape, weight, grad, groups=groups, **attrs)
    else:
        call, a, b, out = graph.conv_wgrad, image, grad, weight
        ref = torch.nn.grad.conv2d_weight(image, weight.shape, grad, groups=groups, **attrs)
    left, right = graph.tensor_like(a), graph.tensor_like(b)
    result = call(left, right, **attrs)
    result.set_output(True).set_dim(list(out.shape)).set_stride(list(out.stride()))
    return graph, {left: a, right: b, result: out}, {result: ref}


def _assess(report, baseline, recipe, min_speedup):
    # Compare against the same engine AND knob values as the captured default.
    # Explicit configs precede heuristic suggestions, which may repeat them.
    default = next((trial for trial in report["candidates"] if trial.get("source") == "explicit"
                    and (trial.get("engine_id"), trial.get("knobs")) == baseline), None)
    if default is None or default["status"] != "ok":
        return "baseline_unavailable"
    time = report["baseline_ms"] = default["median_ms"]
    if not math.isfinite(time) or time <= 0:
        return "invalid_timing"
    if recipe is None:
        return "no_valid_candidate"
    if (recipe.engine_id, recipe.knobs) == baseline:
        report["speedup"] = 1.0
        return "baseline_fastest"
    if not math.isfinite(recipe.median_ms) or recipe.median_ms <= 0:
        return "invalid_timing"
    ratio = report["speedup"] = time / recipe.median_ms
    if ratio <= 1 or ratio < min_speedup:
        return "insufficient_speedup"
    return None


def tune_graph(
    row: dict, proposals: list[dict], device: str, *, max_workspace_bytes=64 * 1024**2,
    max_candidates=32, repeats=16, min_speedup=1.0, explore_limit=0, explicit_only=False,
) -> dict:
    """Time a captured default against observed and local alternatives.

    All proposals are untrusted performance hints. No foreign plan is loaded.
    The winning plan must rebuild locally and match a fresh PyTorch reference.
    """
    if (min(max_workspace_bytes, explore_limit) < 0 or min(repeats, max_candidates) < 1
            or not math.isfinite(min_speedup) or min_speedup < 1):
        raise ValueError("Invalid workspace, candidate count, repetition count or speedup")
    signature, graph, baseline = row["signature"], row["graph"], row["engine"]
    report = dict(signature=signature, graph=graph, baseline=baseline, recipe=None, baseline_ms=None,
                  speedup=None, candidates=[], status="unsupported")
    if hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest() != signature:
        return dict(report, status="signature_mismatch")
    try:
        spec = _describe(graph)
        configs = [_config(baseline)]
        for engine in proposals:
            config = _config(engine)
            if config not in configs:
                configs.append(config)
    except (ValueError, TypeError, KeyError) as exc:
        return dict(report, detail=str(exc))
    torch, cudnn = _modules()
    tol = (dict(atol=2e-3, rtol=1e-2) if spec[1][0]["dataType"] == "CUDNN_DATA_HALF"
           else dict(atol=1e-4, rtol=1e-3))
    try:
        with torch.cuda.device(device), torch.no_grad():
            generator = torch.Generator(device=device).manual_seed(1729)
            recipe, report["candidates"] = autotune_plan(
                *_build(torch, cudnn, spec, device, generator), signature=signature,
                max_workspace_bytes=max_workspace_bytes, engine_configs=configs, max_candidates=max_candidates,
                repeats=repeats, explore_limit=explore_limit, explicit_only=explicit_only, **tol,
            )
            reason = _assess(report, configs[0], recipe, min_speedup)
            if reason:
                return dict(report, status=reason)
            report["status"] = "replay_failed"
            fresh, pack, refs = _build(torch, cudnn, spec, device, generator)
            with prepare_plan(fresh, pack, recipe, signature=signature,
                              max_workspace_bytes=max_workspace_bytes) as execute:
                for key in refs:
                    pack[key].fill_(float("nan"))
                execute(pack)
                for key, ref in refs.items():
                    torch.testing.assert_close(pack[key], ref, **tol)
            return dict(report, status="selected", recipe=recipe.to_dict())
    except torch.cuda.OutOfMemoryError as exc:
        return dict(report, status="out_of_memory", detail=str(exc))
    except (RuntimeError, ValueError, NotImplementedError, KeyError, AssertionError,
            cudnn.cudnnGraphNotSupportedError) as exc:
        return dict(report, detail=str(exc))
