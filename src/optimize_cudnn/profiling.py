"""Collect operator shapes and CUDA kernel names from a separate training step."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
import re
import tempfile


_LAYER_PREFIX = "optimize_cudnn.layer/"
_STEP = "optimize_cudnn.profile_step"
_BACKWARD_SCOPE = 1  # PyTorch RecordScope::BACKWARD_FUNCTION
_ENGINE_SCOPE = "autograd::engine::evaluate_function:"


def _shape(tensor):
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "dtype": str(tensor.dtype),
    }


@contextmanager
def _layer_scopes(torch, model):
    handles = []
    active = defaultdict(list)
    layers = {}

    def register(module, name):
        label = _LAYER_PREFIX + name

        def enter(current, args, kwargs):
            scope = torch.profiler.record_function(label)
            scope.__enter__()
            active[name].append(scope)
            observable = [_shape(item) for item in args if isinstance(item, torch.Tensor)]
            observable.extend(
                {"keyword": key, **_shape(item)}
                for key, item in sorted(kwargs.items()) if isinstance(item, torch.Tensor)
            )
            layer = layers.setdefault(name, {
                "type": type(current).__name__,
                "parameters": {
                    key: list(value.shape)
                    for key, value in current.named_parameters(recurse=False)
                },
                "settings": {
                    attribute: getattr(current, attribute)
                    for attribute in (
                        "kernel_size", "stride", "padding", "padding_mode", "output_padding",
                        "dilation", "groups", "num_heads", "batch_first", "normalized_shape",
                    )
                    if isinstance(getattr(current, attribute, None), (int, str, list, tuple))
                },
                "input_signatures": [],
                "calls": 0,
            })
            layer["calls"] += 1
            if observable not in layer["input_signatures"]:
                layer["input_signatures"].append(observable)

        def exit_scope(current, args, output):
            if active[name]:
                active[name].pop().__exit__(None, None, None)

        handles.append(module.register_forward_pre_hook(enter, with_kwargs=True))
        handles.append(module.register_forward_hook(exit_scope, always_call=True))

    try:
        for name, module in model.named_modules():
            register(module, name or "<model>")
        yield layers
    finally:
        for handle in handles:
            handle.remove()
        for scopes in reversed(list(active.values())):
            while scopes:
                scopes.pop().__exit__(None, None, None)


def _ancestry(event):
    while event is not None:
        yield event
        event = event.cpu_parent


def _layer_name(ancestors):
    return next(
        (event.name[len(_LAYER_PREFIX):] for event in ancestors if event.name.startswith(_LAYER_PREFIX)),
        None,
    )


def _kernel_totals():
    return defaultdict(lambda: {"calls": 0, "device_us": 0.0})


def _add(totals, name, duration):
    totals[name]["calls"] += 1
    totals[name]["device_us"] += duration


def _rank(totals, limit):
    entries = sorted(totals.items(), key=lambda item: (-item[1]["device_us"], item[0]))
    return [{"name": key, **value} for key, value in entries[:limit]]


def _operator_summary(profiler):
    totals = defaultdict(lambda: {"calls": 0, "self_cpu_us": 0.0, "self_device_us": 0.0})
    for event in profiler.key_averages(group_by_input_shape=True):
        if not event.key.startswith("aten::"):
            continue
        key = (event.key, json.dumps(event.input_shapes))
        totals[key]["calls"] += event.count
        totals[key]["self_cpu_us"] += event.self_cpu_time_total
        totals[key]["self_device_us"] += event.self_device_time_total
    entries = sorted(
        totals.items(),
        key=lambda item: (-item[1]["self_device_us"], -item[1]["self_cpu_us"], item[0]),
    )
    return [
        {"operator": name, "input_shapes": json.loads(shapes), **value}
        for (name, shapes), value in entries[:40]
    ]


def _is_backward(event):
    # Autograd may launch gradient accumulation outside the nested backward
    # function, in its surrounding evaluate_function scope.
    return event.scope == _BACKWARD_SCOPE or event.name.startswith(_ENGINE_SCOPE)


def _summarize_kernels(torch, events):
    all_kernels = _kernel_totals()
    attached_kernels = _kernel_totals()
    cudnn_kernels = _kernel_totals()
    grouped_kernels = _kernel_totals()
    forward_layers = defaultdict(set)
    cpu_events = [event for event in events if event.device_type == torch.autograd.DeviceType.CPU]
    annotations = {_STEP}
    for event in cpu_events:
        if getattr(event, "is_user_annotation", False):
            annotations.add(event.name)
        if event.sequence_nr < 0 or _is_backward(event):
            continue
        name = _layer_name(_ancestry(event))
        if name is not None:
            forward_layers[event.sequence_nr, event.thread].add(name)

    def is_kernel(name):
        return (
            name not in annotations
            and not name.startswith(_LAYER_PREFIX)
            and not name.lower().startswith(("memcpy", "memset", "[memory]"))
        )

    for event in events:
        if event.device_type == torch.autograd.DeviceType.CUDA:
            # Kineto also emits GPU intervals spanning user annotations. Adding
            # those here would double-count kernels and rank scopes as kernels.
            if (not getattr(event, "is_user_annotation", False)
                    and getattr(event, "activity_type", None) != "gpu_user_annotation"
                    and is_kernel(event.name)):
                _add(all_kernels, event.name, event.time_range.elapsed_us())
            continue
        if not event.kernels or getattr(event, "is_legacy", False):
            # Legacy profiler entries carry operator time under the operator
            # name, with no kernel identity.
            continue
        ancestors = list(_ancestry(event))
        backward = next((node for node in ancestors if _is_backward(node)), None)
        layer = _layer_name(ancestors)
        if backward is not None:
            phase = "backward"
            matches = forward_layers.get((backward.sequence_nr, backward.fwd_thread), set())
            if len(matches) == 1:
                layer = next(iter(matches))
        else:
            phase = "forward" if layer is not None else "training_step"
        operator = next((node for node in ancestors if node.name.startswith("aten::")), event)
        from_cudnn = any(node.name.startswith("aten::") and "cudnn" in node.name for node in ancestors)
        inputs = json.dumps({
            "input_shapes": operator.input_shapes,
            "input_dtypes": getattr(operator, "input_dtypes", None),
            "input_strides": getattr(operator, "structured_input_strides", None),
        })
        for kernel in event.kernels:
            if not is_kernel(kernel.name):
                continue
            _add(attached_kernels, kernel.name, kernel.duration)
            cudnn = from_cudnn or "cudnn" in kernel.name.lower()
            if cudnn:
                _add(cudnn_kernels, kernel.name, kernel.duration)
            key = (layer or "", phase, operator.name, inputs, kernel.name, cudnn)
            _add(grouped_kernels, key, kernel.duration)

    # Keep every group: taking only the heaviest launches would bias sums per
    # operation and could silently drop a different tail for each runtime.
    per_operation = []
    rows = sorted(grouped_kernels.items(), key=lambda item: (-item[1]["device_us"], item[0]))
    for (layer, phase, operator, inputs, name, cudnn), value in rows:
        per_operation.append({
            "layer": layer or None,
            "phase": phase,
            "operator": operator,
            **json.loads(inputs),
            "name": name,
            "cudnn": cudnn,
            **value,
        })
    kernels = all_kernels or attached_kernels
    return {
        "cuda_kernel_visibility": bool(kernels),
        "cuda_kernel_calls": sum(row["calls"] for row in kernels.values()),
        "correlated_kernel_calls": sum(row["calls"] for row in per_operation),
        "layer_kernel_calls": sum(row["calls"] for row in per_operation if row["layer"]),
        "top_kernels": _rank(kernels, 40),
        "cudnn_kernels": _rank(cudnn_kernels, 40),
        "operation_kernels": per_operation,
        "operation_kernel_group_count": len(grouped_kernels),
    }


def _export_trace(profiler, trace_dir, label):
    directory = Path(trace_dir)
    directory.mkdir(parents=True, exist_ok=True)
    prefix = re.sub(r"[^a-zA-Z0-9_-]", "_", label)[:45]
    with tempfile.NamedTemporaryFile(
        prefix=f"{prefix}-", suffix=".json", dir=directory, delete=False,
    ) as output:
        path = Path(output.name)
    try:
        profiler.export_chrome_trace(str(path))
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return str(path.resolve())


def capture_profile(model, step, batch, device, trace_dir, label):
    import torch

    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with _layer_scopes(torch, model) as layers:
        with torch.profiler.profile(activities=activities, record_shapes=True) as profiler:
            with torch.profiler.record_function(_STEP):
                step(batch)
            if device.type == "cuda":
                torch.cuda.synchronize(device)

    result = {
        "status": "ok",
        "scope": "one training step after data transfer",
        "batch_size": batch[0].shape[0],
        "layers": layers,
        "operators": _operator_summary(profiler),
        **_summarize_kernels(torch, profiler.events()),
    }
    if trace_dir is not None:
        result["trace_path"] = _export_trace(profiler, trace_dir, label)
    return result
