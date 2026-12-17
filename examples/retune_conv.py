"""Re-test engine IDs observed across runtimes for one ordinary 2D convolution.

Use trusted local reports. This example builds fresh descriptors from shapes,
never loads executable plan payloads. The tuning API itself is graph-agnostic.
"""
import argparse
import json
from pathlib import Path

import torch

from optimize_cudnn.frontend import autotune_plan, observed_configs, prepare_plan
from optimize_cudnn.profiles import write_json


def build(row, device):
    import cudnn

    description = row["graph"]
    op, = description["nodes"]
    mode = description["finalizeMode"]
    types = {"CUDNN_DATA_HALF": torch.float16, "CUDNN_DATA_FLOAT": torch.float32}
    names = {t["name"]: t for t in description["tensors"]}
    x, w, y = [names[op.get(name, op.get("d" + name))] for name in "XWY"]
    dtype = types[x["dataType"]]
    if (op["mode"] != "CUDNN_CROSS_CORRELATION" or op["mathPrec"] != "CUDNN_DATA_FLOAT"
            or (op["alpha"], op["beta"]) != (1, 0) or x["dim"][1] != w["dim"][1]):
        raise ValueError("This example supports ungrouped cross-correlation and FP32 accumulation")

    def tensor(desc):
        if len(desc["dim"]) != 4 or types[desc["dataType"]] != dtype:
            raise ValueError("Expected 4D tensors with a common dtype")
        value = torch.empty(desc["dim"], device=device, dtype=dtype)
        if list(value.stride()) != desc["stride"]:
            value = value.contiguous(memory_format=torch.channels_last)
        if list(value.stride()) != desc["stride"]:
            raise ValueError("Expected contiguous or channels-last storage")
        return value.normal_(0, 0.05)

    image, weight, grad = map(tensor, (x, w, y))
    attrs = dict(stride=op["stride"], dilation=op["dilation"], padding=op["pad"])
    graph = cudnn.pygraph(io_data_type=dtype, intermediate_data_type=torch.float32, compute_data_type=torch.float32)
    if mode == "CONV_FORWARD":
        left, right, out = image, weight, grad
        call = graph.conv_fprop
        ref = torch.nn.functional.conv2d(image, weight, **attrs)
    elif mode == "CONV_BWD_DATA":
        left, right, out = grad, weight, image
        call = graph.conv_dgrad
        ref = torch.nn.grad.conv2d_input(image.shape, weight, grad, **attrs)
    elif mode == "CONV_BWD_FILTER":
        left, right, out = image, grad, weight
        call = graph.conv_wgrad
        ref = torch.nn.grad.conv2d_weight(image, weight.shape, grad, **attrs)
    else:
        raise ValueError(f"Unexpected convolution direction {mode}")
    a, b = graph.tensor_like(left), graph.tensor_like(right)
    result = call(a, b, **attrs)
    result.set_output(True).set_dim(list(out.shape)).set_stride(list(out.stride()))
    return graph, {a: left, b: right, result: out}, {result: ref}


def retune(comparison, row, device, workspace_mib):
    signature = row["signature"]
    configs = observed_configs(comparison, signature)
    cap = workspace_mib * 2**20
    graph, pack, refs = build(row, device)
    fp16 = next(iter(refs.values())).dtype == torch.float16
    tol = dict(atol=2e-3, rtol=1e-2) if fp16 else dict(atol=1e-4, rtol=1e-3)
    recipe, trials = autotune_plan(
        graph, pack, refs, signature=signature, engine_configs=configs,
        max_workspace_bytes=cap, **tol,
    )
    if recipe is None:
        raise RuntimeError("No supported configuration reproduced the reference")
    graph, pack, refs = build(row, device)
    with prepare_plan(graph, pack, recipe, signature=signature, max_workspace_bytes=cap) as execute:
        execute(pack)
        for key, ref in refs.items():
            torch.testing.assert_close(pack[key], ref, **tol)
    return dict(recipe=recipe.to_dict(), candidates=trials, observed=configs, replay_verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--group", type=int, default=0)
    parser.add_argument("--graph", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workspace-mib", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    comparison = json.loads(args.report.read_text())["comparisons"][args.group]
    row = comparison["kernel_analysis"]["execution_plans"][args.graph]
    with torch.cuda.device(args.device), torch.no_grad():
        torch.cuda.set_per_process_memory_fraction(0.85, args.device)
        torch.cuda.manual_seed(1729)
        result = retune(comparison, row, args.device, args.workspace_mib)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
