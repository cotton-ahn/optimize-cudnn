"""Capture actual PyTorch convolution plans on synthetic FP16 training shapes.

Run each policy in a fresh process. The first backward pass warms PyTorch's
plan cache. The second records only plans actually executed for that shape.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from optimize_cudnn import native
from optimize_cudnn.profiles import write_json
from optimize_cudnn.survey_capture import _evidence


def _capture(torch, device, name, size, batch, classes):
    from optimize_cudnn._workload_models import build_model

    model = build_model(name, (size, size), classes).to(device).train()
    images = torch.randn(batch, 3, size, size, device=device)
    target_shape = (batch, size, size) if name == "unet" else (batch,)
    targets = torch.randint(classes, target_shape, device=device)

    def step():
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = torch.nn.functional.cross_entropy(model(images), targets)
        loss.backward()
        torch.cuda.synchronize(device)

    start = perf_counter()
    step()
    warmup = perf_counter() - start
    with native.capture() as plans:
        step()
    if not plans:
        raise RuntimeError(f"No native PyTorch plans captured for {name}")
    return plans, dict(model=name, shape=[size, size], batch_size=batch, num_classes=classes,
                       warmup_seconds=warmup, plan_count=len(plans))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=["default", "search"], required=True)
    parser.add_argument("--expected-build", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--max-vram-fraction", type=float, default=.85)
    args = parser.parse_args()
    if not 0 < args.max_vram_fraction <= 1:
        parser.error("--max-vram-fraction must be in (0, 1]")

    # native.load preloads the selected overlay after enabling call tracing.
    native.load()
    import torch

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("Select an available CUDA device")
    search = args.policy == "search"
    with torch.cuda.device(device):
        torch.backends.cudnn.benchmark = search
        torch.manual_seed(args.seed)
        torch.cuda.set_per_process_memory_fraction(args.max_vram_fraction, device)
        stack, before = _evidence(str(device), args.expected_build)
        if stack["settings"]["cudnn_benchmark"] != search:
            raise RuntimeError("Unexpected PyTorch benchmark setting")
        plans, workloads = [], []
        with native.legacy_capture(stack["cudnn"]):
            for spec in (("mobilenet_v3_small", 32, 128, 100), ("unet", 96, 32, 2)):
                captured, info = _capture(torch, device, *spec)
                plans.extend(captured)
                workloads.append(info)
        final, after = _evidence(str(device), args.expected_build)
        if final != stack:
            raise RuntimeError("Runtime identity changed during native capture")

    report = dict(schema_version=1, stack=stack, plans=plans, policy=args.policy, before=before, after=after,
                  config=dict(device=str(device), seed=args.seed, precision="fp16", synthetic=True,
                              max_vram_fraction=args.max_vram_fraction, workloads=workloads))
    write_json(args.output, report)
    print(json.dumps(dict(output=str(args.output), policy=args.policy, build=stack["cudnn_build"],
                          plan_count=len(plans), workloads=workloads)))


if __name__ == "__main__":
    main()
