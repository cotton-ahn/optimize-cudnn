"""Schedule each workload's policies and seeds on one device, one fresh worker per measurement."""

from __future__ import annotations

from argparse import Namespace
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, replace
from functools import lru_cache
import hashlib
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Lock

from .benchmark import BenchmarkConfig
from .profiles import write_json
from .runtime import get_stack, stack_key
from .workloads import DEFAULT_BATCH_SIZES, DEFAULT_SHAPES, build_workload, validate_shape


def _groups(args):
    names = list(dict.fromkeys(args.model or DEFAULT_SHAPES))
    if (args.shape or args.plugin) and len(names) != 1:
        raise ValueError("--shape and --plugin each require exactly one --model")
    if args.seed < 0 or args.seed + args.trials > 2**32:
        raise ValueError("The seed and trial offsets must fit in an unsigned 32-bit integer")
    for model in names:
        shapes = args.shape or DEFAULT_SHAPES.get(model)
        batches = args.batch_size or DEFAULT_BATCH_SIZES.get(model)
        if not shapes or not batches:
            raise ValueError(f"Custom workload {model!r} requires --shape and --batch-size")
        policies = ["cudnn-benchmark"]
        if model in {"unet", "resnet18", "mobilenet_v3_small"}:
            policies.append("channels-last")
        if model in {"vit_tiny", "gpt_small"}:
            policies += ["sdpa-math", "sdpa-efficient", "sdpa-cudnn"]
        policies = list(dict.fromkeys(["default", *(args.policy or policies)]))
        for shape, batch in itertools.product(dict.fromkeys(shapes), dict.fromkeys(batches)):
            if model in DEFAULT_SHAPES and not args.plugin:
                validate_shape(model, shape)
            yield model, shape, batch, policies


def _devices(values):
    import torch

    devices = []
    for value in values:
        device = torch.device(value)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device() if torch.cuda.is_available() else 0)
        if device.type not in {"cpu", "cuda"}:
            raise ValueError("Benchmark devices must be CPU or CUDA")
        devices.append("cpu" if device.type == "cpu" else str(device))
    if len(set(devices)) != len(devices):
        raise ValueError("--devices must be unique")
    return devices


def _tool_signature():
    digest = hashlib.sha256(sys.version.encode())
    for name in (
        "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE",
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF",
    ):
        digest.update(f"{name}:{os.environ.get(name)}\0".encode())
    root = Path(__file__).parent
    for source in sorted([*root.rglob("*.py"), *root.glob("*.cpp")]):
        digest.update(str(source.relative_to(root)).encode())
        digest.update(source.read_bytes())
    for name in ("torchvision", "numpy", "Pillow"):
        try:
            digest.update(f"{name}:{importlib.metadata.version(name)}".encode())
        except importlib.metadata.PackageNotFoundError:
            continue
    return digest.hexdigest()


def _current_workload(model, shape, data_dir, cache_dir, seed, train_limit, eval_limit):
    # Only invoked for an otherwise reusable result. Check the same dataset
    # fingerprints as bench, including subset indices, with downloads disabled.
    # Built-in models and their splits are independent of the loader batch size.
    workload = build_workload(
        model, shape, 1, data_dir, seed, train_limit=train_limit, eval_limit=eval_limit,
        cache_dir=cache_dir,
    )
    return workload.dataset, workload.model_fingerprint, workload.complete_dataset


def _read(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _reusable(path, config, stack, tool, current):
    # External factories can depend on arbitrary code and data outside the
    # checkout. Only built-ins have an inspectable preprocessing contract.
    if config.plugin or config.model not in DEFAULT_SHAPES:
        return False
    previous = _read(path)
    if previous.get("status") != "ok" or previous.get("config") != config.record():
        return False
    try:
        if not previous["suite"]["isolated_trial"] or previous["suite"]["returncode"] != 0:
            return False
        if previous["suite"]["tool_sha256"] != tool or stack_key(previous["stack"]) != stack:
            return False
        trial, = previous["trial_results"]
        if trial["seed"] != config.seed or len(trial["epochs"]) != config.epochs or not trial["metrics"]:
            return False
        if config.profile:
            profile = previous["profile"]
            if profile["status"] != "ok" or (config.trace_dir and not Path(profile["trace_path"]).is_file()):
                return False
        seed = config.seed if config.train_limit or config.eval_limit else 0
        return current(
            config.model, config.shape, config.data_dir, config.cache_dir,
            seed, config.train_limit, config.eval_limit,
        ) == (previous["dataset"], previous["model_fingerprint"], previous["complete_dataset"])
    except (OSError, ValueError, RuntimeError, AttributeError, KeyError, TypeError):
        return False


def _measure(command, config, output, tool):
    # Never accept an old output file after a worker aborts or fails to start.
    code = None
    try:
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".trial-") as staging:
            path = Path(staging, "result.tmp")
            code = subprocess.run([*command, "--output", str(path)], check=False).returncode
            record = _read(path)
        if record.get("config") != config.record() or record.get("status") not in ("ok", "oom", "skipped", "error"):
            raise RuntimeError(f"Benchmark worker exited with code {code} without a matching result")
        if code and record["status"] != "error":
            raise RuntimeError(f"Benchmark worker exited with code {code}")
    except (OSError, RuntimeError) as exc:
        record = {"status": "error", "error": str(exc), "config": config.record()}
    record["suite"] = {"tool_sha256": tool, "isolated_trial": True, "returncode": code}
    write_json(output, record)
    profile_error = None
    if record["status"] == "ok" and config.profile:
        profile = record.get("profile") or {}
        if profile.get("status") != "ok":
            profile_error = profile.get("error") or profile.get("status") or "missing"
    return record["status"], profile_error


def run_suite(args, child_args):
    """Return the measured paths, outcome counts and any failed worker or profiler results."""
    groups = list(_groups(args))
    if any(policy.startswith("heuristic-") for *_, policies in groups for policy in policies):
        args.engine_trace = True
    devices = _devices(args.devices)[:len(groups)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tool = _tool_signature()
    # Model construction temporarily changes the process RNG. Keep resume
    # checks serial and share their small identity tuples across devices.
    cache = lru_cache(maxsize=None)(_current_workload)
    lock = Lock()

    def current(*key):
        with lock:
            return cache(*key)

    common = {f.name: getattr(args, f.name) for f in fields(BenchmarkConfig) if hasattr(args, f.name)}
    options = {}
    for seed in range(args.seed, args.seed + args.trials):
        options[seed] = child_args(Namespace(**{**vars(args), "trials": 1, "seed": seed}))

    def worker(device, cases):
        stack = stack_key(get_stack(device))
        results = []
        for model, shape, batch, policies in cases:
            shape_arg = "x".join(map(str, shape))
            safe_model = "".join(c if c.isalnum() or c in "-_" else "-" for c in model)[:70]
            for seed, extra in options.items():
                # Alternate the first policy to reduce bias from GPU warmup.
                order = reversed(policies) if (seed - args.seed) % 2 else policies
                for policy in order:
                    config = BenchmarkConfig(**{
                        **common, "model": model, "shape": shape, "batch_size": batch, "device": device,
                        "policy": policy, "trials": 1, "seed": seed,
                    })
                    config.validate()
                    key = json.dumps([config.record(), stack], sort_keys=True)
                    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
                    stem = f"{safe_model}-{shape_arg}-b{batch}-{policy}-s{seed}-{digest}"
                    output = args.output_dir / f"{stem}.json"
                    command = [
                        sys.executable, "-m", "optimize_cudnn", "bench", "--model", model,
                        "--shape", shape_arg, "--batch-size", str(batch), "--device", device,
                        "--policy", policy, *extra,
                    ]
                    if args.trace_dir:
                        config = replace(config, trace_dir=args.trace_dir / stem)
                        command.extend(["--trace-dir", str(config.trace_dir)])
                    reused = args.resume and _reusable(output, config, stack, tool, current)
                    status, profile_error = ("ok", None) if reused else _measure(command, config, output, tool)
                    results.append((str(output), status, reused, profile_error))
        return results

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        jobs = [
            pool.submit(worker, device, groups[index::len(devices)])
            for index, device in enumerate(devices)
        ]
        results = [result for job in jobs for result in job.result()]
    return {
        "files": [path for path, _, _, _ in results],
        "statuses": dict(Counter(status for _, status, _, _ in results)),
        "resumed": sum(reused for _, _, reused, _ in results),
        "failures": [{"file": path, "status": status} for path, status, _, _ in results if status != "ok"],
        "profile_failures": [{"file": path, "error": error} for path, _, _, error in results if error],
    }
