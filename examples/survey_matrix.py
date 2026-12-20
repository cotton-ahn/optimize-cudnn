"""Run isolated cuDNN surveys from a trusted local environment manifest.

Example runtimes.json in the repository root

    {"9.10.2.21": {"python": ".venv/bin/python"},
     "9.29.0.40": {"python": ".venv/bin/python", "overlay": ".matrix/latest"}}

    python examples/survey_matrix.py --runtimes runtimes.json --inputs mobile.json unet.json \\
        --output-dir runs/history --devices 0 1 --stages captures default search --resume

Paths in the manifest are relative to its directory. An optional overlay is
the extracted wheel root containing nvidia/cudnn/lib and wheel metadata.
Device indices are relative to CUDA_VISIBLE_DEVICES when set. By default only
captures run on device 0. The optional default and search stages run the
fixed synthetic shapes in survey_native.py, independent of --inputs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def _unique(pairs):
    entries = dict(pairs)
    if len(entries) != len(pairs):
        raise ValueError("Duplicate runtime build or option")
    return entries


def _runtimes(path, *, only=None):
    entries = json.loads(path.read_text(), object_pairs_hook=_unique)
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Expected a nonempty cuDNN build to environment map")
    if only is not None:
        if only not in entries:
            raise ValueError(f"Missing target runtime {only}")
        entries = {only: entries[only]}
    result = []
    for build, spec in entries.items():
        if (not re.fullmatch(r"9(?:\.[0-9]+){2,3}", build) or not isinstance(spec, dict)
                or set(spec) - {"python", "overlay"} or not isinstance(spec.get("python"), str)):
            raise ValueError(f"Invalid build or environment for {build}")
        # Preserve venv symlinks. Resolving bin/python can select the system interpreter.
        python = (path.parent / spec["python"]).absolute()
        if not python.is_file() or not os.access(python, os.X_OK):
            raise ValueError(f"Missing executable Python for {build} at {python}")
        overlay = spec.get("overlay")
        if overlay is not None:
            if not isinstance(overlay, str) or not overlay:
                raise ValueError(f"Invalid overlay path for {build}")
            overlay = (path.parent / overlay).resolve()
            if not (overlay / "nvidia/cudnn/lib/libcudnn.so.9").is_file():
                raise ValueError(f"Missing cuDNN 9 library for {build} under {overlay}")
        result.append((build, python, overlay))
    return result


def _devices(indices):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = [s.strip() for s in visible.split(",")] if visible is not None else None
    if min(indices) < 0 or devices is not None and max(indices) >= len(devices):
        raise ValueError("Requested GPU outside the visible device list")
    chosen = [devices[i] if devices is not None else str(i) for i in indices]
    if len(set(chosen)) != len(chosen) or any(gpu in {"", "-1"} for gpu in chosen):
        raise ValueError("Select distinct visible devices")
    return chosen


def _environment(gpu, build, overlay):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1", PYTHONNOUSERSITE="1")
    inherited = env.pop("OPTIMIZE_CUDNN_RUNTIME_ROOT", None)
    env.pop("OPTIMIZE_CUDNN_RUNTIME_BUILD", None)
    libs = [p for p in env.pop("LD_LIBRARY_PATH", "").split(os.pathsep) if p and p != inherited]
    paths = [str(HERE.parent / "src")]
    if overlay:
        library = str(overlay / "nvidia/cudnn/lib")
        env.update(OPTIMIZE_CUDNN_RUNTIME_ROOT=library, OPTIMIZE_CUDNN_RUNTIME_BUILD=build)
        libs.insert(0, library)
        paths.append(str(overlay))
    if libs:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def _validate(path, build, stage):
    result = json.loads(path.read_text())
    if (result["schema_version"] != 1 or result["stack"]["cudnn_build"] != build
            or any(result[k]["wheel_build"] != build for k in ("before", "after"))):
        raise ValueError("Wrong runtime evidence")
    if stage == "captures":
        rows = result["graphs"]
        if (result["status"] != "ok" or result["signatures"] != [r["signature"] for r in rows]
                or any(r["status"] != "ok" for r in rows)):
            raise ValueError("Partial survey")
    else:
        rows = result["plans"]
        config = result["config"]
        workloads = [(w["model"], w["shape"], w["batch_size"], w["num_classes"]) for w in config["workloads"]]
        if (result["policy"] != stage or result["stack"]["settings"]["cudnn_benchmark"] != (stage == "search")
                or not config["synthetic"] or config["seed"] != 1729 or config["precision"] != "fp16"
                or workloads != [("mobilenet_v3_small", [32, 32], 128, 100), ("unet", [96, 96], 32, 2)]
                or any(w["plan_count"] < 1 for w in config["workloads"])
                or sum(w["plan_count"] for w in config["workloads"]) != len(rows)):
            raise ValueError("Wrong native capture policy or workload")
    if not rows or any(hashlib.sha256(json.dumps(r["graph"], sort_keys=True).encode()).hexdigest()
                       != r["signature"] for r in rows):
        raise ValueError("Missing plans or mismatched graph signatures")


# Ask the configured interpreter to verify a saved native capture before
# skipping it. The survey-capture command has its own stack and input checks.
_PROBE = """
import json, sys
from optimize_cudnn.native import preload_overlay
from optimize_cudnn.survey_capture import _evidence
preload_overlay()
import torch
torch.backends.cudnn.benchmark = sys.argv[3] == "search"
stack, _ = _evidence("cuda:0", sys.argv[2])
with open(sys.argv[1], encoding="utf-8") as f:
    if stack != json.load(f)["stack"]:
        raise RuntimeError("Saved native capture belongs to a different runtime")
"""


def _stage(args, runtime, gpu, stage):
    build, python, overlay = runtime
    out = args.output_dir / stage / f"{build}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".json.partial")
    log = out.with_suffix(".log")
    if not args.resume and (out.exists() or partial.exists()):
        raise ValueError(f"{out} already exists. Use --resume or a fresh output directory.")
    if any(path.resolve() in {out.resolve(), partial.resolve(), log.resolve()} for path in [args.runtimes, *args.inputs]):
        raise ValueError("A capture input aliases an output or log")
    command = [str(python)]
    if stage == "captures":
        command += ["-m", "optimize_cudnn", "survey-capture", "--inputs", *map(str, args.inputs)]
        if args.resume:
            command.append("--resume")
    elif args.resume and out.exists():
        _validate(out, build, stage)
        command += ["-c", _PROBE, str(out), build, stage]
    else:
        command += [str(HERE / "survey_native.py"), "--policy", stage]
    if command[1] != "-c":
        command += ["--output", str(out), "--expected-build", build]
    with log.open("a" if args.resume else "w") as stream:
        child = subprocess.run(command, env=_environment(gpu, build, overlay),
                               stdout=stream, stderr=subprocess.STDOUT)
    if child.returncode:
        raise RuntimeError(f"Process exited with {child.returncode}. See {log}")
    _validate(out, build, stage)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runtimes", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, nargs="+", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--devices", type=int, nargs="+", default=[0])
    parser.add_argument("--stages", choices=("captures", "default", "search"), nargs="+", default=["captures"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if len(set(args.stages)) != len(args.stages):
        parser.error("Specify each stage once")
    if "captures" in args.stages and (not args.inputs or any(not p.is_file() for p in args.inputs)):
        parser.error("The captures stage requires readable --inputs")
    try:
        builds = _runtimes(args.runtimes)
        devices = _devices(args.devices)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    def worker(index):
        gpu = devices[index]
        failures = 0
        # One worker per GPU prevents overlapping processes on that card.
        for runtime in builds[index::len(devices)]:
            for stage in args.stages:
                label = f"GPU {gpu} cuDNN {runtime[0]} {stage}"
                try:
                    _stage(args, runtime, gpu, stage)
                except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                    print(label, exc, file=sys.stderr, flush=True)
                    failures += 1
                else:
                    print(label, "ok", flush=True)
        return failures

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        return int(sum(pool.map(worker, range(len(devices)))) > 0)


if __name__ == "__main__":
    sys.exit(main())
