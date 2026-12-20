"""Validate finalist combinations across GPUs, keeping each paired trial together.

    python -m examples.parallel_validation --jobs jobs.json --devices 0 1 --seed 1755

jobs.json is an array of {"source": "runs/race", "output": "runs/train",
"rank": 1}. Replace rank with "name": "predicted/25pct" to select a named
combination. Optional numeric priority replaces the estimated cost. Larger
values run first. Paths are relative to the current working directory.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
import fcntl
import filecmp
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace

from optimize_cudnn import engine_validation as validation
from optimize_cudnn.profiles import write_json
from .survey_matrix import _devices, _unique


@dataclass
class Job:
    folder: Path
    settings: dict
    screened: dict
    priority: float
    pairs: dict = field(default_factory=dict)

    def save(self):
        ordered = [self.pairs[i] for i in sorted(self.pairs)]
        write_json(self.folder / "pairs.json", ordered)
        if len(ordered) == self.settings["workload"]["trials"]:
            result = validation._publish(self.folder, self.screened, ordered)
            print(f"{self.folder} {result['status']}", flush=True)


def _jobs(path):
    specs = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if not isinstance(specs, list) or not specs:
        raise ValueError("Expected a nonempty array of validation jobs")
    outputs = set()
    for item in specs:
        if (not isinstance(item, dict) or set(item) - {"source", "output", "rank", "name", "priority"}
                or any(not isinstance(item.get(k), str) or not item[k] for k in ("source", "output"))
                or ("name" in item and ("rank" in item or not isinstance(item["name"], str)))
                or type(item.get("rank", 1)) is not int or item.get("rank", 1) < 1
                or type(item.get("priority", 1)) not in (int, float) or not math.isfinite(item.get("priority", 1))):
            raise ValueError("Invalid validation job or conflicting selectors")
        output = Path(item["output"]).resolve()
        if output in outputs or output == Path(item["source"]).resolve():
            raise ValueError("Use distinct validation outputs")
        outputs.add(output)
    return specs


def _prepare(spec, seed, resume):
    source, folder = Path(spec["source"]), Path(spec["output"])
    existing = folder.exists() and any(folder.iterdir())
    if existing and not resume:
        raise ValueError(f"Output already exists at {folder}. Use --resume for an identical job")
    active = None
    if "name" in spec:
        active = validation._load(source / "operations.json")["combinations"].get(spec["name"])
        if not active:
            raise ValueError(f"Unknown or empty combination {spec['name']} in {source}")
    # Recreate the selection from its original inputs, including the candidate
    # file, before accepting any checkpoints. Publish new job metadata together.
    with TemporaryDirectory(dir=folder.parent, prefix=".prepare-") as temp:
        draft = Path(temp) / "draft"
        options = SimpleNamespace(validation_dir=source, output_dir=draft, seed=seed, from_ablation=None,
                                  operations=active, rank=None if active else spec.get("rank", 1))
        settings, screened = validation._prepare_finalist(options)
        settings.update(output_dir=str(folder), finalist_name=spec.get("name"))
        config = settings["workload"]
        config["device"] = "cuda:0"
        write_json(draft / "request.json", settings)
        if existing:
            for path in draft.iterdir():
                other = folder / path.name
                if not other.is_file() or not filecmp.cmp(path, other, shallow=False):
                    raise ValueError(f"Cannot resume changed validation inputs at {other}")
        else:
            draft.replace(folder)
    samples = 3680 if config["model"] == "unet" else 50000
    step_ms = validation._load(source / "screened.json")["summary"]["default_ms"]
    cost = math.ceil(samples / config["batch_size"]) * config["epochs"] * step_ms
    job = Job(folder, settings, screened, spec.get("priority", cost))
    if existing:
        for i in range(config["trials"]):
            marker = folder / f"{seed + i}-pair.json"
            if marker.exists():
                saved = validation._load(marker)
                # Reapply the same approval checks to both recorded arms without
                # launching a process or trusting a cached approval decision.
                print(f"Checking saved pair {marker} without training", flush=True)
                verified = validation._train_pair(settings, screened, i, launch=lambda *_: None)
                if saved != dict(verified, gpu=saved["gpu"]):
                    raise ValueError(f"Saved pair differs from raw measurements in {marker}")
                job.pairs[i] = saved
        if (folder / "validated.json").exists() and len(job.pairs) != config["trials"]:
            raise ValueError(f"Published validation at {folder} is missing pair checkpoints")
        if job.pairs:
            job.save()
    return job


def _launch(gpu, cores, cache, outputs):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    env.setdefault("CUDA_CACHE_PATH", cache)

    def launch(argv, folder):
        log = Path(argv[argv.index("--output") + 1]).with_suffix(".log")
        command = ["taskset", "-c", cores, *argv] if cores else argv
        with log.open("a", encoding="utf-8") as out:
            print(f"GPU {gpu}", file=out, flush=True)
            # Keep this output locked until the writer exits, even if the
            # scheduler is killed while the child is still training.
            result = subprocess.run(command, env=env, stdout=out, stderr=subprocess.STDOUT,
                                    pass_fds=(outputs[folder.resolve()],))
        if result.returncode:
            raise RuntimeError(f"Training on GPU {gpu} exited with {result.returncode}. See {log}")

    return launch


def _schedule(jobs, devices, width, stride, outputs):
    tasks = iter(sorted((-job.priority, i, n) for n, job in enumerate(jobs)
                        for i in range(job.settings["workload"]["trials"]) if i not in job.pairs))
    lock = Lock()
    failures = []

    def worker(index, gpu):
        cores = f"{index * stride}-{index * stride + width - 1}" if width else None
        with TemporaryDirectory(prefix="cudnn-pair-") as cache:
            launch = _launch(gpu, cores, cache, outputs)
            while True:
                with lock:
                    task = next(tasks, None)
                if task is None:
                    return
                _, i, n = task
                job = jobs[n]
                seed = job.settings["workload"]["seed"] + i
                print(f"GPU {gpu} {job.folder} seed {seed}", flush=True)
                try:
                    pair = validation._train_pair(job.settings, job.screened, i, launch=launch)
                    pair["gpu"] = gpu
                    write_json(job.folder / f"{seed}-pair.json", pair)
                    with lock:
                        job.pairs[i] = pair
                        job.save()
                except (OSError, RuntimeError, ValueError, KeyError) as exc:
                    message = f"Failed {job.folder} seed {seed} on GPU {gpu}: {exc}"
                    print(message, flush=True)
                    with lock:
                        failures.append(message)

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(worker, index, gpu) for index, gpu in devices]
        for future in futures:
            future.result()
    if failures:
        raise RuntimeError("\n".join(failures))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--devices", type=int, nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=1755)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cores-per-device", type=int, default=0, help="Pin workers with taskset, 0 disables")
    parser.add_argument("--core-stride", type=int, help="CPU range spacing per logical GPU index")
    args = parser.parse_args(argv)
    width = args.cores_per_device
    stride = width if args.core_stride is None else args.core_stride
    if width < 0 or stride < width:
        parser.error("Expected nonnegative CPU count and stride at least that large")
    devices = list(zip(args.devices, _devices(args.devices)))
    specs = _jobs(args.jobs)
    with ExitStack() as locks:
        outputs = {}
        for spec in specs:
            folder = Path(spec["output"]).resolve()
            folder.parent.mkdir(parents=True, exist_ok=True)
            handle = locks.enter_context((folder.parent / f".{folder.name}.validation.lock").open("a"))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"Another writer is validating {folder}") from exc
            outputs[folder] = handle.fileno()
        jobs = [_prepare(spec, args.seed, args.resume) for spec in specs]
        _schedule(jobs, devices, width, stride, outputs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
