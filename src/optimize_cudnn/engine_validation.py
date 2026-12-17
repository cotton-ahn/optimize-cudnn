"""Verify GPU timing candidates at the operator, layer and training levels."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import subprocess
import sys

from .benchmark import BenchmarkConfig, _cuda_budget
from .engine_tuning import _config
from .frontend import TIMING_METHOD
from .profiles import write_json
from .runtime import stack_key


def register(commands):
    from .cli import _positive, _shape, _fraction

    cmd = commands.add_parser("engine-validate", help="Check candidate engines in PyTorch and paired model training")
    cmd.add_argument("--candidates", required=True, type=Path)
    cmd.add_argument("--output-dir", required=True, type=Path)
    cmd.add_argument("--model", required=True)
    cmd.add_argument("--shape", type=_shape, required=True)
    cmd.add_argument("--batch-size", type=_positive, required=True)
    cmd.add_argument("--plugin")
    cmd.add_argument("--device", default="cuda:0")
    cmd.add_argument("--precision", choices=("fp32", "fp16"), default="fp16")
    cmd.add_argument("--data-dir", type=Path, default=Path("data"))
    cmd.add_argument("--cache-dir", type=Path)
    cmd.add_argument("--download", action="store_true")
    cmd.add_argument("--workers", type=int, default=0)
    cmd.add_argument("--seed", type=int, default=1729)
    cmd.add_argument("--trials", type=_positive, default=4, help="Number of paired training seeds")
    cmd.add_argument("--epochs", type=_positive, default=3)
    cmd.add_argument("--workspace-mib", type=_positive, default=64)
    cmd.add_argument("--max-vram-fraction", type=_fraction, default=.85)
    cmd.add_argument("--operator-rounds", type=_positive, default=6)
    cmd.add_argument("--operator-repeats", type=_positive, default=32)
    cmd.add_argument("--model-rounds", type=_positive, default=4)
    cmd.add_argument("--min-speedup", type=float, default=1.05, help="Minimum paired speedup for operators and layers")
    cmd.add_argument("--min-training-speedup", type=float, default=1., help="Required per-seed training speedup")
    cmd.add_argument("--quality-tolerance", type=float, default=.01, help="Maximum absolute accuracy or mIoU drop")
    cmd.set_defaults(handler=_run)


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _screen(request):
    from .replay import enable
    from .operator_check import check_operator
    from .model_check import check_model

    settings = request["workload"]
    for key in ("data_dir", "cache_dir"):
        if settings.get(key):
            settings[key] = Path(settings[key])
    settings["shape"] = tuple(settings["shape"])
    config = BenchmarkConfig(**settings)
    folder = Path(request["output_dir"])
    session = enable(request["candidates"], device=config.device,
                     max_workspace_bytes=request["workspace_mib"] * 2**20)
    trials = []
    try:
        with session.torch.cuda.device(session.device), _cuda_budget(
                session.torch, session.device, config.max_vram_fraction, {}):
            for n, row in enumerate(session.records.values(), 1):
                result = check_operator(session, row, rounds=request["operator_rounds"],
                                        repeats=request["operator_repeats"], min_speedup=request["min_speedup"])
                trials.append(result)
                print(f"Operator {n}/{len(session.records)} {row['signature'][:12]} {result['status']}", flush=True)
        write_json(folder / "operators.json", trials)
        passing = [session.records[t["signature"]] for t in trials if t["status"] == "accepted"]
        model = check_model(session, passing, config, rounds=request["model_rounds"],
                            min_speedup=request["min_speedup"])
        write_json(folder / "layers.json", model)
        selected = [session.records[t["signature"]] for t in model["results"] if t["status"] == "accepted"]
        summary = dict(operators=Counter(t["status"] for t in trials),
                       layers=Counter(t["status"] for t in model["results"]))
        print(json.dumps(summary), flush=True)
        write_json(folder / "screened.json", dict(schema_version=1, stack=session.stack, timing_method=TIMING_METHOD,
                                                  results=selected, summary=summary, stage="layer"))
    finally:
        session.close()


def _plans_match(candidate, signatures):
    """Check actual executed plans separately from the preparation counters."""
    matches = candidate["replay"]["matches"]
    if not signatures or set(matches) != set(signatures):
        return False
    observed = set()
    for item in candidate.get("profile", {}).get("execution_plans", []):
        sig = item["signature"]
        if sig in matches:
            record = matches[sig]
            if item["calls"] < 1 or _config(item["engine"]) != (record["engine"], record["knobs"]):
                return False
            observed.add(sig)
    return observed == set(signatures)


def _pair(base, candidate, stack, signatures, config, threshold, tolerance):
    records = [base, candidate]
    for r in records:
        if r["status"] != "ok" or stack_key(r["stack"]) != stack:
            raise ValueError("Training failed or runtime changed during validation")
        if any(r["config"].get(k) != config.get(k) for k in (
                "model", "shape", "batch_size", "precision", "plugin", "seed", "epochs")):
            raise ValueError("Training configuration changed during validation")
        if (not r["complete_dataset"] or len(r["trial_results"]) != 1
                or r["trial_results"][0]["seed"] != config["seed"]):
            raise ValueError("Validation needs paired full datasets")
    if any(base[k] != candidate[k] for k in ("model_fingerprint", "dataset", "optimizer", "task")):
        raise ValueError("Unmatched model or dataset in paired training")
    metric = {"segmentation": "mean_iou", "classification": "accuracy"}.get(base["task"])
    if not metric:
        raise ValueError("Engine validation currently supports classification and segmentation")
    times = [[epoch["epoch_seconds"] for epoch in r["trial_results"][0]["epochs"]] for r in records]
    quality = [r["metrics"][metric] for r in records]
    if (any(len(t) != config["epochs"] or not all(math.isfinite(v) and v > 0 for v in t) for t in times)
            or not all(math.isfinite(v) and 0 <= v <= 1 for v in quality)):
        raise ValueError("Invalid epoch duration or test metric")
    replay = candidate["replay"]
    speedup = sum(times[0]) / sum(times[1])
    reasons = []
    if (replay["failures"] or replay["errors"] or not replay["executions"]
            or not _plans_match(candidate, signatures)):
        reasons.append("incomplete_replay")
    if speedup <= 1 or speedup < threshold:
        reasons.append("training_speed")
    if quality[0] - quality[1] > tolerance + 1e-12:
        reasons.append("test_quality")
    return dict(seed=config["seed"], baseline_epochs=times[0], candidate_epochs=times[1], speedup=speedup,
                metric=metric, baseline_metric=quality[0], candidate_metric=quality[1],
                executions=replay["executions"], failures=replay["failures"], reasons=reasons)


def _training_args(config, out, profile, workspace_mib):
    args = [sys.executable, "-m", "optimize_cudnn", "bench", "--shape", "x".join(map(str, config["shape"])),
            "--output", str(out), "--cuda-step-timing", "--engine-trace"]
    for key in ("model", "batch_size", "device", "data_dir", "cache_dir", "plugin", "precision",
                "epochs", "workers", "seed", "max_vram_fraction"):
        if config.get(key) is not None:
            args.extend(["--" + key.replace("_", "-"), str(config[key])])
    if config["download"]:
        args.append("--download")
    if profile:
        args.extend(["--engine-db", str(profile), "--workspace-mib", str(workspace_mib)])
    return args


def _run(args):
    if (any(not math.isfinite(x) or x < 1 for x in (args.min_speedup, args.min_training_speedup))
            or not 0 <= args.quality_tolerance <= 1 or min(args.model_rounds, args.operator_rounds) < 2):
        raise ValueError("Expected at least two rounds, speedups >= 1 and quality tolerance in [0,1]")
    source = _load(args.candidates)
    if source.get("timing_method") != TIMING_METHOD:
        raise ValueError("Remeasure candidates with CUDA Graph timing before validation")
    config = BenchmarkConfig(**{k: v for k, v in vars(args).items() if k in BenchmarkConfig.__dataclass_fields__})
    config.validate()
    folder = args.output_dir
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Select a fresh validation directory to preserve previous results")
    folder.mkdir(parents=True, exist_ok=True)
    settings = dict(workload=config.record(), candidates=str(args.candidates), output_dir=str(folder),
                    workspace_mib=args.workspace_mib, operator_rounds=args.operator_rounds,
                    operator_repeats=args.operator_repeats, model_rounds=args.model_rounds,
                    min_speedup=args.min_speedup, min_training_speedup=args.min_training_speedup,
                    quality_tolerance=args.quality_tolerance)
    request = folder / "request.json"
    write_json(request, settings)
    # Fresh processes keep model profiling, cached plans, and search allocations
    # out of both training runs. Neither arm inherits a warmed model.
    def run(cmd):
        if subprocess.run(cmd).returncode:
            raise RuntimeError(f"Validation subprocess failed. See records in {folder}")

    run([sys.executable, "-m", "optimize_cudnn.engine_validation", str(request)])
    profile = folder / "screened.json"
    screened = _load(profile)
    signatures = [r["signature"] for r in screened["results"]]
    pairs = []
    if signatures:
        for i in range(config.trials):
            cfg = dict(config.record(), seed=config.seed + i, trials=1)
            records = {}
            # Counterbalance which arm runs first across each block of four seeds.
            order = ("candidate", "baseline") if i % 4 in (1, 2) else ("baseline", "candidate")
            for arm in order:
                out = folder / f"{cfg['seed']}-{arm}.json"
                print(f"Training {config.model} seed {cfg['seed']} {arm}", flush=True)
                run(_training_args(cfg, out, profile if arm == "candidate" else None, args.workspace_mib))
                records[arm] = _load(out)
            pairs.append(_pair(records["baseline"], records["candidate"], screened["stack"], signatures, cfg,
                               args.min_training_speedup, args.quality_tolerance))
            pairs[-1]["first_arm"] = order[0]
            write_json(folder / "pairs.json", pairs)
    summary = _publish(folder, screened, pairs)
    print(json.dumps(summary))
    return 0


def _publish(folder, screened, pairs):
    accepted = bool(pairs) and all(not pair["reasons"] for pair in pairs)
    count = len(screened["results"])
    summary = dict(screened["summary"], screened=count, training=pairs,
                   selected=count if accepted else 0,
                   status="accepted" if accepted else "keep_default")
    write_json(folder / "validated.json", dict(screened, stage="training", summary=summary,
                                               results=screened["results"] if accepted else []))
    return summary


if __name__ == "__main__":
    _screen(_load(Path(sys.argv[1])))
