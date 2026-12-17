"""Offline paired comparison of baseline, cuDNN search and engine replay records."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from statistics import median

from .engine_tuning import _config
from .profiles import write_json
from .runtime import stack_key


_METRIC = {"classification": "accuracy", "segmentation": "mean_iou", "language": "perplexity"}
_POLICY = {"baseline": {"default"}, "search": {"cudnn-benchmark", "cudnn-benchmark-all"},
           "replay": {"default", "engine-replay"}}
_TIMING = ("Training includes loading, transfers and any first-use search or plan construction inside "
           "the epochs. It excludes process startup, offline tuning, external setup, evaluation and profiling.")


def register(commands):
    parser = commands.add_parser("engine-report", help="Compare matched three-epoch runs on one software stack")
    for name in _POLICY:
        parser.add_argument("--" + name, nargs="+", type=Path, required=name != "search",
                            help="One fresh-process JSON record per seed")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    parser.set_defaults(handler=_run)


def _replay_stats(record):
    stats = record["replay"]
    matches = stats["matches"]
    if (not isinstance(matches, dict) or not matches or not isinstance(stats["errors"], list)
            or any(type(stats[k]) is not int or stats[k] < 0 for k in ("executions", "prepared", "failures"))
            or stats["executions"] == 0 or stats["prepared"] < len(matches)):
        raise ValueError("Missing or inconsistent replay evidence")
    # Per-graph calls come only from the separate profiler step. Native counters
    # cover the process and must never be multiplied by batches or epochs.
    plans = record.get("profile", {}).get("execution_plans")
    calls = Counter()
    for plan in plans or ():
        key = plan["signature"]
        if key in matches and _config(plan["engine"]) == (matches[key]["engine"], matches[key]["knobs"]):
            calls[key] += plan["calls"]
    return dict(stats, matched_graphs=len(matches),
                profiler_matches=len(calls) if plans else None,
                profiler_calls_by_signature=dict(calls) if plans else None)


def _read(record, role):
    if (record["schema_version"] != 1 or record["status"] != "ok" or record["complete_dataset"] is not True
            or record.get("cleanup_error") or record.get("profile", {}).get("status", "ok") != "ok"):
        raise ValueError("Expected a successful full-dataset benchmark")
    config = record["config"]
    trial, = record["trial_results"]
    epochs = trial["epochs"]
    seed = config["seed"]
    if (config["trials"] != 1 or config["epochs"] != 3 or type(seed) is not int or trial["seed"] != seed
            or config.get("train_limit") or config.get("eval_limit") or trial["dataset"] != record["dataset"]
            or [epoch["epoch"] for epoch in epochs] != [1, 2, 3]):
        raise ValueError("Expected a single fresh-process seed and three complete epochs")
    seconds = [epoch["epoch_seconds"] for epoch in epochs]
    if any(not math.isfinite(t) or t <= 0 for t in seconds):
        raise ValueError("Invalid epoch timing")

    stack = stack_key(record["stack"])
    if not all(stack.get(key) for key in ("gpu", "driver", "cuda", "torch", "cudnn_build")):
        raise ValueError("Missing device or runtime identity")
    policy = config["policy"]
    if policy not in _POLICY[role] or ("replay" in record) != (role == "replay"):
        raise ValueError(f"Expected a {role} record")
    expected = dict(stack["settings"], cudnn_benchmark=role == "search")
    if policy == "cudnn-benchmark-all":
        expected["cudnn_benchmark_limit"] = 0
    if record["effective_settings"] != expected:
        raise ValueError("Effective execution settings disagree with the policy")
    metrics = trial["metrics"]
    metric = _METRIC[record["task"]]
    value = metrics[metric]
    if (value != record["metrics"][metric] or not math.isfinite(value) or metrics["samples"] <= 0
            or (value <= 0 if metric == "perplexity" else not 0 <= value <= 1)):
        raise ValueError("Invalid held-out metric")
    protocol = {key: config[key] for key in ("model", "shape", "batch_size", "precision", "device",
                                              "plugin", "workers", "cuda_step_timing", "max_vram_fraction")}
    protocol.update({key: record[key] for key in ("dataset", "model_fingerprint", "task", "num_classes",
                                                 "optimizer", "timing")})
    protocol.update(test_samples=metrics["samples"], train_samples=[e["samples"] for e in epochs],
                    batches=[e["batches"] for e in epochs])
    if (min(*protocol["train_samples"], *protocol["batches"]) <= 0
            or not record["timing"]["includes_loader_and_transfer"]
            or record["timing"]["includes_evaluation_or_profiling"]):
        raise ValueError("Inconsistent training counts or timing scope")
    row = dict(seed=seed, policy="engine-replay" if role == "replay" else policy, epoch_seconds=seconds,
               later_epoch_mean_seconds=sum(seconds[1:]) / 2, total_seconds=sum(seconds), metric_value=value)
    if role == "replay":
        row["replay"] = _replay_stats(record)
    return dict(stack=stack, workload=protocol, metric=metric), row


def compare(groups):
    """Pair each alternate run to its own baseline before computing test deltas."""
    identity = None
    methods = {}
    for role, paths in groups.items():
        rows = {}
        for path in paths:
            try:
                key, row = _read(json.loads(path.read_text(encoding="utf-8")), role)
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"{path} incomplete or invalid record ({exc})") from exc
            if identity is None:
                identity = key
            if identity != key:
                raise ValueError(f"{path} differs in workload, device, timing or software stack")
            if row["seed"] in rows:
                raise ValueError(f"{path} duplicate seed in {role}")
            rows[row["seed"]] = row
        if len({r["policy"] for r in rows.values()}) != 1:
            raise ValueError(f"Expected one policy for all {role} runs")
        methods[role] = rows
    seeds = sorted(methods["baseline"])
    if any(sorted(rows) != seeds for rows in methods.values()):
        raise ValueError("All methods must have exactly the same seeds")

    language = identity["metric"] == "perplexity"
    summaries = {}
    for role, rows in methods.items():
        ordered = [rows[seed] for seed in seeds]
        for row in ordered:
            base = methods["baseline"][row["seed"]]
            row["speedup"] = base["total_seconds"] / row["total_seconds"]
            row["later_speedup"] = base["later_epoch_mean_seconds"] / row["later_epoch_mean_seconds"]
            delta = row["metric_value"] - base["metric_value"]
            row["test_delta"] = 100 * delta / (base["metric_value"] if language else 1)
        summary = {f"median_{key}": median(r[key] for r in ordered)
                   for key in ("total_seconds", "later_epoch_mean_seconds", "metric_value", "test_delta")}
        summary["median_epoch_seconds"] = [median(values) for values in zip(*(r["epoch_seconds"] for r in ordered))]
        summaries[role] = dict(summary, records=ordered)
    for summary in summaries.values():
        for name, field in (("speedup", "median_total_seconds"), ("later_speedup", "median_later_epoch_mean_seconds")):
            summary[name] = summaries["baseline"][field] / summary[field]
    return dict(identity, schema_version=1, seeds=seeds, timing_scope=_TIMING, methods=summaries,
                test_delta_unit="relative %" if language else "percentage points")


def markdown(report):
    stack, config = report["stack"], report["workload"]
    lines = [
        "# Engine replay comparison", "",
        f"{config['model']} · {'×'.join(map(str, config['shape']))} · batch {config['batch_size']} · "
        f"{config['precision']} · {stack['gpu']['name']} · {config['device']}",
        f"PyTorch {stack['torch']} · CUDA {stack['cuda']} · cuDNN {stack['cudnn_build']} · driver {stack['driver']}",
        "", report["timing_scope"], "",
        "Each summary uses medians across the paired seeds. Total is the median of complete three-epoch "
        "runs. Later is the median of each run’s mean for epochs 2 and 3. Speedup divides baseline time "
        "by the corresponding measured time.", "",
        f"| Method | Epoch 1 (s) | Later (s) | Later speedup | Total (s) | Speedup | {report['metric']} |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for role, s in report["methods"].items():
        lines.append(f"| {role} | {s['median_epoch_seconds'][0]:.3f} | {s['median_later_epoch_mean_seconds']:.3f} "
                     f"| {s['later_speedup']:.3f}× | {s['median_total_seconds']:.3f} | {s['speedup']:.3f}× "
                     f"| {s['median_metric_value']:.5f} |")
    lines += ["", f"Test changes use {report['test_delta_unit']} against each seed’s baseline. "
              "Lower perplexity and higher accuracy or mean IoU indicate better results.", "",
              "| Seed | Method | Epochs (s) | Total (s) | Speedup | Test | Test change |",
              "|---:|---|---|---:|---:|---:|---:|"]
    for i, seed in enumerate(report["seeds"]):
        for role, s in report["methods"].items():
            row = s["records"][i]
            epochs = " / ".join(f"{v:.3f}" for v in row["epoch_seconds"])
            lines.append(f"| {seed} | {role} | {epochs} | {row['total_seconds']:.3f} | {row['speedup']:.3f}× "
                         f"| {row['metric_value']:.5f} | {row['test_delta']:+.3f} |")
    lines += ["", "## Replay evidence", "",
              "Executions count the entire replay session, including evaluation and profiling when enabled. "
              "Profiler matches count distinct graph configurations observed in the separate profiling step.",
              "", "| Seed | Matched graphs | Profiler matches | Executions | Failures | Callback errors |",
              "|---:|---:|---:|---:|---:|---:|"]
    for row in report["methods"]["replay"]["records"]:
        stats = row["replay"]
        observed = stats["profiler_matches"]
        lines.append(f"| {row['seed']} | {stats['matched_graphs']} | {observed if observed is not None else 'n/a'} "
                     f"| {stats['executions']} | {stats['failures']} | {len(stats['errors'])} |")
    return "\n".join(lines) + "\n"


def _run(args):
    groups = {key: getattr(args, key) for key in _POLICY if getattr(args, key)}
    inputs = {p.resolve() for paths in groups.values() for p in paths}
    outputs = [p.resolve() for p in (args.output, args.markdown) if p]
    if inputs.intersection(outputs) or len(set(outputs)) != len(outputs):
        raise ValueError("Use distinct input and output paths")
    report = compare(groups)
    write_json(args.output, report)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(markdown(report), encoding="utf-8")
    return 0
