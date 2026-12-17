"""Rank comparable benchmark records and build conservative runtime profiles."""

from __future__ import annotations

import json
import math
import os
import re
import statistics
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from .layers import compare_layers
from .runtime import POLICIES, get_stack, stack_key, use_policy

SCHEMA_VERSION = 1
_QUALITY = {"classification": ("accuracy", 1), "segmentation": ("mean_iou", 1), "language": ("perplexity", -1)}
_BASE_FIELDS = ("model", "shape", "batch_size", "precision", "plugin")


def write_json(path: Path, value) -> None:
    """Publish a complete JSON file even when analysis and a consumer overlap."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def profile_path() -> Path:
    explicit = os.environ.get("OPTIMIZE_CUDNN_PROFILE")
    if explicit:
        return Path(explicit).expanduser()
    root = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    return root / "optimize-cudnn" / "profile.json"


def _key(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _valid_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _workload(config: dict) -> dict:
    return {name: config.get(name) for name in _BASE_FIELDS}


def _protocol(record: dict) -> dict:
    config = record["config"]
    dataset = record.get("dataset")
    fraction = config.get("max_vram_fraction")
    # Legacy Oxford and WikiText loaders accepted local partial splits.
    legacy_partial = config.get("model") in {"unet", "gpt_small"} or any(
        token in str(dataset).lower() for token in ("oxford", "wikitext")
    )
    return {
        "workload": _workload(config),
        "model_fingerprint": record.get("model_fingerprint"),
        "task": record["task"],
        "num_classes": record.get("num_classes"),
        "dataset": dataset,
        "complete_dataset": (
            record.get("complete_dataset", not legacy_partial) is True
            and config.get("train_limit") is None and config.get("eval_limit") is None
        ),
        "epochs": config.get("epochs"),
        "train_limit": config.get("train_limit"),
        "eval_limit": config.get("eval_limit"),
        "max_vram_fraction": fraction if _valid_number(fraction) else None,
        "workers": config.get("workers"),
        "cuda_step_timing": config.get("cuda_step_timing", False),
        "optimizer": record.get("optimizer"),
    }


def _active_results(manifest):
    """Resolve only the referenced cell outputs, including relocated runs."""
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not all(
        isinstance(row, dict) and ("cell" in row or "result" in row) for row in rows
    ):
        return None
    active = set()
    for row in rows:
        if not row.get("result"):
            continue
        result = Path(row["result"])
        if result.is_absolute() and row.get("manifest"):
            original_root = Path(row["manifest"]).parent
            if result.is_relative_to(original_root):
                result = result.relative_to(original_root)
        result = (manifest.parent / result).resolve()
        if result.is_relative_to(manifest.parent):
            active.add(result)
    return active


def load_records(paths) -> list[dict]:
    """Load explicit files or live benchmark outputs beneath each directory."""
    @lru_cache(maxsize=None)
    def active_results(directory):
        manifest = directory / "manifest.json"
        if manifest.is_file():
            active = _active_results(manifest)
            if active is not None:
                return active
        if directory != directory.parent:
            return active_results(directory.parent)
        return None

    files = set()
    for path in map(Path, paths):
        if not path.is_dir():
            files.add(path.resolve())
            continue
        for file in path.resolve().rglob("*.json"):
            # Matrix rows point to a single result file or a flat suite
            # directory. Staged outputs and previous attempts are excluded.
            active = active_results(file.parent)
            if active is None or file in active or file.parent in active:
                files.add(file)
    records = []
    for file in sorted(files):
        with file.open("rb") as handle:
            # Kineto exports can be orders of magnitude larger than records.
            # Check the first key before allocating a complete trace/report.
            if re.match(rb'\s*\{\s*"(?:schemaVersion|traceEvents|comparisons)"\s*:', handle.read(512)):
                continue
            handle.seek(0)
            value = json.load(handle)
        if isinstance(value, dict) and "config" in value and "status" in value:
            records.append(value)
    return records


def _positive_int(value):
    return type(value) is int and value > 0


def _valid_quality(value, metric):
    return _valid_number(value) and (value >= 1 if metric == "perplexity" else 0 <= value <= 1)


def _trial_data(trial, config, index, dataset, metric):
    """Validate each trial and retain the actual train/eval volume for pairing."""
    if not isinstance(trial, dict) or not isinstance(trial.get("metrics"), dict):
        return None
    seed = trial.get("seed")
    epochs = trial.get("epochs")
    evaluation = trial["metrics"]
    if not (
        type(seed) is int and seed >= 0 and type(config.get("seed")) is int
        and seed == config["seed"] + index
        and isinstance(dataset, str) and dataset and trial.get("dataset") == dataset
        and type(trial.get("ignore_index")) is int
        and _valid_quality(evaluation.get(metric), metric)
        and _positive_int(evaluation.get("samples")) and _positive_int(evaluation.get("labeled_elements"))
        and _valid_number(evaluation.get("loss"))
        and isinstance(epochs, list) and _positive_int(config.get("epochs"))
        and len(epochs) == config["epochs"]
    ):
        return None
    seconds = []
    train_counts = []
    peaks = []
    for number, epoch in enumerate(epochs, 1):
        if not (
            isinstance(epoch, dict) and type(epoch.get("epoch")) is int and epoch["epoch"] == number
            and _valid_number(epoch.get("epoch_seconds")) and epoch["epoch_seconds"] > 0
            and _positive_int(epoch.get("samples")) and _positive_int(epoch.get("batches"))
            and _positive_int(epoch.get("labeled_elements", 1))
            and _valid_number(epoch.get("mean_loss", 0))
        ):
            return None
        if config.get("cuda_step_timing") and not (
            _valid_number(epoch.get("cuda_step_seconds")) and epoch["cuda_step_seconds"] > 0
        ):
            return None
        seconds.append(epoch["epoch_seconds"])
        train_counts.append([epoch["samples"], epoch["batches"], epoch.get("labeled_elements")])
    for stage in [trial, *epochs, trial.get("evaluation_memory", {})]:
        if not isinstance(stage, dict):
            return None
        for field in ("peak_reserved_bytes", "peak_allocated_bytes"):
            if field in stage:
                if type(stage[field]) is not int or stage[field] < 0:
                    return None
                peaks.append(stage[field])
    if not _positive_int(trial.get("peak_reserved_bytes")) or not math.isfinite(sum(seconds)):
        return None
    return {
        "seed": seed, "quality": evaluation[metric], "seconds": seconds, "peak": max(peaks),
        "coverage": {
            "dataset": dataset, "ignore_index": trial["ignore_index"], "train": train_counts,
            "eval": [evaluation["samples"], evaluation["labeled_elements"]],
        },
    }


def _within_budget(record, peak):
    fraction = record["config"].get("max_vram_fraction")
    total = record["stack"]["gpu"].get("memory_bytes")
    budget = record.get("memory_budget", {})
    if not (
        _valid_number(fraction) and 0 < fraction <= 1 and _positive_int(total)
        and isinstance(budget, dict)
    ):
        return False
    limit = budget.get("allocator_limit_bytes", total)
    return _positive_int(limit) and peak <= min(int(total * fraction), limit)


def _plan_keys(records):
    """Keep only comparable algorithm choices for each profiled seed."""
    result = {}
    for record in records:
        trials = record.get("trial_results")
        if not isinstance(trials, list):
            continue
        for index, trial in enumerate(trials):
            if not isinstance(trial, dict) or type(trial.get("seed")) is not int:
                continue
            profile = trial.get("profile") or (record.get("profile") if index == len(trials)-1 else None)
            if not isinstance(profile, dict) or profile.get("status") != "ok":
                continue
            choices = defaultdict(set)
            for plan in profile.get("execution_plans") or []:
                if not isinstance(plan, dict) or not isinstance(plan.get("engine"), dict):
                    continue
                graph = plan.get("signature")
                engine = plan["engine"]
                if isinstance(graph, str) and type(engine.get("engineId")) is int:
                    choices[graph].add(_key([engine["engineId"], engine.get("knobChoices") or {}]))
            if choices:
                result[trial["seed"]] = choices
    return result


def _native_evidence(summary, proposed, baseline):
    # The planner can accept a mode override yet return identical candidates.
    # Avoid deploying a native adapter based on timing variation alone.
    changed = {}
    for seed in summary["seeds"]:
        current, default = proposed.get(seed, {}), baseline.get(seed, {})
        shared = current.keys() & default.keys()
        changed[seed] = sum(current[key] != default[key] for key in shared) if shared else None
    summary["changed_graphs_per_seed"] = changed
    if not changed or any(value is None for value in changed.values()):
        summary["ineligibility_reasons"].append("missing_engine_evidence")
    elif not all(changed.values()):
        summary["ineligibility_reasons"].append("unchanged_execution_plans")


def _summarize(records, policy, metric, protocol, thresholds, mixed):
    issues = set()
    samples = []
    kernels = {}
    operations = {}
    if mixed:
        issues.add("mixed_protocols")
    if not protocol["complete_dataset"] and not thresholds["allow_subsets"]:
        issues.add("incomplete_dataset")
    if protocol["epochs"] != thresholds["epochs"]:
        issues.add("requires_three_epochs")
    if policy not in POLICIES:
        issues.add("unsupported_policy")
    for record in records:
        config = record["config"]
        trials = record.get("trial_results")
        dataset = record.get("dataset")
        if policy == "channels-last" and (not protocol["model_fingerprint"] or not _positive_int(record.get("layout_calls"))):
            issues.add("no_layout_conversions")
        if policy in {"heuristic-a", "heuristic-b", "heuristic-fallback"}:
            native = record.get("native")
            if not isinstance(native, dict) or not _positive_int(native.get("overrides")):
                issues.add("no_native_overrides")
        if not (
            isinstance(trials, list) and _positive_int(config.get("trials"))
            and len(trials) == config["trials"]
            and (not isinstance(dataset, list) or len(dataset) == len(trials))
        ):
            issues.add("malformed_trial_count")
            continue
        seeds = [trial.get("seed") for trial in trials if isinstance(trial, dict) and type(trial.get("seed")) is int]
        if len(set(seeds)) < len(seeds):
            issues.add("duplicate_seed")
        observations = [
            _trial_data(trial, config, i, dataset[i] if isinstance(dataset, list) else dataset, metric)
            for i, trial in enumerate(trials)
        ]
        if any(item is None for item in observations):
            issues.add("malformed_trial")
            continue
        if not _within_budget(record, max(item["peak"] for item in observations)):
            issues.add("vram_budget")
        duration = record.get("median_epoch_seconds")
        metrics = record.get("metrics")
        if not (
            _valid_number(duration) and duration > 0 and isinstance(metrics, dict)
            and _valid_quality(metrics.get(metric), metric)
            and math.isclose(metrics[metric], statistics.mean(item["quality"] for item in observations))
            and math.isclose(duration, statistics.median(t for item in observations for t in item["seconds"]))
        ):
            issues.add("inconsistent_aggregate")
        samples.extend(observations)
        for source in [*trials, record]:
            profile = source.get("profile")
            if not isinstance(profile, dict):
                continue
            top = profile.get("kernels", profile.get("top_kernels", []))
            for item in (top if isinstance(top, list) else []):
                # Older traces also ranked GPU annotation ranges as kernels.
                if isinstance(item, dict) and isinstance(item.get("name"), str) and not item["name"].startswith(
                    ("optimize_cudnn.profile_step", "optimize_cudnn.layer/", "Optimizer.step#", "Optimizer.zero_grad#")
                ):
                    kernels[item["name"]] = item
            rows = profile.get("operation_kernels")
            for item in (rows if isinstance(rows, list) else []):
                if isinstance(item, dict) and "name" in item:
                    label = [item.get(k) for k in ("layer", "phase", "operator", "input_shapes", "name")]
                    operations[_key(label)] = item
    by_seed = {item["seed"]: item for item in samples}
    if len(by_seed) != len(samples):
        issues.add("duplicate_seed")
    if len(by_seed) < thresholds["min_trials"]:
        issues.add("insufficient_unique_seeds")
    quality = {seed: item["quality"] for seed, item in by_seed.items()}
    totals = {seed: sum(item["seconds"]) for seed, item in by_seed.items()}
    durations = [item["seconds"] for item in by_seed.values()]
    return {
        "policy": policy,
        "median_epoch_seconds": statistics.median(t for row in durations for t in row) if durations else None,
        "epoch_medians_seconds": [statistics.median(column) for column in zip(*durations)],
        "median_training_seconds": statistics.median(totals.values()) if totals else None,
        "training_seconds_per_seed": totals,
        "coverage_per_seed": {seed: item["coverage"] for seed, item in by_seed.items()},
        "quality": statistics.mean(quality.values()) if quality else None,
        "quality_per_seed": quality,
        "seeds": sorted(by_seed),
        "trials": len(samples),
        "peak_reserved_bytes": max((item["peak"] for item in samples), default=0),
        "observed_kernels": list(kernels.values())[:12],
        "operation_kernels": list(operations.values())[:50],
        "ineligibility_reasons": sorted(issues),
    }


def _compare(candidate, baseline, direction, thresholds):
    """Return diagnostic values plus any blockers for a recommendation."""
    reasons = set(candidate["ineligibility_reasons"])
    if baseline is None:
        return None, None, sorted(reasons | {"missing_default"})
    if baseline["ineligibility_reasons"]:
        reasons.add("ineligible_default")
    if not candidate["seeds"] or candidate["seeds"] != baseline["seeds"]:
        return None, None, sorted(reasons | {"unpaired_seeds"})
    if candidate["coverage_per_seed"] != baseline["coverage_per_seed"]:
        return None, None, sorted(reasons | {"unpaired_data"})
    tolerance = thresholds["quality_tolerance"]
    quality_pass = all(
        direction * (candidate["quality_per_seed"][seed] - value)
        >= -(tolerance if direction > 0 else tolerance * value) - 1e-12
        for seed, value in baseline["quality_per_seed"].items()
    )
    speedup = baseline["median_training_seconds"] / candidate["median_training_seconds"]
    if not math.isfinite(speedup):
        return None, quality_pass, sorted(reasons | {"invalid_speedup"})
    if not quality_pass:
        reasons.add("quality_regression")
    if speedup < thresholds["min_speedup"]:
        reasons.add("insufficient_speedup")
    if any(
        elapsed > baseline["training_seconds_per_seed"][seed]
        for seed, elapsed in candidate["training_seconds_per_seed"].items()
    ):
        reasons.add("slower_on_paired_seed")
    return speedup, quality_pass, sorted(reasons)


def _runtime_recommendations(group, direction, thresholds):
    # A deployment within another stack uses that stack's selected local
    # policy. Keep cross-stack diagnostics for every measured policy.
    recommendations = []
    for entry in group["stacks"]:
        for item in entry["policies"]:
            item["comparisons_to_other_stacks"] = []
    for source in group["stacks"]:
        baseline = next((p for p in source["policies"] if p["policy"] == "default"), None)
        if not baseline:
            continue
        local = next(item for item in source["policies"] if item["policy"] == source["selected_policy"])
        candidates = []
        for target in group["stacks"]:
            if source is target:
                continue
            for item in target["policies"]:
                speedup, quality, reasons = _compare(item, baseline, direction, thresholds)
                if item["policy"] != target["selected_policy"]:
                    reasons.append("not_selected_on_target")
                if not reasons and item["median_training_seconds"] >= local["median_training_seconds"]:
                    reasons.append("no_gain_over_local_policy")
                item["comparisons_to_other_stacks"].append({
                    "stack": source["stack"], "speedup_vs_other_default": speedup,
                    "quality_pass": quality, "ineligibility_reasons": reasons,
                })
                if not reasons:
                    candidates.append({
                        "baseline_stack": source["stack"], "fastest_observed_stack": target["stack"],
                        "fastest_observed_policy": item["policy"], "speedup": speedup,
                        "quality": item["quality"], "trials": item["trials"],
                    })
        if candidates:
            recommendations.append(max(candidates, key=lambda item: item["speedup"]))
    return recommendations


def analyze_records(
    records: list[dict], *, min_speedup: float = 1.05, quality_tolerance: float = 0.01,
    min_trials: int = 2, allow_subsets: bool = False
) -> tuple[dict, dict]:
    """Return a portable comparison report and a profile with exact stack matches."""
    if not (
        _valid_number(min_speedup) and min_speedup > 1 and _positive_int(min_trials)
        and _valid_number(quality_tolerance) and 0 <= quality_tolerance <= 1
    ):
        raise ValueError("Require min_speedup > 1, quality_tolerance in [0, 1], and min_trials >= 1")
    thresholds = {
        "min_speedup": min_speedup, "quality_tolerance": quality_tolerance,
        "min_trials": min_trials, "epochs": 3, "allow_subsets": allow_subsets,
    }
    groups = defaultdict(lambda: defaultdict(list))
    protocols = defaultdict(set)
    status_counts = defaultdict(int)
    for record in records:
        status_counts[str(record.get("status"))] += 1
        if (
            record.get("status") != "ok" or record.get("schema_version") != SCHEMA_VERSION
            or record.get("task") not in _QUALITY or not isinstance(record.get("config"), dict)
            or not isinstance(record["config"].get("policy", "default"), str)
        ):
            continue
        stack = record.get("stack")
        if not isinstance(stack, dict) or not isinstance(stack.get("gpu"), dict) or not stack["gpu"]:
            continue
        protocol = _protocol(record)
        hardware = {name: stack.get(name) for name in ("platform", "arch", "gpu", "driver", "driver_api")}
        key = _key({"protocol": protocol, "hardware": hardware})
        stack_id = _key(stack_key(stack))
        groups[key][stack_id].append(record)
        protocols[stack_id, _key(protocol["workload"])].add(key)

    comparisons = []
    entries = []
    for key, stacks in sorted(groups.items()):
        group = json.loads(key)
        protocol = group["protocol"]
        metric, direction = _QUALITY[protocol["task"]]
        group.update({"metric": metric, "stacks": []})
        for stack_id, runs in sorted(stacks.items()):
            variants = defaultdict(list)
            for run in runs:
                variants[run["config"].get("policy", "default")].append(run)
            mixed = len(protocols[stack_id, _key(protocol["workload"])]) > 1
            data = {
                policy: _summarize(variant, policy, metric, protocol, thresholds, mixed)
                for policy, variant in variants.items()
            }
            baseline = data.get("default")
            for policy, item in data.items():
                if policy == "default":
                    item["speedup_vs_default"] = 1.0 if item["seeds"] else None
                    item["quality_pass"] = True if item["seeds"] else None
                else:
                    if policy.startswith("heuristic-"):
                        _native_evidence(item, _plan_keys(variants[policy]), _plan_keys(variants.get("default", [])))
                    item["speedup_vs_default"], item["quality_pass"], item["ineligibility_reasons"] = (
                        _compare(item, baseline, direction, thresholds)
                    )
            ranked = sorted(data.values(), key=lambda item: (item["median_training_seconds"] or math.inf, item["policy"]))
            winner = next((item for item in ranked if item is not baseline and not item["ineligibility_reasons"]), None)
            stack = json.loads(stack_id)
            group["stacks"].append({
                "stack": stack, "policies": ranked,
                "selected_policy": winner["policy"] if winner else "default",
            })
            if winner:
                entries.append({
                    "workload": protocol["workload"], "stack": stack,
                    "policy": winner["policy"], "speedup": winner["speedup_vs_default"],
                    "quality_metric": metric, "protocol": protocol,
                })
        group["runtime_recommendations"] = _runtime_recommendations(group, direction, thresholds)
        group["kernel_analysis"] = compare_layers(stacks, group["stacks"])
        comparisons.append(group)

    report = {
        "schema_version": SCHEMA_VERSION, "statuses": dict(status_counts),
        "thresholds": thresholds, "comparisons": comparisons,
    }
    profile = {"schema_version": SCHEMA_VERSION, "thresholds": thresholds, "entries": entries}
    return report, profile


def read_profile(path: Path | None = None) -> dict:
    path = path or profile_path()
    if not path.exists():
        return {"schema_version": SCHEMA_VERSION, "entries": []}
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if (
        not isinstance(value, dict) or value.get("schema_version") != SCHEMA_VERSION
        or not isinstance(value.get("entries"), list)
        or any(not isinstance(entry, dict) for entry in value["entries"])
    ):
        raise ValueError(f"Unsupported profile format in {path}")
    return value


def choose_policy(
    *, model: str, shape: tuple[int, ...], batch_size: int, precision: str = "fp32",
    device: str = "cuda:0", plugin: str | None = None, profile: Path | None = None
) -> str:
    """Resolve a measured policy for the exact workload and active runtime."""
    entries = read_profile(profile)["entries"]
    if not entries:
        return "default"
    workload = {"model": model, "shape": list(shape), "batch_size": batch_size, "precision": precision, "plugin": plugin}
    matches = [entry for entry in entries if entry.get("workload") == workload and entry.get("policy") in POLICIES]
    if not matches:
        return "default"
    if any(entry["policy"].startswith("heuristic-") for entry in matches):
        from . import native
        from .runtime import UnsupportedPolicy
        try:
            native.load()
        except (UnsupportedPolicy, OSError):
            matches = [entry for entry in matches if not entry["policy"].startswith("heuristic-")]
            if not matches:
                return "default"
    stack = stack_key(get_stack(device))
    policies = {entry["policy"] for entry in matches if entry.get("stack") == stack}
    return policies.pop() if len(policies) == 1 else "default"


@contextmanager
def adaptive(*, module=None, **workload):
    """Temporarily apply a matching measured policy and yield the selected name."""
    policy = choose_policy(**workload)
    options = {}
    if policy == "channels-last":
        from .workloads import _architecture
        device = workload.get("device", "cuda:0")
        stack = stack_key(get_stack(device))
        identity = {"model": workload["model"], "shape": list(workload["shape"]),
                    "batch_size": workload["batch_size"], "precision": workload.get("precision", "fp32"),
                    "plugin": workload.get("plugin")}
        hashes = {row.get("protocol", {}).get("model_fingerprint")
                  for row in read_profile(workload.get("profile"))["entries"]
                  if row.get("workload") == identity and row.get("stack") == stack and row.get("policy") == policy}
        fingerprint = hashes.pop() if len(hashes) == 1 else None
        if not fingerprint or (module is not None and _architecture(module) != fingerprint):
            policy = "default"
        else:
            options = dict(shape=workload["shape"], batch_size=workload["batch_size"],
                           device=device, fingerprint=fingerprint, module=module)
    with use_policy(policy, **options):
        yield policy


def activate_profile(report: dict, profile: dict, path: Path | None = None):
    """Refresh measured workload/stack pairs without discarding unrelated profiles."""
    target = path or profile_path()
    old = read_profile(target)
    measured = set()
    for group in report["comparisons"]:
        for entry in group["stacks"]:
            if any(p["policy"] == "default" and not p["ineligibility_reasons"] for p in entry["policies"]):
                measured.add(_key([group["protocol"]["workload"], entry["stack"]]))
    if not measured:
        return
    retained = [
        entry for entry in old["entries"]
        if _key([entry.get("workload"), entry.get("stack")]) not in measured
    ]
    write_json(target, {**profile, "entries": retained + profile["entries"]})
