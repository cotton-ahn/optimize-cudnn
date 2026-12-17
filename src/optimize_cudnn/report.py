"""Compact human-readable companion to the complete JSON evidence."""
from __future__ import annotations

import math
from pathlib import Path


def _fmt(number, digits=3):
    return f"{number:.{digits}f}" if isinstance(number, (float, int)) and math.isfinite(number) else "–"


def _text(value):
    return str(value).replace("|", r"\|").replace("\n", " ").replace("<", "&lt;")


def _build(stack):
    return _text(stack.get("cudnn_build") or stack.get("cudnn_runtime") or "unknown")


def _name(protocol):
    work = protocol["workload"]
    return f'{_text(work["model"])} · {"×".join(map(str, work["shape"]))} · batch {work["batch_size"]} · {work["precision"]}'


def markdown(report):
    thresholds = report["thresholds"]
    unit = "percentage point" if thresholds["quality_tolerance"] == 0.01 else "percentage points"
    statuses = ", ".join(f"{k} {v}" for k, v in sorted(report["statuses"].items()))
    lines = [
        "# Training benchmark", "", f"Records · {statuses or 'none'}", "",
        "Epochs include input transfer and first-use search. Each epoch column shows the median across seeds. "
        "Total is the median of complete training times. The test metric is the mean across seeds.", "",
        f'Promotion requires three epochs, at least {thresholds["min_trials"]} matched seeds and '
        f'{thresholds["min_speedup"]:.2f}× speedup. Each seed must stay within the quality tolerance '
        f'of {100*thresholds["quality_tolerance"]:g} {unit} for accuracy or mIoU, '
        f'or {100*thresholds["quality_tolerance"]:g}% for perplexity, and must finish no slower than default.', "",
    ]
    if thresholds["allow_subsets"]:
        lines += ["**Subset promotion enabled.**", ""]
    for group in report["comparisons"]:
        protocol = group["protocol"]
        hw = group["hardware"]
        lines += [
            f'## {_name(protocol)}', '',
            f'{_text(hw["gpu"]["name"])} · driver {hw["driver"]} · '
            f'{"full splits" if protocol["complete_dataset"] else "partial or unverified splits"} · '
            f'{group["metric"]} ({"lower" if group["metric"] == "perplexity" else "higher"} is better)', '',
            "| CUDA | cuDNN | Torch | Policy | Seeds | Epochs (s) | Total (s) | Test | Peak GiB | Speedup | Decision |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for entry in group["stacks"]:
            stack = entry["stack"]
            for item in entry["policies"]:
                reasons = item["ineligibility_reasons"]
                decision = ", ".join(reasons) or ("baseline" if item["policy"] == "default" else
                           "selected" if item["policy"] == entry["selected_policy"] else "eligible")
                epochs = " / ".join(_fmt(t, 2) for t in item["epoch_medians_seconds"])
                lines.append(
                    f'| {stack.get("cuda")} | {_build(stack)} | {_text(stack.get("torch"))} | {_text(item["policy"])} '
                    f'| {len(item["seeds"])} | {epochs} | {_fmt(item["median_training_seconds"], 2)} '
                    f'| {_fmt(item["quality"], 4)} | {_fmt(item["peak_reserved_bytes"]/2**30, 2)} '
                    f'| {_fmt(item["speedup_vs_default"])} | {decision} |'
                )
        lines.append("")
        for suggestion in group["runtime_recommendations"]:
            src, dst = suggestion["baseline_stack"], suggestion["fastest_observed_stack"]
            lines += [f'From CUDA {src["cuda"]} / cuDNN {_build(src)}, consider CUDA {dst["cuda"]} / '
                      f'cuDNN {_build(dst)} with {suggestion["fastest_observed_policy"]} '
                      f'({_fmt(suggestion["speedup"])}×). Verify the target environment before launch.', '']
        analysis = group["kernel_analysis"]
        graphs = analysis.get("execution_plans", [])
        if graphs:
            lines += [f'Observed {len(graphs)} distinct cuDNN graphs. '
                      f'{sum(item["config_changed"] for item in graphs)} used multiple engine configurations.', ""]
        rows = [r for r in analysis["layers"] if r["spread_us"] is not None]
        if rows:
            lines += ["Largest differences in correlated GPU time from separate profiler steps", ""]
            for row in rows[:3]:
                def label(observation):
                    variant = analysis["variants"][observation["variant_id"]]
                    return f'{variant["cudnn_build"]} {variant["policy"]} {_fmt(observation["median_device_us"], 1)} µs'
                obs = row["observations"]
                lines.append(f'- `{_text(row["layer"])}` {row["phase"]} · {label(obs[-1])} → {label(obs[0])} '
                             f'({len(row["seeds"])} matched {"seed" if len(row["seeds"]) == 1 else "seeds"})')
            lines.append("")
    return "\n".join(lines) + "\n"


def write_markdown(path: Path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown(report), encoding="utf-8")
