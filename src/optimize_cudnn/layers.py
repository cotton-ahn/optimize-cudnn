"""Compare correlated CUDA launches within one hardware and workload group."""

from __future__ import annotations

from collections import defaultdict
import json
import math
from statistics import median


def _key(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _profiles(records, policy, seeds):
    for record in records:
        if record["config"].get("policy", "default") != policy:
            continue
        trials = record.get("trial_results")
        if not isinstance(trials, list):
            continue
        for index, trial in enumerate(trials):
            if not isinstance(trial, dict):
                continue
            seed = trial.get("seed")
            if type(seed) is not int or seed not in seeds:
                continue
            # The final step lives on the record for backwards compatibility.
            profile = trial.get("profile")
            if profile is None and index == len(trials) - 1:
                profile = record.get("profile")
            if isinstance(profile, dict) and profile.get("status") == "ok" and profile.get("operation_kernels"):
                yield seed, profile


def _complete(profile):
    rows = profile["operation_kernels"]
    # Older profiles retained only their 150 hottest groups. Such sums are
    # lower bounds, and the omitted launches can differ across configurations.
    if not isinstance(rows, list) or not isinstance(profile.get("layers", {}), dict):
        return False
    if profile.get("operation_kernel_group_count", len(rows)) != len(rows):
        return False
    if not all(
        isinstance(row, dict) and isinstance(row.get("name"), str) and row.get("operator") and row.get("phase")
        and (row.get("layer") is None or isinstance(row.get("layer"), str))
        and isinstance(row.get("calls"), int) and row["calls"] > 0
        and isinstance(row.get("device_us"), (int, float))
        and math.isfinite(row["device_us"]) and row["device_us"] >= 0
        for row in rows
    ):
        return False
    calls = sum(row["calls"] for row in rows)
    return calls == profile.get("cuda_kernel_calls", calls)


def _add_step(profile, seed, variant, signatures, kernels, layers, operations):
    # Sum kernel times *within* each step before taking medians. An operator
    # may launch several compute and layout kernels, in different proportions.
    step_layers = defaultdict(list)
    step_operations = defaultdict(list)
    for row in profile["operation_kernels"]:
        layer = row.get("layer")
        context = {"layer": layer, "phase": row["phase"]}
        if layer:
            signature = _key(profile.get("layers", {}).get(layer))
            context["signature_id"] = signatures.setdefault(signature, len(signatures))
            step_layers[_key(context)].append(row)
        for key in ("operator", "input_shapes", "input_strides", "input_dtypes"):
            context[key] = row.get(key)
        step_operations[_key(context)].append(row)
    for step, groups in ((step_layers, layers), (step_operations, operations)):
        for key, rows in step.items():
            durations = defaultdict(float)
            for row in rows:
                kernel = (row["name"], bool(row.get("cudnn")))
                durations[kernels.setdefault(kernel, len(kernels))] += row["device_us"]
            groups[key][variant].append((seed, sum(row["calls"] for row in rows), durations))


def _observation(variant, samples):
    per_seed = defaultdict(list)
    calls = []
    kernel_us = defaultdict(float)
    for seed, launches, durations in samples:
        per_seed[seed].append(sum(durations.values()))
        calls.append(launches)
        for kernel, elapsed in durations.items():
            kernel_us[kernel] += elapsed
    return {
        "variant_id": variant,
        "profiled_steps": len(calls),
        "median_device_us": median(median(values) for values in per_seed.values()),
        "median_launches": median(calls),
        "kernel_ids": sorted(kernel_us, key=lambda i: (-kernel_us[i], i)),
    }


def _table(groups):
    rows = []
    for key, candidates in groups.items():
        # If one profiler fails, still compare the remaining variants for that
        # seed. Each comparison uses the same seeds for every observation.
        by_seed = defaultdict(lambda: defaultdict(list))
        for variant, samples in candidates.items():
            for sample in samples:
                by_seed[sample[0]][variant].append(sample)
        cohorts = defaultdict(list)
        for seed, available in sorted(by_seed.items()):
            cohorts[tuple(available)].append(seed)
        for variants, seeds in cohorts.items():
            observations = [
                _observation(variant, (s for seed in seeds for s in by_seed[seed][variant]))
                for variant in variants
            ]
            observations.sort(key=lambda x: (x["median_device_us"], x["variant_id"]))
            fastest = observations[0]["median_device_us"]
            slowest = observations[-1]["median_device_us"]
            comparable = len(observations) > 1
            rows.append({
                **json.loads(key),
                "seeds": seeds,
                "observations": observations,
                "spread_us": slowest - fastest if comparable else None,
                "slowest_over_fastest": slowest / fastest if comparable and fastest else None,
                "kernel_set_changed": (
                    len({frozenset(item["kernel_ids"]) for item in observations}) > 1
                    if comparable else None
                ),
            })
    return sorted(rows, key=lambda row: (
        row["spread_us"] is None, -(row["spread_us"] or 0),
        -row["observations"][-1]["median_device_us"],
    ))


def compare_layers(stacks: dict, ranked_stacks: list[dict]) -> dict:
    """Describe layer and operator changes; only full training selects a policy.

    The inputs are a group of benchmark records keyed by serialized stack
    identity and the corresponding ranked stacks from analyze_records. IDs are
    zero-based indices into the output tables, so kernel names and signatures
    are stored once even for deep models with many repeated blocks.
    """
    variants = []
    graphs = {}
    signatures = {}
    kernels = {}
    layers = defaultdict(lambda: defaultdict(list))
    operations = defaultdict(lambda: defaultdict(list))
    for stack_index, entry in enumerate(ranked_stacks):
        stack = entry["stack"]
        records = stacks[_key(stack)]
        for summary in entry["policies"]:
            policy = summary["policy"]
            variant = len(variants)
            complete = incomplete = 0
            for seed, profile in _profiles(records, policy, summary["seeds"]):
                for plan in profile.get("execution_plans", []):
                    if not isinstance(plan, dict) or not isinstance(plan.get("engine"), dict):
                        continue
                    graph = plan.get("graph")
                    if not isinstance(graph, dict) or not isinstance(plan.get("signature"), str):
                        continue
                    item = graphs.setdefault(_key(graph), {
                        "signature": plan["signature"], "graph": graph, "configurations": {},
                    })
                    engine = {k: plan["engine"][k] for k in ("engineId", "knobChoices", "smVersion")
                              if k in plan["engine"]}
                    choice = item["configurations"].setdefault(_key(engine), {
                        "engine": engine, "observations": [],
                    })
                    choice["observations"].append({"variant_id": variant, "seed": seed, "calls": plan.get("calls")})
                if not _complete(profile):
                    incomplete += 1
                    continue
                complete += 1
                _add_step(profile, seed, variant, signatures, kernels, layers, operations)
            variants.append({
                "stack_index": stack_index,
                "torch": stack.get("torch"),
                "cuda": stack.get("cuda"),
                "cudnn_build": stack.get("cudnn_build") or stack.get("cudnn_runtime"),
                "policy": policy,
                "quality_pass_vs_own_default": summary["quality_pass"],
                "trials": summary["trials"],
                "profiled_steps": complete,
                "incomplete_steps_excluded": incomplete,
            })
    return {
        "scope": "Diagnostic sums of correlated CUDA kernel durations per profiled step. "
                 "Layers exclude child modules. Compare full training separately.",
        "variants": variants,
        "execution_plans": [
            {**item, "configurations": list(item["configurations"].values()),
             "config_changed": len(item["configurations"]) > 1}
            for item in graphs.values()
        ],
        "signatures": [json.loads(key) for key in signatures],
        "kernels": [{"name": name, "cudnn": cudnn} for name, cudnn in kernels],
        "layers": _table(layers),
        "operations": _table(operations),
    }
