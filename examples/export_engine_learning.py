"""Export paired whole-model measurements as JSON Lines, without a GPU.

    python examples/export_engine_learning.py runs/a runs/b --output comparisons.jsonl

Use features for prediction and group held-out runs by model family, including
related model variants. Keep timings, source identifiers and targets out of the
predictors. Positive log_speedup means faster. Each row compares adding *all*
listed switches to the fixed context. A combination is one example. Repeated
blocks and rows sharing a control are correlated. Train separate estimators for
step and training time. Neither label implies an approved configuration.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median


def _operations(folder, manifest):
    # Early manifests lacked tensor dimensions. Use the baseline by exact
    # signature. Enriching only screened operations leaks the search outcome.
    graphs = {}
    baseline = next(iter(sorted(folder.glob("*-baseline.json"))), None)
    if baseline:
        profile = json.loads(baseline.read_text()).get("profile") or {}
        graphs.update((p["signature"], p["graph"]) for p in profile.get("execution_plans", []))
    for op in manifest["operations"]:
        # Explicit whitelist excludes timings used to prioritize the search.
        result = {k: op[k] for k in ("signature", "direction", "baseline", "engine_id", "knobs")}
        result["tensors"] = op.get("tensors")
        result["workspace_bytes"] = op.get("workspace_bytes")
        graph = graphs.get(op["signature"])
        if graph:
            node, = graph["nodes"]
            tensors = {t["name"]: t for t in graph["tensors"]}
            keys = ("X", "W", "Y", "dX", "dW", "dY")
            result["tensors"] = {k: tensors[node[k]]["dim"] for k in keys if k in node}
            result["layout"] = {k: tensors[node[k]]["stride"] for k in keys if k in node}
            result["convolution"] = {k: node[k] for k in ("stride", "dilation", "pad")}
        yield result


def _contrast(off, on, *, training=False):
    """Use the two mirrored blocks together, keeping raw times for reanalysis."""
    if (not off or len(off) != len(on) or (not training and len(off) % 2)
            or any(not math.isfinite(t) or t <= 0 for t in off + on)):
        raise ValueError("Expected paired finite positive timings")
    size = len(off) if training else 2
    ratios = [math.log(sum(off[i:i + size]) / sum(on[i:i + size])) for i in range(0, len(off), size)]
    score = median(ratios)
    return dict(scope="training" if training else "step",
                timings=dict(unit="epoch_s" if training else "block_ms_per_step", off=off, on=on),
                target=dict(log_speedup=score, faster=score > 0, wins=sum(v > 0 for v in ratios),
                            comparisons=len(ratios)))


def rows(folder):
    def load(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    request, manifest, screened = map(load, ("request.json", "operations.json", "screened.json"))
    strategy = request["strategy"]
    if strategy not in {"tree", "forest", "sparse", "transfer"} or screened["stage"] != "tree":
        raise ValueError("Expected tree, forest or sparse search results")
    config = request["workload"]
    stack = screened["stack"]
    if manifest.get("stack", stack) != stack:
        raise ValueError("Mismatched runtime stacks")
    operations = list(_operations(folder, manifest))
    signatures = [op["signature"] for op in operations]
    if len(set(signatures)) != len(operations):
        raise ValueError("Duplicate signatures")

    def state(active):
        if (len(set(active)) != len(active)
                or any(type(i) is not int or not 0 <= i < len(operations) for i in active)):
            raise ValueError("Invalid operation indices")
        return frozenset(active)

    selected = state(screened["summary"]["selected"])
    if not selected or {signatures[i] for i in selected} != {r["signature"] for r in screened["results"]}:
        raise ValueError("Search and challenger differ")
    workload = {k: config[k] for k in ("model", "shape", "batch_size", "precision")}

    def row(fixed, added, source, comparison):
        features = dict(**workload, stack=stack, workspace_mib=request.get("workspace_mib"),
                        other_swaps=dict(Counter(operations[i]["direction"] for i in fixed)),
                        added=[operations[i] for i in sorted(added)])
        return dict(model_group=config["model"], features=features, **comparison,
                    source=dict(run=str(folder), strategy=strategy, fixed=sorted(fixed),
                                added=sorted(added), **source))

    empty = frozenset()
    search_seed = request.get("search_workload_seed", config["seed"])
    with (folder / "tree.jsonl").open(encoding="utf-8") as history:
        for line, record in enumerate(history, 1):
            # A finalist directory copies the original log verbatim. Include
            # the source directory explicitly to export those comparisons.
            if request.get("finalist_source"):
                break
            event = json.loads(record)
            source = dict(file="tree.jsonl", line=line, seed=search_seed,
                          steps=request["search"]["steps"], warmup=request["search"]["warmup"])
            source["search_seed"] = request["search"].get("forest", {}).get("seed", search_seed)
            source.update({k: event[k] for k in ("stage", "root", "sweep", "swaps") if k in event})
            times = {state(n["active"]): n["blocks_ms"] for n in event["nodes"]}
            if not times or len(times) != len(event["nodes"]):
                raise ValueError("Missing or duplicate race states")
            if any(len(t) != 2 * len(event["orders"]) for t in times.values()):
                raise ValueError("Missing paired race timings")
            if event["stage"] == "branch":
                change = state([event["operation"]])
                for active in times:
                    if (active ^ change) not in times:
                        raise ValueError("Incomplete branch comparison")
                    if active.isdisjoint(change):
                        yield row(active, change, source, _contrast(times[active], times[active | change]))
            elif event["stage"] in {"sparse", "final"} and empty in times:
                for active in times:
                    if active:
                        yield row(empty, active, source, _contrast(times[empty], times[active]))
            else:
                raise ValueError("Unknown race or missing default control")

    for path in sorted(folder.glob("ablation*.json")):
        audit = load(path.name)
        if (audit["stage"] != "ablation" or ("challenger" in audit and
                set(audit["challenger"]) != {signatures[i] for i in selected})):
            raise ValueError("Mismatched ablation")
        source = dict(file=path.name, stage="ablation", seed=audit["seed"],
                      steps=audit["steps"], warmup=audit["warmup"])
        if "selection" in audit:
            source["selection"] = audit["selection"]
        for item in audit["results"]:
            i = item["operation"]
            change = state([i])
            if item["signature"] != signatures[i] or item["in_challenger"] != (i in selected):
                raise ValueError("Ablation and challenger differ")
            if len(item["off_ms"]) != 2 * audit["pairs"]:
                raise ValueError("Missing paired ablation timings")
            yield row(selected - change, change, source, _contrast(item["off_ms"], item["on_ms"]))

    if (folder / "pairs.json").exists():
        for pair in load("pairs.json"):
            if "incomplete_replay" in pair["reasons"] or pair["failures"] or not pair["executions"]:
                continue
            comparison = _contrast(pair["baseline_epochs"], pair["candidate_epochs"], training=True)
            comparison["target"].update(metric=pair["metric"], baseline_metric=pair["baseline_metric"],
                                        candidate_metric=pair["candidate_metric"], reasons=pair["reasons"])
            source = dict(file="pairs.json", stage="training", seed=pair["seed"], first_arm=pair["first_arm"])
            yield row(empty, selected, source, comparison)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if len({path.resolve() for path in args.run_dirs}) != len(args.run_dirs):
        parser.error("Duplicate run directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    stream = args.output.open("x", encoding="utf-8")
    try:
        with stream:
            for folder in args.run_dirs:
                for item in rows(folder):
                    stream.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")
                    counts[item["source"]["stage"]] += 1
    except BaseException:
        args.output.unlink(missing_ok=True)
        raise
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
