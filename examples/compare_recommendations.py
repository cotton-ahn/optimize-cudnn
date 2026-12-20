"""Compare frozen recommendations on a new model before full training.

    python -m examples.compare_recommendations --baseline new.json --candidates candidates.json \
        --database steps.sqlite3 --output-dir runs/compare

Without --database this measures the operation-only controls. Use the original
candidate file for engine-finalist when training the winning combination.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from random import Random

from optimize_cudnn.benchmark import BenchmarkConfig, _cuda_budget
from optimize_cudnn.engine_search import _race, decisions, operation_descriptor
from optimize_cudnn.engine_suite import _capture
from optimize_cudnn.frontend import TIMING_METHOD
from optimize_cudnn.profiles import write_json
from optimize_cudnn.replay import _entries, enable
from optimize_cudnn.search_timer import make_timer
from optimize_cudnn.transfer import rank
from .measurement_database import single_switches


def proposals(ops, scores=()):
    """Predeclare controls and learned subsets. Duplicate subsets are timed just once."""
    n = len(ops)
    if not n:
        raise ValueError("No matching eligible substitutions")
    indices = list(range(n))
    combos = {"default": [], "all": indices}
    for mode in sorted({op["direction"] for op in ops}):
        combos[mode] = [i for i, op in enumerate(ops) if op["direction"] == mode]

    def prefixes(name, ordered):
        for key, size in (("1", 1), ("2", 2), ("25pct", math.ceil(n / 4)), ("50pct", math.ceil(n / 2))):
            combos[f"{name}/{key}"] = sorted(ordered[:size])

    prefixes("operator", indices)
    if scores:
        positions = {op["signature"]: i for i, op in enumerate(ops)}
        if len(scores) != n or {r["signature"] for r in scores} != set(positions):
            raise ValueError("Missing prediction or unknown operation")
        order = [positions[s["signature"]] for s in scores]
        prefixes("predicted", order)
        combos["predicted/positive"] = sorted(i for i, row in zip(order, scores) if row["predicted_log_speedup"] > 0)
    return combos


def prepare(args):
    baseline = json.loads(args.baseline.read_text())
    stack, workload = baseline["stack"], baseline["config"]
    if workload.get("policy") != "default" or workload.get("search"):
        raise ValueError("Supply a warmed default engine-capture baseline")
    candidate_data = json.loads(args.candidates.read_text())
    if candidate_data.get("timing_method") != TIMING_METHOD:
        raise ValueError("Expected validated CUDA Graph timings")
    plans = {r["signature"]: r for r in _capture(args.baseline, target=stack)}
    records = _entries([args.candidates], stack, 1., args.workspace_mib * 2**20)
    def descriptor(sig):
        return operation_descriptor(dict(records[sig], calls=plans[sig]["calls"]))

    ops = [descriptor(s) for s in records if s in plans and records[s]["baseline"] == plans[s]["engine"]]
    ops.sort(key=lambda op: ((op["candidate_ms"] - op["baseline_ms"]) * op["calls"], op["signature"]))
    exclude = sorted(set(args.exclude_model + [workload["model"]]))
    training = []
    if args.database:
        training = [r for r in single_switches(args.database, stack, exclude)
                    if r["precision"] == workload["precision"]]
        if not training:
            raise ValueError("No eligible single substitutions from other models on this runtime")
    scores = rank(training, ops) if training else []
    combos = proposals(ops, scores)
    config = BenchmarkConfig(model=workload["model"], plugin=workload.get("plugin"),
                             batch_size=workload["batch_size"], shape=tuple(workload["shape"]),
                             precision=workload["precision"], trials=args.trials, epochs=3, seed=args.seed,
                             max_vram_fraction=workload["max_vram_fraction"], workers=args.workers,
                             data_dir=args.data_dir, cache_dir=args.cache_dir)
    config.validate()
    settings = dict(strategy="transfer", workload=config.record(), search_only=True,
                    search=dict(steps=args.steps, warmup=args.warmup, pairs=args.pairs),
                    candidates=str(args.candidates), baseline=str(args.baseline), output_dir=str(args.output_dir),
                    workspace_mib=args.workspace_mib, min_training_speedup=1., quality_tolerance=.01)
    manifest = dict(operations=ops, stack=stack, combinations=combos, scores=scores, excluded_models=exclude,
                    coverage=candidate_data.get("summary", {}).get("coverage"),
                    omitted=sorted(set(records) - {op["signature"] for op in ops}),
                    source_runs=dict(Counter(r["run"] for r in training)),
                    source_models=dict(Counter(r["model"] for r in training)),
                    target_fingerprint=workload["model_fingerprint"], target_dataset=workload["dataset"])
    return config, settings, manifest, records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--exclude-model", action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1750)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--workspace-mib", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--pairs", type=int, default=5)
    args = parser.parse_args(argv)
    if min(args.pairs, args.steps, args.warmup, args.workspace_mib) < 1:
        parser.error("Expected positive timing and workspace parameters")
    folder = args.output_dir
    config, settings, manifest, records = prepare(args)
    ops = manifest["operations"]
    states = {frozenset(s) for s in manifest["combinations"].values()}
    folder.mkdir(parents=True, exist_ok=False)
    # Freeze the training set and all proposed combinations before any target model timing.
    write_json(folder / "request.json", settings)
    write_json(folder / "operations.json", manifest)
    print(f"{len(ops)} switches, {len(states)} distinct combinations, training {manifest['source_models']}", flush=True)
    session = enable(args.candidates, device=config.device, max_workspace_bytes=args.workspace_mib * 2**20)
    try:
        if session.stack != manifest["stack"] or session.records != records:
            raise ValueError("Changed runtime or candidate file")
        with session.torch.cuda.device(session.device), _cuda_budget(
                session.torch, session.device, config.max_vram_fraction, {}):
            timer = make_timer(session, config, warmup=args.warmup, steps=args.steps)
            timer(frozenset())
            calls = 0

            def measure(state):
                nonlocal calls
                ms = timer(frozenset(ops[i]["signature"] for i in state))
                calls += 1
                if calls % (2 * len(states)) == 0:
                    print(f"Paired blocks {calls // (2 * len(states))}/{args.pairs}", flush=True)
                return ms

            ranked, race = _race(states, measure, Random(args.seed), args.pairs)
    finally:
        session.close()
    event = dict(stage="final", ranked=[sorted(s) for s in ranked], **race)
    with (folder / "tree.jsonl").open("x") as f:
        f.write(json.dumps(event, allow_nan=False) + "\n")
    selected = sorted(next(s for s in ranked if s))
    times = {tuple(n["active"]): n["step_ms"] for n in race["nodes"]}
    summary = dict(selected=selected, default_ms=times[()], candidate_ms=times[tuple(selected)],
                   all_ms=times[tuple(range(len(ops)))], default_won=not ranked[0],
                   step_speedup=times[()] / times[tuple(selected)], finalists=len(states),
                   by_name_ms={k: times[tuple(v)] for k, v in manifest["combinations"].items()})
    write_json(folder / "decisions.json", decisions(ops, [event], selected))
    write_json(folder / "screened.json", dict(schema_version=1, stack=manifest["stack"], stage="tree",
                                              summary=summary, timing_method=TIMING_METHOD,
                                              results=[dict(records[ops[i]["signature"]], calls=ops[i]["calls"])
                                                       for i in selected]))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
