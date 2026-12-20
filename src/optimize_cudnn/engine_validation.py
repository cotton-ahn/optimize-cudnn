"""Verify GPU timing candidates at the operator, layer and training levels."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import replace
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

from .benchmark import BenchmarkConfig, _cuda_budget
from .engine_tuning import _config
from .frontend import TIMING_METHOD
from .profiles import write_json
from .runtime import stack_key
from .search_roots import ROOT_NAMES


SEARCH_STRATEGIES = ("tree", "forest", "sparse")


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
    cmd.add_argument("--strategy", choices=("screen", *SEARCH_STRATEGIES), default="screen",
                     help="Operator checks, a single beam, independent beams plus small subsets, or subsets alone")
    tree = cmd.add_argument_group("whole-model tree search")
    tree.add_argument("--beam-width", type=_positive, default=3, help="Number of distinct combinations to retain")
    tree.add_argument("--passes", type=_positive, default=2, help="Sweeps through eligible operations, reversing each pass")
    tree.add_argument("--step-warmup", type=_positive, default=3, help="Untimed steps per measurement block")
    tree.add_argument("--step-count", type=_positive, default=12, help="Timed training steps per block")
    tree.add_argument("--step-pairs", type=_positive, default=2, help="Mirrored block pairs per combination at each fork")
    tree.add_argument("--recheck-pairs", type=int, default=2,
                      help="Extra pairs if the two measurement orders disagree on survivors (0 disables)")
    tree.add_argument("--search-only", action="store_true", help="Stop before independent training validation")
    tree.add_argument("--resume-tree", action="store_true", help="Resume an interrupted tree before the finalist comparison")
    group = cmd.add_argument_group("forest and sparse search")
    group.add_argument("--max-swaps", type=int, help="Enumerate all subsets up to this size (default 2, 0 for beams only)")
    group.add_argument("--sparse-group", type=_positive, help="Subsets per fresh default measurement (default 8)")
    group.add_argument("--roots", nargs="+", choices=ROOT_NAMES, help="Independent starting points for forest")
    group.add_argument("--prior", type=Path, help="Accepted validated.json for the prior starting point")
    group.add_argument("--search-seed", type=int, help="Randomize search separately from the training seed")
    cmd.set_defaults(handler=_run)

    for name, help_text in (("engine-ablate", "Check single engine changes around a tree challenger"),
                            ("engine-rerank", "Remeasure all finalists and default on another training batch")):
        audit = commands.add_parser(name, help=help_text)
        audit.add_argument("--validation-dir", required=True, type=Path)
        audit.add_argument("--output", required=True, type=Path)
        audit.add_argument("--seed", type=int, help="Default: next seed after training validation")
        audit.add_argument("--step-warmup", type=_positive, default=3)
        audit.add_argument("--step-count", type=_positive, default=12)
        audit.add_argument("--step-pairs", type=_positive, default=5)
        audit.set_defaults(handler=_ablate, rerank=name == "engine-rerank")

    finalist = commands.add_parser("engine-finalist", help="Train a different combination from a completed tree")
    finalist.add_argument("--validation-dir", required=True, type=Path)
    finalist.add_argument("--output-dir", required=True, type=Path)
    choice = finalist.add_mutually_exclusive_group()
    choice.add_argument("--rank", type=_positive, help="Rank among nonempty finalist combinations (default 2)")
    choice.add_argument("--operations", nargs="+", type=int, help="Use these zero-based operation indices from this run")
    choice.add_argument("--from-ablation", nargs="+", type=Path, help="Require repeated wins in each supplied audit")
    finalist.add_argument("--win-fraction", type=_fraction, default=.8, help="Minimum fraction of faster pairs per audit")
    finalist.add_argument("--seed", type=int, help="First training seed (default: reuse the original training seeds)")
    finalist.set_defaults(handler=_finalist)


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _workload(request):
    settings = dict(request["workload"])
    for key in ("data_dir", "cache_dir"):
        if settings.get(key):
            settings[key] = Path(settings[key])
    settings["shape"] = tuple(settings["shape"])
    return BenchmarkConfig(**settings)


def _tree_inputs(folder):
    request = _load(folder / "request.json")
    screened = _load(folder / "screened.json")
    if screened.get("stage") != "tree" or request.get("strategy") not in (*SEARCH_STRATEGIES, "transfer"):
        raise ValueError("Expected a completed tree search")
    return request, screened, _load(folder / "operations.json")["operations"]


def _operation_record(records, op):
    row = records.get(op["signature"])
    if (not row or row["baseline"] != op["baseline"] or row["recipe"]["engine_id"] != op["engine_id"]
            or row["recipe"]["knobs"] != op["knobs"]
            or ("workspace_bytes" in op and row["recipe"]["workspace_bytes"] != op["workspace_bytes"])):
        raise ValueError("Tree operation differs from the candidate file")
    # A recipe can come from a different model with the same graph but fewer
    # invocations. Preserve the receiving model's count when exporting it.
    return dict(row, calls=op["calls"]) if "calls" in op else row


def _last_race(folder):
    with (folder / "tree.jsonl").open(encoding="utf-8") as history:
        tail = deque(history, maxlen=1)
    if not tail or (race := json.loads(tail[0])).get("stage") != "final":
        raise ValueError("Missing the final race")
    return race


def _finalist(args):
    """Test a runner-up or an explicit subset in fresh training processes."""
    return _train(*_prepare_finalist(args))


def _prepare_finalist(args):
    """Freeze one selection and its provenance before launching training."""
    from .engine_search import confirmed_operations, decisions
    from .replay import _entries

    source, folder = args.validation_dir, args.output_dir
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Choose an empty output directory for finalist training")
    request, screened, operations = _tree_inputs(source)
    rank = None
    if args.operations is not None or args.from_ablation:
        if args.from_ablation:
            reports = [_load(p) for p in args.from_ablation]
            selected_sigs = {r["signature"] for r in screened["results"]}
            active = confirmed_operations(operations, selected_sigs, reports, args.win_fraction)
            request["ablation_seeds"] = [r["seed"] for r in reports]
            request["win_fraction"] = args.win_fraction
        else:
            active = sorted(args.operations)
        # A custom set may never have appeared in the final comparison.
        # Do not attribute a previous finalist's timings to it.
        screened["summary"] = dict(selected=active, explicit_operations=True)
    else:
        rank = args.rank or 2
        last = _last_race(source)
        finalists = [s for s in last.get("ranked", []) if s]
        if not 1 <= rank <= len(finalists):
            raise ValueError(f"Available nonempty finalists: {len(finalists)}")
        active = finalists[rank - 1]
        elapsed = next(n["step_ms"] for n in last["nodes"] if n["active"] == active)
        summary = screened["summary"]
        summary.update(selected=active, candidate_ms=elapsed, step_speedup=summary["default_ms"] / elapsed,
                       finalist_rank=rank)
    if sorted(set(active)) != active or active[0] < 0 or active[-1] >= len(operations):
        raise ValueError("Invalid finalist operation indices")
    records = _entries([request["candidates"]], screened["stack"], 1., request["workspace_mib"] * 2**20)
    selected = [_operation_record(records, operations[i]) for i in active]
    screened["results"] = selected
    if args.seed is not None:
        request.setdefault("search_workload_seed", request["workload"]["seed"])
        request["workload"]["seed"] = args.seed
        _workload(request).validate()
    folder.mkdir(parents=True, exist_ok=True)
    request.update(output_dir=str(folder), search_only=False, finalist_source=str(source), finalist_rank=rank)
    write_json(folder / "request.json", request)
    write_json(folder / "screened.json", screened)
    for name in ("operations.json", "tree.jsonl"):
        shutil.copyfile(source / name, folder / name)
    with (folder / "tree.jsonl").open(encoding="utf-8") as history:
        write_json(folder / "decisions.json", decisions(operations, map(json.loads, history), active))
    return request, screened


def _ablate(args):
    from .engine_search import audit_swaps, rerank_finalists
    from .replay import enable
    from .search_timer import make_timer

    if args.output.exists():
        raise ValueError("Choose a new output for this measurement")
    folder = args.validation_dir
    request, profile, operations = _tree_inputs(folder)
    config = _workload(request)
    seed = (config.seed + config.trials) % 2**32 if args.seed is None else args.seed
    config = replace(config, seed=seed, trials=1)
    config.validate()
    session = enable(request["candidates"], device=config.device,
                     max_workspace_bytes=request["workspace_mib"] * 2**20)
    try:
        selected = frozenset(r["signature"] for r in profile["results"])
        if profile["stack"] != session.stack or any(session.records.get(r["signature"]) != r for r in profile["results"]):
            raise ValueError("Candidate file has changed since the tree run")
        for op in operations:
            _operation_record(session.records, op)
        with session.torch.cuda.device(session.device), _cuda_budget(
                session.torch, session.device, config.max_vram_fraction, {}):
            timer = make_timer(session, config, warmup=args.step_warmup, steps=args.step_count)
            timer(selected)
            if args.rerank:
                result = rerank_finalists(operations, _last_race(folder), timer,
                                          seed=config.seed, pairs=args.step_pairs)
                write_json(args.output, dict(stage="rerank", seed=config.seed, steps=args.step_count,
                                             warmup=args.step_warmup, pairs=args.step_pairs, stack=session.stack,
                                             operations=operations, **result))
                print(f"Remeasured {len(result['ranked'])} combinations including default. Results: {args.output}")
                return 0
            rows = audit_swaps([op["signature"] for op in operations], selected, timer,
                               seed=config.seed, pairs=args.step_pairs)
        write_json(args.output, dict(stage="ablation", seed=config.seed, challenger=sorted(selected), steps=args.step_count,
                                     warmup=args.step_warmup, pairs=args.step_pairs, results=rows))
        print(f"Checked {len(rows)} switches around the challenger. Results: {args.output}")
    finally:
        session.close()
    return 0


def _screen(request):
    from .replay import enable
    from .operator_check import check_operator
    from .model_check import check_model

    config = _workload(request)
    folder = Path(request["output_dir"])
    session = enable(request["candidates"], device=config.device,
                     max_workspace_bytes=request["workspace_mib"] * 2**20)
    trials = []
    try:
        with session.torch.cuda.device(session.device), _cuda_budget(
                session.torch, session.device, config.max_vram_fraction, {}):
            if request.get("strategy") in SEARCH_STRATEGIES:
                from .engine_search import screen_tree
                screen_tree(session, config, folder, **request["search"])
                return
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


def _forest_settings(args):
    if args.strategy not in ("forest", "sparse"):
        if any(v is not None for v in (args.max_swaps, args.sparse_group, args.roots, args.prior, args.search_seed)):
            raise ValueError("Subset and multi-start options require --strategy forest or sparse")
        return None
    limit = 2 if args.max_swaps is None else args.max_swaps
    seed = args.seed if args.search_seed is None else args.search_seed
    if limit < 0 or seed < 0 or (args.strategy == "sparse" and not limit):
        raise ValueError("Expected a nonnegative search seed and swap limit (at least 1 for sparse)")
    if args.strategy == "sparse" and (args.roots or args.prior):
        raise ValueError("--roots and --prior require --strategy forest")
    if args.roots and ("prior" in args.roots) != bool(args.prior):
        raise ValueError("Use the prior root together with --prior")
    if args.prior and not args.prior.is_file():
        raise ValueError("Missing prior validation file")
    return dict(max_swaps=limit, group_size=args.sparse_group or 8, seed=seed,
                names=[] if args.strategy == "sparse" else args.roots,
                prior_path=str(args.prior) if args.prior else None)


def _run(args):
    if args.search_only and args.strategy not in SEARCH_STRATEGIES:
        raise ValueError("--search-only requires --strategy tree, forest or sparse")
    forest = _forest_settings(args)
    if args.recheck_pairs < 0:
        raise ValueError("--recheck-pairs cannot be negative")
    if (any(not math.isfinite(x) or x < 1 for x in (args.min_speedup, args.min_training_speedup))
            or not 0 <= args.quality_tolerance <= 1 or min(args.model_rounds, args.operator_rounds) < 2):
        raise ValueError("Expected at least two rounds, speedups >= 1 and quality tolerance in [0,1]")
    source = _load(args.candidates)
    if source.get("timing_method") != TIMING_METHOD:
        raise ValueError("Remeasure candidates with CUDA Graph timing before validation")
    config = BenchmarkConfig(**{k: v for k, v in vars(args).items() if k in BenchmarkConfig.__dataclass_fields__})
    config.validate()
    folder = args.output_dir
    if not args.resume_tree and folder.exists() and any(folder.iterdir()):
        raise ValueError("Select a fresh validation directory to preserve previous results")
    folder.mkdir(parents=True, exist_ok=True)
    settings = dict(workload=config.record(), candidates=str(args.candidates), output_dir=str(folder),
                    workspace_mib=args.workspace_mib, operator_rounds=args.operator_rounds,
                    operator_repeats=args.operator_repeats, model_rounds=args.model_rounds,
                    min_speedup=args.min_speedup, min_training_speedup=args.min_training_speedup,
                    quality_tolerance=args.quality_tolerance, strategy=args.strategy, search_only=args.search_only)
    if args.strategy in SEARCH_STRATEGIES:
        settings["search"] = dict(width=args.beam_width, passes=args.passes, warmup=args.step_warmup,
                                  steps=args.step_count, pairs=args.step_pairs, recheck=args.recheck_pairs)
        if forest:
            settings["search"]["forest"] = forest
    request = folder / "request.json"
    if args.resume_tree:
        if (args.strategy not in SEARCH_STRATEGIES or not request.is_file() or _load(request) != settings
                or not (folder / "tree.jsonl").is_file() or (folder / "screened.json").exists()):
            raise ValueError("Resume requires the original tree parameters and an unfinished branch log")
    else:
        write_json(request, settings)
    # Fresh processes keep model profiling, cached plans, and search allocations
    # out of both training runs. Neither arm inherits a warmed model.
    _child([sys.executable, "-m", "optimize_cudnn.engine_validation", str(request)], folder)
    screened = _load(folder / "screened.json")
    if args.search_only:
        print(json.dumps(dict(stage="search_only", summary=screened["summary"])))
        return 0
    return _train(settings, screened)


def _child(cmd, folder):
    if subprocess.run(cmd).returncode:
        raise RuntimeError(f"Validation subprocess failed. See records in {folder}")


def _train_pair(settings, screened, i, *, launch=None):
    """Measure both arms on one device using the original trial order."""
    folder = Path(settings["output_dir"])
    profile = folder / "screened.json"
    config = _workload(settings)
    config.validate()
    if not 0 <= i < config.trials:
        raise ValueError("Training pair index outside the requested trials")
    signatures = [r["signature"] for r in screened["results"]]
    cfg = dict(config.record(), seed=config.seed + i, trials=1)
    records = {}
    order = ("candidate", "baseline") if i % 4 in (1, 2) else ("baseline", "candidate")
    for arm in order:
        out = folder / f"{cfg['seed']}-{arm}.json"
        print(f"Training {config.model} seed {cfg['seed']} {arm}", flush=True)
        cmd = _training_args(cfg, out, profile if arm == "candidate" else None, settings["workspace_mib"])
        (launch or _child)(cmd, folder)
        records[arm] = _load(out)
    pair = _pair(records["baseline"], records["candidate"], screened["stack"], signatures, cfg,
                 settings["min_training_speedup"], settings["quality_tolerance"])
    pair["first_arm"] = order[0]
    return pair


def _train(settings, screened):
    folder = Path(settings["output_dir"])
    config = _workload(settings)
    config.validate()
    pairs = []
    if screened["results"]:
        for i in range(config.trials):
            pairs.append(_train_pair(settings, screened, i))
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
    if screened.get("stage") == "tree":
        summary["challenger_indices"] = screened["summary"]["selected"]
    if pairs:
        # Later epochs describe repeated training. The first epoch includes
        # real updates too, so its duration is not a setup-time estimate.
        def totals(start):
            a, b = (sum(sum(p[key][start:]) for p in pairs)
                    for key in ("baseline_epochs", "candidate_epochs"))
            return dict(baseline_seconds=a, candidate_seconds=b, time_change_pct=100 * (b / a - 1))

        summary["all_epochs"] = totals(0)
        if len(pairs[0]["baseline_epochs"]) > 1:
            summary["after_first_epoch"] = totals(1)
    write_json(folder / "validated.json", dict(screened, stage="training", summary=summary,
                                               results=screened["results"] if accepted else []))
    return summary


if __name__ == "__main__":
    _screen(_load(Path(sys.argv[1])))
