"""Command-line entry points for benchmarking, planning and applying profiles."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
import runpy
import sys
from pathlib import Path

from .profiles import activate_profile, adaptive, analyze_records, load_records, write_json
from .runtime import POLICIES, get_stack


def _shape(value: str) -> tuple[int, ...]:
    try:
        fields = tuple(int(item) for item in value.lower().split("x"))
        if not fields or min(fields) < 1:
            raise ValueError
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use positive dimensions such as 64x64 or 128") from exc
    return fields


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Must be at least 1")
    return number


def _fraction(value: str) -> float:
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("Must be in (0, 1]")
    return number


def _print_json(value):
    print(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))


def _emit(value, output: Path | None):
    if output:
        write_json(output, value)
    else:
        _print_json(value)


def _bench_parser(parser, *, suite=False):
    if suite:
        parser.add_argument("--model", action="append", help="Repeat to select multiple workload names")
        parser.add_argument("--shape", action="append", type=_shape, help="Repeat with one model for custom shapes")
        parser.add_argument("--batch-size", action="append", type=_positive, help="Repeat for custom batch sizes")
        parser.add_argument("--policy", action="append", choices=POLICIES, help="Repeat to select policies")
        parser.add_argument("--devices", nargs="+", default=["cuda:0"], help="One worker process at a time per GPU")
        parser.add_argument("--output-dir", type=Path, required=True)
        parser.add_argument("--resume", action="store_true", help="Keep previous successful cases for this runtime")
    else:
        parser.add_argument("--model", required=True)
        parser.add_argument("--shape", type=_shape, required=True)
        parser.add_argument("--batch-size", type=_positive, required=True)
        parser.add_argument("--policy", choices=POLICIES, default="default")
        parser.add_argument("--device", default="cuda:0")
        parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=_positive, default=3)
    parser.add_argument("--trials", type=_positive, default=2 if suite else 1)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument("--max-vram-fraction", type=_fraction, default=0.85)
    parser.add_argument("--train-limit", type=_positive)
    parser.add_argument("--eval-limit", type=_positive)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--plugin", help="Python workload factory as module:callable")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--engine-trace", action="store_true", help="Record actual cuDNN 9 execution plans on Linux")
    parser.add_argument("--no-profile", dest="profile", action="store_false")
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--cuda-step-timing", action="store_true", help="Also measure elapsed GPU stream time per training step")
    parser.set_defaults(profile=True)


def _engine_options(parser):
    parser.add_argument("--engine-db", type=Path, action="append", help="Local engine-tune JSON. Repeat to combine.")
    parser.add_argument("--engine-min-speedup", type=float, default=1.0)
    parser.add_argument("--workspace-mib", type=_positive, default=64)


def _enable(args):
    from .replay import enable
    return enable(args.engine_db, device=args.device, min_speedup=args.engine_min_speedup,
                  max_workspace_bytes=args.workspace_mib * 1024**2)


@contextmanager
def _script_session(args):
    if args.command == "engine-run":
        if args.stats and any(args.stats.resolve() == p.resolve() for p in args.engine_db or []):
            raise ValueError("Use a separate --stats file for replay counts")
        session = _enable(args)
        try:
            yield "engine-replay"
        finally:
            session.close()
            stats = session.stats()
            if args.stats:
                write_json(args.stats, stats)
            print(f"Engine replay executions {stats['executions']}, failures {stats['failures']}", file=sys.stderr)
    else:
        with adaptive(model=args.model, shape=args.shape, batch_size=args.batch_size, precision=args.precision,
                      device=args.device, plugin=args.plugin, profile=args.profile_file) as policy:
            yield policy


def _bench(args):
    from .benchmark import BenchmarkConfig, run_benchmark

    config = BenchmarkConfig(**{k: v for k, v in vars(args).items() if k in BenchmarkConfig.__dataclass_fields__})
    if args.engine_db and args.output and any(args.output.resolve() == p.resolve() for p in args.engine_db):
        raise ValueError("Use a separate --output file for the benchmark")
    if args.engine_db and config.policy != "default":
        raise ValueError("Use a separate process for policy benchmarks and engine replay")
    session = _enable(args) if args.engine_db else None
    try:
        record = run_benchmark(config)
    finally:
        if session:
            session.close()
    if session:
        record["config"]["policy"] = "engine-replay"
        record["replay"] = session.stats()
    _emit(record, args.output)
    return int(record["status"] == "error")


def _child_args(args) -> list[str]:
    options = (
        "data_dir", "cache_dir", "epochs", "trials", "seed", "precision", "max_vram_fraction",
        "train_limit", "eval_limit", "workers", "plugin",
    )
    result = []
    for key in options:
        value = getattr(args, key)
        if value is not None:
            result.extend([f"--{key.replace('_', '-')}", str(value)])
    if args.download:
        result.append("--download")
    if args.cuda_step_timing:
        result.append("--cuda-step-timing")
    if args.engine_trace:
        result.append("--engine-trace")
    if not args.profile:
        result.append("--no-profile")
    return result


def _suite(args):
    from .suite import run_suite

    summary = run_suite(args, _child_args)
    _print_json(summary)
    return int(bool(summary["statuses"].get("error")) or not summary["statuses"].get("ok"))


def _tune(args):
    from .report import write_markdown
    from .suite import run_suite

    if args.epochs != 3 or args.trials < 2 or args.train_limit or args.eval_limit:
        raise ValueError("tune uses three full epochs and at least two seeds. For screening use suite.")
    if not args.model:
        raise ValueError("Select a --model to tune. Use suite for the full default grid.")
    if not args.profile and any(p.startswith("heuristic-") for p in args.policy or []):
        raise ValueError("Tuning a native heuristic requires profiling for engine verification")
    summary = run_suite(args, _child_args)
    report, profile = analyze_records(load_records(summary["files"]))
    write_json(args.output_dir / "report.json", report)
    write_markdown(args.output_dir / "summary.md", report)
    write_json(args.output_dir / "profile.json", profile)
    if args.activate:
        activate_profile(report, profile)
    _print_json({**summary, "selected": [entry["policy"] for entry in profile["entries"]],
                 "report": str(args.output_dir / "summary.md")})
    return int(bool(summary["statuses"].get("error")) or not summary["statuses"].get("ok"))


def _run(args):
    command = args.script
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise ValueError("Provide a Python script path or -m followed by a module")
    if getattr(args, "matrix_manifest", None):
        from .matrix import launch_runtime

        runtime_args = [
            "--model", args.model, "--shape", "x".join(map(str, args.shape)),
            "--batch-size", str(args.batch_size), "--precision", args.precision, "--device", args.device,
        ]
        if args.plugin:
            runtime_args.extend(["--plugin", args.plugin])
        if args.profile_file:
            runtime_args.extend(["--profile-file", str(args.profile_file.resolve())])
        return launch_runtime(args.matrix_manifest, args.matrix_cell, [*runtime_args, "--", *command])

    original_argv, original_path = sys.argv.copy(), sys.path.copy()
    try:
        sys.argv[:] = command
        with _script_session(args) as policy:
            print(f"optimize-cudnn policy {policy}", file=sys.stderr)
            if command[0] == "-m":
                if len(command) < 2:
                    raise ValueError("Expected a module name after -m")
                sys.argv[:] = command[1:]
                sys.path.insert(0, os.getcwd())
                runpy.run_module(command[1], run_name="__main__", alter_sys=True)
            else:
                script = Path(command[0]).resolve()
                sys.path.insert(0, str(script.parent))
                runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv[:] = original_argv
        sys.path[:] = original_path
    return 0


def _matrix(args):
    from dataclasses import asdict, is_dataclass

    from .matrix import build_matrix, run_matrix

    cells = build_matrix(args.catalog, cuda=args.cuda, cudnn=args.cudnn, discover=args.discover)
    if args.action == "plan":
        _emit([asdict(cell) if is_dataclass(cell) else cell for cell in cells], args.output)
        return 0
    command = args.bench_args
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise ValueError("Pass benchmark arguments after --")
    results = run_matrix(
        cells, output_dir=args.output_dir, environment_dir=args.environment_dir, package=args.package,
        benchmark_args=command, offline=args.offline, suite=args.suite, resume=args.resume_manifest,
    )
    _print_json(results)
    return int(not any(item.get("status") in {"complete", "partial"} for item in results))


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    trailing = []
    if argv and argv[0] == "matrix" and "--" in argv:
        boundary = argv.index("--")
        trailing = argv[boundary + 1:]
        argv = argv[:boundary]
    parser = argparse.ArgumentParser(prog="optimize-cudnn")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List default models, batch sizes and shapes")
    info = commands.add_parser("info", help="Show active GPU and library identity")
    info.add_argument("--device", default="cuda:0")
    bench = commands.add_parser("bench", help="Benchmark one workload and policy")
    _bench_parser(bench)
    _engine_options(bench)
    from . import engine_capture, engine_report, engine_suite, survey_capture, survey_db, survey_report, survey_tune
    from . import engine_validation
    engine_validation.register(commands)
    engine_capture.register(commands)
    engine_report.register(commands)
    engine_suite.register(commands)
    survey_capture.register(commands)
    survey_db.register(commands)
    survey_report.register(commands)
    survey_tune.register(commands)
    install = commands.add_parser("engine-install", help="Set the local engine profile for this exact runtime")
    _engine_options(install)
    install.add_argument("--device", default="cuda:0")
    replay = commands.add_parser("engine-run", help="Run a Python script with measured per-operation cuDNN engines")
    _engine_options(replay)
    replay.add_argument("--device", default="cuda:0")
    replay.add_argument("--stats", type=Path, help="Write replay counts, verified engines and setup time")
    replay.add_argument("script", nargs=argparse.REMAINDER)
    _bench_parser(commands.add_parser("suite", help="Compare policies in separate processes"), suite=True)

    tune = commands.add_parser("tune", help="Benchmark, compare and export measured policies in one command")
    _bench_parser(tune, suite=True)
    tune.add_argument("--activate", action="store_true", help="Update matching entries in the user profile")

    analyze = commands.add_parser("analyze", help="Rank results and optionally export a runtime profile")
    analyze.add_argument("paths", nargs="+", type=Path)
    analyze.add_argument("--output", type=Path)
    analyze.add_argument("--markdown", type=Path, help="Write a compact human-readable report")
    analyze.add_argument("--write-profile", type=Path)
    analyze.add_argument("--activate", action="store_true", help="Save the profile at the default user location")
    analyze.add_argument("--min-speedup", type=float, default=1.05)
    analyze.add_argument("--quality-tolerance", type=float, default=0.01)
    analyze.add_argument("--min-trials", type=_positive, default=2)
    analyze.add_argument("--allow-subsets", action="store_true")

    run = commands.add_parser("run", help="Start a Python script with the matching measured policy")
    run.add_argument("--model", required=True)
    run.add_argument("--shape", type=_shape, required=True)
    run.add_argument("--batch-size", type=_positive, required=True)
    run.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--plugin")
    run.add_argument("--profile-file", type=Path)
    run.add_argument("--matrix-manifest", type=Path, help="Launch within a verified local matrix environment")
    run.add_argument("--matrix-cell", type=_positive, default=1, help="One-based row number in the runtime manifest")
    run.add_argument("script", nargs=argparse.REMAINDER)

    matrix = commands.add_parser("matrix", help="Plan or run isolated CUDA/cuDNN/PyTorch comparisons")
    actions = matrix.add_subparsers(dest="action", required=True)
    for name in ("plan", "run"):
        action = actions.add_parser(name)
        action.add_argument("--catalog", type=Path)
        action.add_argument("--cuda", action="append", help="Filter CUDA version, such as 12.6")
        action.add_argument("--cudnn", action="append", help="Filter an exact NVIDIA wheel release")
        action.add_argument("--discover", action="store_true", help="Discover matching releases from PyPI")
        if name == "plan":
            action.add_argument("--output", type=Path)
        else:
            action.add_argument("--output-dir", type=Path, required=True)
            action.add_argument("--resume-manifest", type=Path, help="Resume an interrupted run with matching inputs")
            action.add_argument("--environment-dir", type=Path, default=Path(".matrix"))
            source_tree = Path(__file__).resolve().parents[2]
            checkout = next(
                (path for path in (source_tree, Path.cwd()) if (path / "src/optimize_cudnn").is_dir()),
                None,
            )
            action.add_argument("--package", default=str(checkout) if checkout else "optimize-cudnn")
            action.add_argument("--offline", action="store_true")
            action.add_argument("--suite", action="store_true", help="Run the multi-workload suite per cell")

    args = parser.parse_args(argv)
    try:
        if hasattr(args, "handler"):
            return args.handler(args)
        if args.command == "engine-run":
            return _run(args)
        if args.command == "engine-install":
            from .replay import install
            if not args.engine_db:
                raise ValueError("Supply at least one --engine-db")
            _print_json(install(args.engine_db, device=args.device, min_speedup=args.engine_min_speedup,
                                max_workspace_bytes=args.workspace_mib * 1024**2))
            return 0
        if args.command == "list":
            from .workloads import DEFAULT_BATCH_SIZES, DEFAULT_SHAPES

            _print_json({model: {"shapes": shapes, "batch_sizes": DEFAULT_BATCH_SIZES[model]} for model, shapes in DEFAULT_SHAPES.items()})
        elif args.command == "info":
            _print_json(get_stack(args.device))
        elif args.command == "bench":
            return _bench(args)
        elif args.command == "suite":
            return _suite(args)
        elif args.command == "tune":
            return _tune(args)
        elif args.command == "analyze":
            report, profile = analyze_records(
                load_records(args.paths), min_speedup=args.min_speedup, quality_tolerance=args.quality_tolerance,
                min_trials=args.min_trials, allow_subsets=args.allow_subsets,
            )
            if args.activate:
                activate_profile(report, profile)
            if args.write_profile:
                write_json(args.write_profile, profile)
            if args.markdown:
                from .report import write_markdown
                write_markdown(args.markdown, report)
            _emit(report, args.output)
        elif args.command == "run":
            return _run(args)
        elif args.command == "matrix":
            args.bench_args = trailing
            return _matrix(args)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    return 0
