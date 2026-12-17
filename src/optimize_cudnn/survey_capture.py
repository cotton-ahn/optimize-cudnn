"""Inventory backend engine domains and separate heuristic lists for captured convolutions."""
from __future__ import annotations

from collections import Counter
from importlib.metadata import distributions, version
import json
import math
from pathlib import Path
import sys
from time import perf_counter

from packaging.utils import canonicalize_name
from packaging.version import Version

from .engine_suite import _capture, _digest
from .engine_tuning import _describe
from .frontend import _modules
from .native import preload_overlay
from .profiles import write_json
from .runtime import get_stack, stack_key

_MODES = ("A", "B", "FALLBACK")


def register(commands):
    cmd = commands.add_parser("survey-capture", help="Survey cuDNN recommendations and backend knob domains")
    cmd.add_argument("--inputs", type=Path, nargs="+", required=True, action="extend",
                     help="One or more raw plan lists or engine-capture reports")
    cmd.add_argument("--output", type=Path, required=True)
    cmd.add_argument("--device", default="cuda:0")
    cmd.add_argument("--expected-build", required=True, help="Exact cuDNN wheel version, including build")
    cmd.add_argument("--resume", action="store_true", help="Resume the matching per-graph checkpoint")
    cmd.set_defaults(handler=_run)


def _evidence(device, expected, cudnn=None):
    observed = get_stack(device)
    stack = stack_key(observed)
    paths = observed["cudnn_library_paths"]
    roots = {Path(p).resolve().parent for p in paths}
    release = Version(expected).release[:3]
    if not stack["gpu"] or not paths or len(roots) != 1:
        raise RuntimeError(f"Expected one loaded cuDNN directory on a CUDA device, found {paths}")
    root, = roots
    if len(root.parents) < 3 or not stack.get("cuda"):
        raise RuntimeError("Cannot verify the loaded cuDNN wheel and CUDA build")
    # An overlay label alone cannot distinguish wheel builds with the same ABI.
    packages = {"nvidia-cudnn", "nvidia-cudnn-cu" + stack["cuda"].split(".")[0]}
    builds = [dist.version for dist in distributions(path=[str(root.parents[2])])
              if dist.name and canonicalize_name(dist.name) in packages]
    frontend_api = int(cudnn.backend_version()) if cudnn is not None else None
    if (builds != [expected] or stack["cudnn_build"] != expected
            or stack["cudnn_runtime"] != list(release) or not stack["cudnn"]
            or (frontend_api is not None and stack["cudnn"] != frontend_api)):
        raise RuntimeError(f"Expected cuDNN {expected}, found wheel {builds}, stack {stack['cudnn_build']}, "
                           f"runtime {stack['cudnn_runtime']}, Frontend API {frontend_api}")
    return stack, dict(cudnn_library_paths=paths, wheel_build=builds[0], frontend_backend_version=frontend_api)


def _graph(cudnn, spec):
    # Surveying a plan requires only tensor descriptors, no scratch tensors,
    # PyTorch reference convolution, GPU workspace allocation or plan execution.
    mode, (x, w, y), attrs, _ = spec
    dtype = cudnn.data_type.HALF if x["dataType"] == "CUDNN_DATA_HALF" else cudnn.data_type.FLOAT
    graph = cudnn.pygraph(io_data_type=dtype, intermediate_data_type=cudnn.data_type.FLOAT,
                          compute_data_type=cudnn.data_type.FLOAT)
    if mode == "CONV_FORWARD":
        op, a, b, out = graph.conv_fprop, x, w, y
    elif mode == "CONV_BWD_DATA":
        op, a, b, out = graph.conv_dgrad, y, w, x
    else:
        op, a, b, out = graph.conv_wgrad, x, y, w
    result = op(*(graph.tensor(dim=t["dim"], stride=t["stride"], data_type=dtype) for t in (a, b)), **attrs)
    result.set_output(True).set_dim(out["dim"]).set_stride(out["stride"])
    graph.validate()
    graph.build_operation_graph()
    return graph


def _error(exc):
    return f"{type(exc).__name__}: {exc}"[:300]


def _domain(graph, engine):
    try:
        domains = [[k.type.name, int(k.min_value), int(k.max_value), int(k.stride)]
                   for k in graph.get_knobs_for_engine(engine)]
        if (len(set(d[0] for d in domains)) != len(domains)
                or any(name == "NOT_SET" or high < low or step <= 0 for name, low, high, step in domains)):
            return dict(engine=engine, domains=domains, error="Invalid knob domain")
        size = math.prod(1 + (high - low) // step for _, low, high, step in domains)
        return dict(engine=engine, domains=domains, size=size)
    except Exception as exc:
        # Engine IDs are global and often unavailable on this particular GPU or graph.
        return dict(engine=engine, error=_error(exc))


def _survey(cudnn, row):
    start = perf_counter()
    graph = row["graph"]
    record = dict(signature=row["signature"], graph=graph, status="unsupported", engines=[],
                  heuristics={mode: [] for mode in _MODES}, mode_errors={}, num=0, cartesian=0)
    try:
        spec = _describe(graph)
        backend = _graph(cudnn, spec)
        count = backend.get_engine_count()
        record["num"] = count
        record["engines"] = [_domain(backend, idx) for idx in range(count)]
        record["cartesian"] = sum(e.get("size", 0) for e in record["engines"])
        # Frontend planning is one-shot. A fresh operation graph keeps B and
        # FALLBACK from inheriting plans already registered by earlier modes.
        for mode in _MODES:
            try:
                candidate = backend if mode == "A" else _graph(cudnn, spec)
                candidate.create_execution_plans([getattr(cudnn.heur_mode, mode)])
                for i in range(candidate.get_execution_plan_count()):
                    engine, knobs = candidate.get_engine_and_knobs_at_index(i)
                    choices = {k.name: int(v) for k, v in (knobs or {}).items()}
                    record["heuristics"][mode].append([int(engine), choices])
            except Exception as exc:
                record["mode_errors"][mode] = _error(exc)
        record["status"] = "partial" if record["mode_errors"] or not record["cartesian"] else "ok"
    except Exception as exc:
        record["error"] = _error(exc)
    record["seconds"] = perf_counter() - start
    return record


def _resume(checkpoint, identity):
    done = {}
    with checkpoint.open("rb+") as stream:
        if json.loads(stream.readline()) != identity:
            raise ValueError("Survey checkpoint differs in inputs, runtime or Frontend version")
        while line := stream.readline():
            if not line.endswith(b"\n"):
                stream.truncate(stream.tell() - len(line))
                break
            row = json.loads(line)
            if row.get("invalid_runtime"):
                raise ValueError("Survey checkpoint failed runtime verification. Restart without --resume.")
            sig = row["signature"]
            if sig not in identity["signatures"] or sig in done or _digest(row["graph"]) != sig:
                raise ValueError("Unexpected or invalid checkpoint graph")
            done[sig] = row
    return done


def _run(args):
    start = perf_counter()
    checkpoint = args.output.with_name(args.output.name + ".partial")
    if any(path.resolve() in {args.output.resolve(), checkpoint.resolve()} for path in args.inputs):
        raise ValueError("Use a separate output path for the survey")
    jobs = {row["signature"]: row for path in args.inputs for row in _capture(path)}
    preload_overlay()
    torch, cudnn = _modules()
    with torch.cuda.device(args.device), torch.no_grad():
        stack, before = _evidence(args.device, args.expected_build, cudnn)
        identity = dict(schema_version=1, stack=stack, frontend=version("nvidia-cudnn-frontend"),
                        signatures=list(jobs))
        done = {}
        if args.resume and checkpoint.exists():
            done = _resume(checkpoint, identity)
        elif args.resume and args.output.exists():
            report = json.loads(args.output.read_text())
            if (any(report.get(k) != v for k, v in identity.items())
                    or [r["signature"] for r in report["graphs"]] != list(jobs)
                    or any(_digest(r["graph"]) != r["signature"] for r in report["graphs"])):
                raise ValueError("Survey output does not match this run")
            return int(report["status"] != "ok")
        else:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_text(json.dumps(identity) + "\n")
        with checkpoint.open("a", encoding="utf-8") as stream:
            for sig, row in jobs.items():
                if sig in done:
                    continue
                result = _survey(cudnn, row)
                stream.write(json.dumps(result, allow_nan=False) + "\n")
                stream.flush()
                done[sig] = result
                if len(done) % 25 == 0 or result["status"] != "ok":
                    print(f"[{len(done)}/{len(jobs)}] {sig[:12]} {result['status']}", file=sys.stderr, flush=True)
            try:
                final_stack, after = _evidence(args.device, args.expected_build, cudnn)
                if final_stack != stack:
                    raise RuntimeError("Runtime identity changed during the survey")
            except Exception:
                # Never let an apparently healthy next process publish measurements
                # from a process where lazy loading introduced another cuDNN build.
                stream.write(json.dumps({"invalid_runtime": True}) + "\n")
                raise
    graphs = [done[key] for key in jobs]
    counts = Counter(g["status"] for g in graphs)
    status = "ok" if counts["ok"] == len(graphs) else "partial"
    report = dict(identity, graphs=graphs, status=status, statuses=counts,
                  seconds=sum(g["seconds"] for g in graphs), wall_seconds=perf_counter() - start,
                  before=before, after=after)
    write_json(args.output, report)
    checkpoint.unlink()
    print(json.dumps(dict(output=str(args.output), statuses=counts, seconds=report["seconds"])))
    return int(status != "ok")
