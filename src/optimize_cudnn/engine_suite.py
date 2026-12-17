"""Offline per-graph tuning across trusted local cuDNN plan captures."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

from .engine_tuning import tune_graph
from .frontend import TIMING_METHOD
from .profiles import write_json
from .runtime import get_stack, stack_key


def register(commands):
    command = commands.add_parser("engine-tune", help="Time and verify engines for captured convolutions")
    command.add_argument("--baseline", type=Path, required=True, help="Default plans captured on the target stack")
    command.add_argument("--proposals", type=Path, nargs="+", default=[], action="extend",
                         help="Additional captures from any build, used only for matching graphs")
    command.add_argument("--signature", help="Restrict tuning to a unique graph SHA-256 prefix")
    command.add_argument("--device", default="cuda:0")
    command.add_argument("--min-speedup", type=float, default=1.0)
    command.add_argument("--max-candidates", type=int, default=32)
    command.add_argument("--explore-limit", type=int, default=0,
                         help="Additional engine configurations to propose outside the heuristic lists")
    command.add_argument("--repeats", type=int, default=16)
    command.add_argument("--workspace-mib", type=int, default=64)
    command.add_argument("--max-vram-fraction", type=float, default=.85)
    command.add_argument("--output", required=True, type=Path)
    command.add_argument("--resume", action="store_true", help="Continue an interrupted matching output file")
    command.set_defaults(handler=_run)


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _capture(path, *, target=None):
    document = json.loads(path.read_text(encoding="utf-8"))
    records = document
    if isinstance(document, dict):
        records = document.get("plans")
        if target is not None and document.get("stack") != target:
            raise ValueError(f"{path} baseline stack differs from the active runtime")
    elif target is not None:
        print(f"{path} has no stack metadata. Retesting the supplied baseline locally.", file=sys.stderr)
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path} must contain a nonempty list of captured plans")
    for index, row in enumerate(records):
        if (not isinstance(row, dict) or not isinstance(row.get("engine"), dict)
                or not isinstance(row.get("graph"), dict) or row.get("signature") != _digest(row["graph"])):
            raise ValueError(f"{path} invalid plan or graph signature at index {index}")
    return records


def _load_jobs(args, stack):
    defaults = {}
    for row in _capture(args.baseline, target=stack):
        key = row["signature"]
        if args.signature is not None and not key.startswith(args.signature.lower()):
            continue
        if key in defaults and defaults[key]["engine"] != row["engine"]:
            raise ValueError(f"Multiple baseline engines for {key}. Capture a warmed default step.")
        defaults[key] = row
    if args.signature is not None and len(defaults) != 1:
        raise ValueError(f"Expected one graph for --signature {args.signature}, found {len(defaults)}")
    proposals = defaultdict(list)
    for path in args.proposals:
        for row in _capture(path):
            key, engine = row["signature"], row["engine"]
            if key in defaults and engine != defaults[key]["engine"] and engine not in proposals[key]:
                proposals[key].append(engine)
    return [(row, proposals[key]) for key, row in defaults.items()]


def _run(args):
    if any(args.output.resolve() == path.resolve() for path in [args.baseline, *args.proposals]):
        raise ValueError("Use a separate output path for tuning results")
    from .native import preload_overlay
    preload_overlay()
    stack = stack_key(get_stack(args.device))
    if not stack.get("gpu") or not stack.get("cudnn_runtime"):
        raise ValueError("Engine tuning requires a CUDA device and cuDNN")
    if not 0 < args.max_vram_fraction <= 1:
        raise ValueError("Maximum VRAM fraction must be in (0, 1]")
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(args.max_vram_fraction, args.device)
    jobs = _load_jobs(args, stack)
    settings = dict(min_speedup=args.min_speedup, max_candidates=args.max_candidates,
                    explore_limit=args.explore_limit, repeats=args.repeats,
                    max_workspace_bytes=args.workspace_mib * 2**20)
    identity = dict(schema_version=1, stack=stack, jobs_sha256=_digest(jobs), settings=settings,
                    timing_method=TIMING_METHOD,
                    max_vram_fraction=args.max_vram_fraction)
    report = dict(identity, results=[], tuning_seconds=0.)
    if args.resume:
        report = json.loads(args.output.read_text(encoding="utf-8"))
        if not isinstance(report, dict) or any(report.get(k) != v for k, v in identity.items()):
            raise ValueError("Cannot resume with different captures, runtime or tuning settings")
        done = report.get("results")
        if (not isinstance(done, list) or len(done) > len(jobs)
                or any(row.get("signature") != original["signature"] for row, (original, _) in zip(done, jobs))):
            raise ValueError("Unexpected order or count of checkpointed graphs")
    results = report["results"]
    elapsed, start = report["tuning_seconds"], perf_counter()
    for row, proposals in jobs[len(results):]:
        result = tune_graph(row, proposals, args.device, **settings)
        results.append(result)
        report["tuning_seconds"] = elapsed + perf_counter() - start
        write_json(args.output, report)
        print(f"[{len(results)}/{len(jobs)}] {row['signature'][:12]} {result['status']}",
              result.get("detail", ""), file=sys.stderr, flush=True)
    counts = Counter(row["status"] for row in results)
    print(json.dumps(dict(statuses=counts, output=str(args.output), tuning_seconds=report["tuning_seconds"])))
    return int(not any(counts[key] for key in ("selected", "baseline_fastest", "insufficient_speedup")))
