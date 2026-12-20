"""Remeasure survey proposals on the active runtime, resuming one transaction at a time."""

from __future__ import annotations

from collections import Counter
from contextlib import closing
from importlib.metadata import version
import json
import math
from pathlib import Path
import sqlite3
import sys
from time import perf_counter

from .engine_suite import _capture
from .engine_tuning import _config, _describe, tune_graph
from .frontend import TIMING_METHOD
from .profiles import write_json
from .runtime import get_stack, stack_key


def _validate_attempt(status, median_ms):
    if status not in {"ok", "unsupported", "capture_unsupported", "workspace_limit", "workspace_oom",
                      "quality_failed", "replay_failed"}:
        raise ValueError(f"Unrecognized timing outcome {status!r}")
    if status == "ok" and (type(median_ms) not in (int, float) or not math.isfinite(median_ms) or median_ms <= 0):
        raise ValueError("Invalid measured time")


def register(commands):
    from .cli import _positive

    cmd = commands.add_parser("survey-tune", help="Remeasure all matching survey proposals on this GPU")
    cmd.add_argument("--baseline", required=True, type=Path, help="Target's warmed default engine capture")
    cmd.add_argument("--database", required=True, type=Path, help="Read-only SQLite survey database")
    cmd.add_argument("--require-runtimes", type=Path,
                     help="Require successful captures for every build in this manifest on each target graph")
    cmd.add_argument("--output", required=True, type=Path, help="Export locally verified winners for engine-run")
    cmd.add_argument("--state", type=Path, help="Resumable SQLite timings, defaults to output with .sqlite3 suffix")
    cmd.add_argument("--signature", help="Restrict tuning to a unique graph hash prefix")
    cmd.add_argument("--device", default="cuda:0")
    cmd.add_argument("--repeats", type=int, default=24)
    cmd.add_argument("--min-speedup", type=float, default=1., help="Export filter, never a search budget")
    cmd.add_argument("--rank", type=_positive, default=1, metavar="N",
                     help="Export the Nth fastest eligible replay-verified chunk winner per graph (default 1). "
                          "Graphs with fewer winners are omitted. Reuse --state with a separate --output.")
    cmd.add_argument("--workspace-mib", type=int, default=64)
    cmd.add_argument("--max-vram-fraction", type=float, default=.85)
    cmd.add_argument("--chunk-size", type=int, default=64, help="Candidates per paired baseline measurement")
    cmd.add_argument("--probe-engines", action="store_true",
                     help="Try the first setting of every target engine domain, including unlisted engines")
    cmd.add_argument("--exhaustive", action="store_true", help="Then visit every recorded target knob combination")
    cmd.add_argument("--max-domain-size", type=_positive, metavar="N",
                     help="With --exhaustive, sweep whole domains of at most N settings. Larger domains "
                          "remain in the reported total. Increase or omit N to continue the same --state.")
    cmd.add_argument("--pack-small", action="store_true",
                     help="Batch small Cartesian domains of the same graph under one paired measurement")
    cmd.add_argument("--max-chunks", type=int, help="Pause after this many Cartesian chunks. Does not limit history.")
    cmd.set_defaults(handler=_run)


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _key(engine, knobs):
    engine, knobs = _config({"engineId": engine, "knobChoices": knobs})
    if engine >= 2**31 or len(knobs) > 64 or any(not -(2**63) <= v < 2**63 for v in knobs.values()):
        raise ValueError("Survey engine or knob outside cuDNN integer range")
    return engine, _json(knobs)


def _axes(domains):
    axes = {}
    for name, lo, hi, step in domains:
        if not isinstance(name, str):
            raise ValueError("Invalid knob name")
        name = name.removeprefix("CUDNN_KNOB_TYPE_")
        if (not name or name in axes or any(type(v) is not int for v in (lo, hi, step))
                or step <= 0 or hi < lo):
            raise ValueError("Invalid survey knob domain")
        axes[name] = (lo, step, 1 + (hi - lo) // step)
    return tuple((name, *axes[name]) for name in sorted(axes))


def _point(axes, position):
    """Mixed radix random access. A resumed chunk never walks the previous prefix."""
    result = {}
    for name, start, step, size in axes:
        position, index = divmod(position, size)
        result[name] = start + step * index
    if position:
        raise ValueError("Position outside Cartesian domain")
    return result


def _domain_tasks(survey, signatures, build):
    """Verify the inventory before counting a sweep, including excluded large domains."""
    tasks = []
    for signature in signatures:
        coverage = survey.execute("SELECT status,engine_count,errors FROM coverage WHERE build=? AND signature=?",
                                  (build, signature)).fetchone()
        if not coverage or coverage[0] != "ok" or type(coverage[1]) is not int or coverage[1] < 1:
            raise ValueError(f"Missing or incomplete knob inventory for {build} {signature}")
        errors = json.loads(coverage[2])
        # Some global engine IDs are unavailable for this particular graph.
        # All other missing domains must block even a size-limited sweep.
        engines = set()
        for engine, raw, recorded in survey.execute(
                "SELECT engine_id,domains,size FROM domains WHERE signature=? AND build=?", (signature, build)):
            axes = _axes(json.loads(raw))
            size = math.prod(axis[-1] for axis in axes)
            if engine in engines or type(engine) is not int or not 0 <= engine < coverage[1] or str(size) != str(recorded):
                raise ValueError(f"Invalid knob domain for {build} {signature} engine {engine}")
            engines.add(engine)
            tasks.append((size, signature, engine, axes))
        if not engines or not isinstance(errors, dict) or len(engines) + len(errors) != coverage[1]:
            raise ValueError(f"Incomplete engine domains for {build} {signature}")
        missing = {f"engine_{i}" for i in range(coverage[1]) if i not in engines}
        if (errors.keys() != missing
                or any("CUDNN_STATUS_NOT_SUPPORTED" not in str(message) for message in errors.values())):
            raise ValueError(f"Incomplete engine domains for {build} {signature}")
    if not tasks:
        raise ValueError("No recorded knob domains for this cuDNN build and capture")
    return sorted(tasks)


def _jobs(survey, args, stack):
    jobs = {}
    for row in _capture(args.baseline, target=stack):
        signature = row["signature"]
        if args.signature and not signature.startswith(args.signature.lower()):
            continue
        _describe(row["graph"])
        if signature in jobs and _config(jobs[signature]["engine"]) != _config(row["engine"]):
            raise ValueError("Ambiguous baseline. Capture one warmed default step.")
        jobs[signature] = row
    if args.signature and len(jobs) != 1:
        raise ValueError(f"Expected one matching baseline graph, found {len(jobs)}")
    tasks = []
    if args.exhaustive or args.probe_engines:
        tasks = _domain_tasks(survey, jobs, stack["cudnn_build"])
    return jobs, tasks


def _initialize(db, identity, jobs):
    # Decimal TEXT offsets support Cartesian products larger than a signed SQLite integer.
    db.executescript("""
        CREATE TABLE IF NOT EXISTS targets(id INTEGER PRIMARY KEY, identity TEXT UNIQUE NOT NULL);
        CREATE TABLE IF NOT EXISTS graphs(
            id INTEGER PRIMARY KEY, target INTEGER, signature TEXT, baseline TEXT, UNIQUE(target, signature));
        CREATE TABLE IF NOT EXISTS timings(
            graph INTEGER, engine_id INTEGER, knobs TEXT, source TEXT, status TEXT,
            median_ms REAL, baseline_ms REAL, workspace_bytes INTEGER, detail TEXT, recipe TEXT,
            PRIMARY KEY(graph, engine_id, knobs)) WITHOUT ROWID;
        CREATE INDEX IF NOT EXISTS winners ON timings(graph, median_ms) WHERE recipe IS NOT NULL;
        CREATE TABLE IF NOT EXISTS progress(
            graph INTEGER, engine_id INTEGER, axes TEXT, total TEXT, position TEXT,
            PRIMARY KEY(graph, engine_id, axes)) WITHOUT ROWID;
    """)
    ids = {}
    with db:
        db.execute("INSERT OR IGNORE INTO targets(identity) VALUES(?)", (identity,))
        target, = db.execute("SELECT id FROM targets WHERE identity=?", (identity,)).fetchone()
        for signature, row in jobs.items():
            baseline = _json(_config(row["engine"]))
            db.execute("INSERT OR IGNORE INTO graphs(target,signature,baseline) VALUES(?,?,?)",
                       (target, signature, baseline))
            ids[signature], original = db.execute(
                "SELECT id,baseline FROM graphs WHERE target=? AND signature=?", (target, signature)).fetchone()
            if baseline != original:
                raise ValueError(f"Baseline for {signature} changed. Choose a new --state file.")
    return ids


def _measure(db, graph, row, keys, source, args, stack):
    baseline = _key(*_config(row["engine"]))
    wanted = dict.fromkeys([baseline, *keys])
    new = [key for key in wanted if db.execute(
        "SELECT 1 FROM timings WHERE graph=? AND engine_id=? AND knobs=?", (graph, *key)).fetchone() is None]
    if not new:
        return 0
    # Baseline controls repeat per new chunk to account for clock drift. Previously
    # measured alternatives, including those from other sources, are never retimed.
    alternatives = [dict(engineId=engine, knobChoices=json.loads(knobs))
                    for engine, knobs in new if (engine, knobs) != baseline]
    result = tune_graph(row, alternatives, args.device, max_workspace_bytes=args.workspace_mib * 2**20,
                        max_candidates=1 + len(alternatives), repeats=args.repeats, explicit_only=True)
    if result["status"] not in {"selected", "baseline_fastest", "insufficient_speedup", "replay_failed"}:
        raise RuntimeError(f"{row['signature']} {result['status']} {result.get('detail', '')}")
    trials = {_key(c["engine_id"], c["knobs"]): c for c in result["candidates"]
              if c.get("source") == "explicit" and "engine_id" in c and "knobs" in c}
    if set(trials) != {baseline, *new}:
        raise RuntimeError("cuDNN returned different engine settings. Chunk was not checkpointed.")
    recipe = result["recipe"]
    winner = None
    if result["status"] == "selected":
        winner = _key(recipe["engine_id"], recipe["knobs"])
        if (winner == baseline or winner not in new or recipe["stack"] != stack
                or recipe["signature"] != row["signature"] or trials[winner]["status"] != "ok"
                or not 0 < recipe["median_ms"] < result["baseline_ms"]
                or recipe["median_ms"] != trials[winner]["median_ms"]):
            raise RuntimeError("Invalid local replay verification")
    elif result["status"] == "replay_failed":
        # tune_graph verifies the fastest valid trial after timing and discards
        # its recipe if the second reference check or local rebuild fails.
        failed = min((c for c in trials.values() if c["status"] == "ok"), key=lambda c: c["median_ms"])
        failed.update(status="replay_failed", detail=result.get("detail"))
    for key in new:
        trial = trials[key]
        _validate_attempt(trial["status"], trial.get("median_ms"))
        db.execute("INSERT INTO timings VALUES(?,?,?,?,?,?,?,?,?,?)",
                   (graph, *key, "baseline" if key == baseline else source, trial["status"],
                    trial.get("median_ms"), result["baseline_ms"], trial.get("workspace_bytes"),
                    trial.get("detail"), _json(recipe) if key == winner else None))
    return len(new)


def _history(survey, db, graph, row, args, stack):
    proposals = survey.execute("SELECT DISTINCT signature,engine_id,knobs FROM proposals WHERE signature=? "
                               "ORDER BY engine_id,knobs", (row["signature"],))
    keys = list(dict.fromkeys(_key(engine, json.loads(raw)) for _, engine, raw in proposals))
    added = 0
    for index in range(0, max(1, len(keys)), args.chunk_size):
        with db:
            db.execute("BEGIN IMMEDIATE")
            added += _measure(db, graph, row, keys[index:index + args.chunk_size], "history", args, stack)
    return len(keys), added


def _probe(db, jobs, ids, tasks, args, stack):
    # Group first points by operation to avoid building a new baseline per engine.
    groups = {}
    for _, signature, engine, axes in tasks:
        groups.setdefault(signature, []).append(_key(engine, _point(axes, 0)))
    added = 0
    for i, (sig, keys) in enumerate(groups.items(), 1):
        for index in range(0, len(keys), args.chunk_size):
            with db:
                db.execute("BEGIN IMMEDIATE")
                added += _measure(db, ids[sig], jobs[sig], keys[index:index + args.chunk_size], "probe", args, stack)
        print(f"Probe {i}/{len(groups)} {sig[:12]}, {len(keys)} engine domains", file=sys.stderr, flush=True)
    return dict(graphs=len(groups), domains=len(tasks), new=added)


def _position(db, key, size):
    saved = db.execute("SELECT position,total FROM progress WHERE graph=? AND engine_id=? AND axes=?",
                       key).fetchone()
    if saved is None:
        return 0
    position, total = map(int, saved)
    if total != size or not 0 <= position <= size:
        raise ValueError("Invalid Cartesian checkpoint")
    return position


def _progress_summary(tasks, positions, limit):
    """Count the union of committed prefixes. A limited run cannot shrink the denominator."""
    total = visited = complete_domains = 0
    scope_total = scope_visited = scope_domains = scope_complete_domains = 0
    for size, signature, engine, _ in tasks:
        position = positions.get((signature, engine), 0)
        total += size
        visited += position
        complete_domains += position == size
        if limit is None or size <= limit:
            scope_total += size
            scope_visited += position
            scope_domains += 1
            scope_complete_domains += position == size
    return dict(total=total, visited=visited, complete=bool(total) and total == visited,
                domains=len(tasks), complete_domains=complete_domains,
                graphs_with_domains=len({t[1] for t in tasks}), max_domain_size=limit,
                scope_total=scope_total, scope_visited=scope_visited,
                scope_complete=bool(scope_total) and scope_total == scope_visited,
                scope_domains=scope_domains, scope_complete_domains=scope_complete_domains)


def _sweep_status(db, ids, tasks, limit):
    positions = {(sig, engine): _position(db, (ids[sig], engine, _json(axes)), size)
                 for size, sig, engine, axes in tasks}
    return _progress_summary(tasks, positions, limit)


def _cartesian(db, jobs, ids, tasks, args, stack):
    inventory = tasks
    label = "Cartesian"
    if args.max_domain_size is not None:
        tasks = [task for task in tasks if task[0] <= args.max_domain_size]
        label = f"Cartesian scope (domains <= {args.max_domain_size}, full total {sum(t[0] for t in inventory)})"
    goal = sum(t[0] for t in tasks)
    done = chunks = added = 0
    last = perf_counter()
    if args.pack_small:
        groups = {}
        large = []
        for task in tasks:
            size, signature, engine, axes = task
            if size <= args.chunk_size:
                groups.setdefault(signature, []).append((size, engine, axes))
            else:
                large.append(task)
        for signature, domains in groups.items():
            graph = ids[signature]
            index = 0
            while index < len(domains):
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    keys, updates = [], []
                    while index < len(domains):
                        size, engine, axes = domains[index]
                        key = (graph, engine, _json(axes))
                        start = _position(db, key, size)
                        if start == size or chunks == args.max_chunks:
                            done += start
                        else:
                            # A previous run may have used a smaller chunk size.
                            # Keep the entire unvisited suffix in one transaction.
                            if len(keys) + size - start > args.chunk_size:
                                break
                            keys.extend(_key(engine, _point(axes, i)) for i in range(start, size))
                            updates.append((*key, str(size), str(size)))
                            done += size
                        index += 1
                    if updates:
                        added += _measure(db, graph, jobs[signature], keys, "cartesian", args, stack)
                        db.executemany("INSERT OR REPLACE INTO progress VALUES(?,?,?,?,?)", updates)
                        chunks += 1
                if perf_counter() - last > 10:
                    print(f"{label} {done}/{goal}, {signature[:12]} packed {len(updates)} domains",
                          file=sys.stderr, flush=True)
                    last = perf_counter()
        tasks = large
    for size, signature, engine, axes in tasks:
        graph = ids[signature]
        key = (graph, engine, _json(axes))
        while True:
            with db:
                db.execute("BEGIN IMMEDIATE")
                start = _position(db, key, size)
                if start == size or chunks == args.max_chunks:
                    done += start
                    break
                stop = min(size, start + args.chunk_size)
                keys = [_key(engine, _point(axes, i)) for i in range(start, stop)]
                added += _measure(db, graph, jobs[signature], keys, "cartesian", args, stack)
                db.execute("INSERT OR REPLACE INTO progress VALUES(?,?,?,?,?)", (*key, str(size), str(stop)))
            chunks += 1
            if perf_counter() - last > 10:
                print(f"{label} {done + stop}/{goal}, {signature[:12]} engine {engine}, {stop}/{size}",
                      file=sys.stderr, flush=True)
                last = perf_counter()
    return dict(_sweep_status(db, ids, inventory, args.max_domain_size), chunks=chunks, new=added)


def _export(db, jobs, ids, identity, args, summary):
    counts = Counter()
    results = []
    for signature, graph in ids.items():
        counts.update(dict(db.execute("SELECT status,count(*) FROM timings WHERE graph=? GROUP BY status",
                                      (graph,))))
        # Only per-chunk winners were rebuilt and tested with a second input.
        # A fast raw timing, even with status 'ok', is insufficient for replay.
        chosen = db.execute("SELECT recipe,baseline_ms FROM timings WHERE graph=? AND recipe IS NOT NULL "
                            "AND status='ok' AND median_ms > 0 AND baseline_ms > median_ms "
                            "AND baseline_ms / median_ms >= ? "
                            "ORDER BY median_ms,engine_id,knobs LIMIT 1 OFFSET ?",
                            (graph, args.min_speedup, args.rank - 1)).fetchone()
        if chosen:
            recipe = json.loads(chosen[0])
            results.append(dict(signature=signature, graph=jobs[signature]["graph"],
                                baseline=jobs[signature]["engine"], status="selected", recipe=recipe,
                                calls=jobs[signature].get("calls", 1),
                                baseline_ms=chosen[1], speedup=chosen[1] / recipe["median_ms"]))
    summary.update(statuses=counts, selected=len(results), min_speedup=args.min_speedup,
                   verified_recipe_rank=args.rank)
    write_json(args.output, dict(identity, results=results, summary=summary))


def _required_coverage(survey, manifest, jobs):
    """An unavailable build must not disappear when its overlay is removed."""
    def unique(items):
        data = dict(items)
        if len(data) != len(items):
            raise ValueError("Duplicate key in required runtime manifest")
        return data

    builds = json.loads(manifest.read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(builds, dict) or not builds or any(not name for name in builds):
        raise ValueError("Expected a nonempty runtime manifest keyed by build")
    sources = {b for b, in survey.execute("SELECT build FROM sources WHERE kind='capture' AND status='ok'")}
    missing = builds.keys() - sources
    if missing:
        raise ValueError(f"Missing or incomplete cuDNN builds: {sorted(missing)}")
    for build in builds:
        complete = {s for s, in survey.execute(
            "SELECT signature FROM coverage WHERE build=? AND status='ok'", (build,))}
        missing = jobs.keys() - complete
        if missing:
            raise ValueError(f"cuDNN {build} missing {len(missing)} target graphs, including {min(missing)}")
    return dict(required_builds=sorted(builds), verified_build_graph_pairs=len(builds) * len(jobs))


def _run_survey(args, stack, frontend):
    if not 1 <= args.rank < 2**63:
        raise ValueError("--rank must fit in a positive signed 64-bit integer")
    state = args.state or args.output.with_suffix(".sqlite3")
    if len({p.resolve() for p in (args.database, args.baseline, args.output, state)}) != 4:
        raise ValueError("Capture, survey, state and output paths must be distinct")
    if args.output.exists() and args.output.stat().st_size:
        previous = json.loads(args.output.read_text())
        if not isinstance(previous, dict) or not isinstance(previous.get("summary"), dict):
            raise ValueError("Choose a separate --output for this survey-tune report")
        # Older survey-tune reports always contained the fastest eligible recipe.
        if previous["summary"].get("verified_recipe_rank", 1) != args.rank:
            raise ValueError("Choose a separate --output for each --rank and reuse --state")
    state.parent.mkdir(parents=True, exist_ok=True)
    identity = dict(schema_version=1, stack=stack, frontend=frontend, repeats=args.repeats,
                    timing_method=TIMING_METHOD,
                    workspace_mib=args.workspace_mib, max_vram_fraction=args.max_vram_fraction)
    start = perf_counter()
    with (closing(sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)) as survey,
          closing(sqlite3.connect(state, timeout=120)) as db):
        jobs, tasks = _jobs(survey, args, stack)
        coverage = _required_coverage(survey, args.require_runtimes, jobs) if args.require_runtimes else None
        ids = _initialize(db, _json(identity), jobs)
        history = dict(proposals=0, new_including_baseline=0, graphs_with_proposals=0)
        for i, (signature, row) in enumerate(jobs.items(), 1):
            count, added = _history(survey, db, ids[signature], row, args, stack)
            history["proposals"] += count
            history["new_including_baseline"] += added
            history["graphs_with_proposals"] += int(count > 0)
            print(f"History {i}/{len(jobs)} {signature[:12]}, {count} proposals, {added} new with baseline",
                  file=sys.stderr, flush=True)
        summary = dict(history=history, cartesian=None, graphs=len(jobs), run_seconds=perf_counter() - start)
        if coverage:
            summary["coverage"] = coverage
        if args.probe_engines:
            _export(db, jobs, ids, identity, args, summary)
            summary["probe"] = _probe(db, jobs, ids, tasks, args, stack)
            summary["run_seconds"] = perf_counter() - start
        if args.exhaustive:
            # Publish history before entering a potentially very long sweep.
            summary["cartesian"] = _sweep_status(db, ids, tasks, args.max_domain_size)
            _export(db, jobs, ids, identity, args, summary)
            summary["cartesian"] = _cartesian(db, jobs, ids, tasks, args, stack)
            summary["run_seconds"] = perf_counter() - start
        _export(db, jobs, ids, identity, args, summary)
        print(_json(summary))
    return 0


def _run(args):
    if args.max_domain_size is not None and not args.exhaustive:
        raise ValueError("--max-domain-size requires --exhaustive")
    if args.pack_small and not args.exhaustive:
        raise ValueError("--pack-small requires --exhaustive")
    if (args.chunk_size < 1 or args.repeats < 1 or not 0 < args.max_vram_fraction <= 1
            or not math.isfinite(args.min_speedup) or args.min_speedup < 1 or args.workspace_mib < 0
            or args.max_chunks is not None and (not args.exhaustive or args.max_chunks < 1)):
        raise ValueError("Invalid timing settings. --max-chunks requires --exhaustive and a positive count.")
    from .native import preload_overlay

    preload_overlay()
    stack = stack_key(get_stack(args.device))
    if (not stack.get("gpu") or not stack.get("driver") or not stack.get("cudnn_build")
            or stack["settings"]["cudnn_benchmark"]):
        raise ValueError("Survey tuning requires a known CUDA device, driver and cuDNN with benchmark=False")
    import torch

    torch.cuda.set_per_process_memory_fraction(args.max_vram_fraction, args.device)
    try:
        return _run_survey(args, stack, version("nvidia-cudnn-frontend"))
    except sqlite3.Error as exc:
        raise RuntimeError(f"Survey database error: {exc}") from exc
