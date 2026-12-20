"""Audit Cartesian knob progress for one build without importing CUDA.

    python -m examples.knob_progress --database survey.sqlite3 --build 9.29.0.40 \
        --state runs/*/timing.sqlite3 --max-domain-size 256 --output progress.json

The inventory defaults to all indexed graphs. Supply --baseline to select
one or more captures, or omit --state to size the search before starting.
Visited counts committed prefixes. Attempted also includes explicit proposals
and probes in those domains, even when the sweep has not reached them.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from heapq import merge
from itertools import groupby
import json
from pathlib import Path
import sqlite3

from optimize_cudnn.cli import _positive
from optimize_cudnn.engine_suite import _capture
from optimize_cudnn.engine_tuning import _config
from optimize_cudnn.profiles import write_json
from optimize_cudnn.survey_tune import _domain_tasks, _json, _key, _progress_summary, _validate_attempt


def _ordinal(axes, knobs):
    """Invert _point, rejecting other builds' settings outside this domain."""
    if len(knobs) != len(axes):
        return None
    position, scale = 0, 1
    for name, start, step, size in axes:
        if name not in knobs:
            return None
        digit, remainder = divmod(knobs[name] - start, step)
        if remainder or not 0 <= digit < size:
            return None
        position += digit * scale
        scale *= size
    return position


def _open(files, path):
    db = files.enter_context(closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=60)))
    db.execute("BEGIN")
    return db


def _graphs(files, states, build, inventory, baselines):
    """Group records by signature only when timing settings and baseline match."""
    inputs = defaultdict(list)
    expected = {}
    identity = None
    for path in states:
        db = _open(files, path)
        targets = [(i, json.loads(v)) for i, v in db.execute("SELECT id,identity FROM targets")]
        targets = [(i, v) for i, v in targets if v["stack"]["cudnn_build"] == build]
        if len(targets) != 1:
            raise ValueError(f"{path} must have one unambiguous measurement target for {build}")
        (target, spec), = targets
        if identity is not None and identity != spec:
            raise ValueError("Cannot merge different runtime or timing settings")
        identity = spec
        for graph, sig, control in db.execute("SELECT id,signature,baseline FROM graphs WHERE target=?", (target,)):
            if sig not in inventory:
                continue
            if expected.setdefault(sig, control) != control:
                raise ValueError(f"Conflicting baseline for {sig}")
            inputs[sig].append((db, graph))
    for path in baselines:
        for row in _capture(path, target=identity["stack"] if identity else None):
            sig, control = row["signature"], _json(_config(row["engine"]))
            if expected.setdefault(sig, control) != control:
                raise ValueError(f"Conflicting baseline for {sig}")
    return inputs, identity


def _audit_graph(sig, domains, inputs, positions, statuses):
    # Each timing table is ordered by (graph, engine_id, canonical knobs).
    # Merge those streams so memory is independent of the number of settings.
    prefixes, streams = {}, []
    for index, (db, graph) in enumerate(inputs):
        for engine, axes, total, position in db.execute(
                "SELECT engine_id,axes,total,position FROM progress WHERE graph=?", (graph,)):
            size, expected = domains.get(engine, (None, None))
            if (str(size) != total or axes != _json(expected) or not 0 <= int(position) <= size):
                raise ValueError(f"Inconsistent knob checkpoint for {sig} engine {engine}")
            prefixes[index, engine] = int(position)
            positions[sig, engine] = max(positions.get((sig, engine), 0), int(position))
        streams.append(db.execute(
            "SELECT engine_id,knobs,?,status,median_ms FROM timings WHERE graph=? ORDER BY engine_id,knobs",
            (index, graph)))
    checked = Counter()
    rows = outside = 0
    for (engine, raw), trials in groupby(merge(*streams), key=lambda t: t[:2]):
        knobs = json.loads(raw)
        if _key(engine, knobs) != (engine, raw):
            raise ValueError("Non-canonical engine settings in state")
        size, axes = domains.get(engine, (None, None))
        ordinal = _ordinal(axes, knobs) if axes is not None else None
        outcomes = set()
        for _, _, index, status, ms in trials:
            rows += 1
            _validate_attempt(status, ms)
            if ordinal is None:
                outside += 1
                continue
            outcomes.add(status)
            if ordinal < prefixes.get((index, engine), 0):
                checked[index, engine] += 1
        if outcomes:
            statuses[size]["|".join(sorted(outcomes))] += 1
    if any(checked[key] != count for key, count in prefixes.items()):
        raise ValueError(f"Checkpoint has missing trial records for {sig}")
    return rows, outside


def check(database, build, states=(), baselines=(), max_domain_size=None):
    """Report exact integer counts, including unstarted graphs and very large domains."""
    if max_domain_size is not None and max_domain_size < 1:
        raise ValueError("Expected a positive domain size")
    states = list(dict.fromkeys(path.resolve() for path in states))
    with ExitStack() as files:
        db = _open(files, database)
        if baselines:
            signatures = {row["signature"] for path in baselines for row in _capture(path)}
        else:
            signatures = {sig for sig, in db.execute("SELECT signature FROM operations")}
        tasks = _domain_tasks(db, signatures, build)
        inputs, identity = _graphs(files, states, build, signatures, baselines)
        inventory = defaultdict(dict)
        by_size = defaultdict(list)
        for task in tasks:
            size, sig, engine, axes = task
            inventory[sig][engine] = (size, axes)
            by_size[size].append(task)
        positions, statuses = {}, defaultdict(Counter)
        rows = outside = 0
        for sig, domains in inventory.items():
            count, skipped = _audit_graph(sig, domains, inputs[sig], positions, statuses)
            rows += count
            outside += skipped

    def attempts(sizes):
        counts = Counter()
        for size in sizes:
            counts.update(statuses[size])
        valid = sum(n for k, n in counts.items() if "ok" in k.split("|"))
        return dict(attempted=sum(counts.values()), measured=valid, statuses=dict(counts))

    result = _progress_summary(tasks, positions, max_domain_size)
    result.update(attempts(by_size))
    scope = attempts(s for s in by_size if max_domain_size is None or s <= max_domain_size)
    result.update({"scope_" + key: value for key, value in scope.items()})
    sizes = []
    for size, group in by_size.items():
        summary = _progress_summary(group, positions, None)
        sizes.append(dict(size=size, domains=len(group), complete_domains=summary["complete_domains"],
                          visited=summary["visited"], total=summary["total"], **attempts([size])))
    result.update(build=build, target=identity, states=len(states), graphs_with_state=sum(map(bool, inputs.values())),
                  timing_rows=rows, rows_outside_domains=outside,
                  duplicate_rows=rows - outside - result["attempted"], by_domain_size=sizes)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--build", required=True)
    parser.add_argument("--state", nargs="+", action="extend", type=Path, default=[])
    parser.add_argument("--baseline", nargs="+", action="extend", type=Path, default=[])
    parser.add_argument("--max-domain-size", type=_positive)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-scope-complete", action="store_true",
                        help="Exit with code 1 if any domain in the requested scope remains incomplete")
    args = parser.parse_args(argv)
    if args.output and args.output.resolve() in {p.resolve() for p in [args.database, *args.state, *args.baseline]}:
        parser.error("Write progress separately from inputs")
    result = check(args.database, args.build, args.state, args.baseline, args.max_domain_size)
    if args.output:
        write_json(args.output, result)
    print(_json(result))
    return int(args.require_scope_complete and not result["scope_complete"])


if __name__ == "__main__":
    raise SystemExit(main())
