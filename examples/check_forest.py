"""Audit multi-root forest coverage and scoring without running a training step.

Run at the original working directory so request.json can locate candidate and
prior files. For an older run, compare the actual operations with a newer pool.

    python -m examples.check_forest runs/mobile runs/unet
    python -m examples.check_forest runs/mobile --expected-candidates mobile.json

Exit code 0 requires complete searches including all singles and pairs, at least
two distinct starts, every requested beam sweep and a matching finalist export.
Exit code 1 means incomplete, 2 means invalid. Training is a separate check.
"""
from __future__ import annotations

import argparse
import json
import math
from itertools import combinations, islice
from pathlib import Path
from random import Random
from statistics import median

from optimize_cudnn.engine_search import operation_descriptor
from optimize_cudnn.frontend import TIMING_METHOD
from optimize_cudnn.replay import _entries
from optimize_cudnn.search_roots import make_roots


class _Pending(Exception):
    """The producer has not finished writing the requested record."""


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _unique(items):
    result = dict(items)
    _require(len(result) == len(items), "Duplicate JSON key")
    return result


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)


def _pool(path, stack, workspace, legacy):
    records = _entries([path], stack, 1., workspace)
    _require(records, "Empty engine pool")
    selected = [row for row in _load(Path(path))["results"] if row["status"] == "selected"]
    _require(len(selected) == len(records), "Duplicate candidates or settings excluded by the workspace limit")
    ordered = sorted(records.values(), key=lambda r: (r["recipe"]["median_ms"] - r["baseline_ms"], r["signature"]))
    descriptors = [operation_descriptor(row) for row in ordered]
    if legacy:
        # Early forest manifests did not include these descriptive fields.
        for op in descriptors:
            del op["calls"], op["layout"]
    return descriptors, ordered


def _prior(path, stack, operations):
    if not path:
        return None
    data = _load(Path(path))
    _require(data["stack"] == stack and data["stage"] == "training" and data["summary"]["status"] == "accepted",
             "Unverified prior")
    rows = {r["signature"]: r for r in data["results"]}
    active = []
    for i, op in enumerate(operations):
        row = rows.get(op["signature"])
        if row and row["baseline"] == op["baseline"] and all(
                row["recipe"][k] == op[k] for k in ("engine_id", "knobs", "workspace_bytes")):
            active.append(i)
    _require(active, "No matched prior operations")
    return active


def _race(stream, report, states, rng, pairs, *, width=None, recheck=0, **expected):
    """Independently reconstruct the field, paired scores and the cut from raw blocks."""
    line = stream.readline()
    if not line.endswith("\n"):
        report["partial_line"] = bool(line)
        raise _Pending(expected)
    event = json.loads(line, object_pairs_hook=_unique)
    _require(all(event[k] == v for k, v in expected.items()), f"Expected {expected}")
    field = sorted(states, key=lambda s: (len(s), s))
    nodes = event["nodes"]
    _require([n["active"] for n in nodes] == [list(s) for s in field]
             and all(type(i) is int for n in nodes for i in n["active"]), "Wrong or missing combinations")
    samples = [node["blocks_ms"] for node in nodes]
    for values in samples:
        _require(len(values) >= 2 * pairs and all(type(v) in (int, float) and math.isfinite(v) and v > 0
                                                  for v in values), "Invalid timing samples")

    def survivors(side):
        # Only the original pairs participate in triggering the extra measurement.
        ranks = sorted(range(len(field)), key=lambda i: median(samples[i][side:2 * pairs:2]))
        return set(ranks[:width])

    disputed = width is not None and survivors(0) != survivors(1)
    _require(event["disputed"] is disputed, "Wrong recheck decision")
    repetitions = pairs + (recheck if disputed else 0)
    _require(len(event["orders"]) == repetitions, "Missing paired measurement")
    for order in event["orders"]:
        expected_order = list(range(len(field)))
        rng.shuffle(expected_order)
        _require(order == expected_order, "Unexpected measurement order")

    scores = {}
    for state, blocks, node in zip(field, samples, nodes):
        _require(len(blocks) == 2 * repetitions, "Wrong block count")
        score = median((a + b) / 2 for a, b in zip(blocks[::2], blocks[1::2]))
        _require(math.isfinite(score) and node["step_ms"] == score, "Wrong step time")
        scores[state] = score
    # Stable ties use the smaller set, then ascending indices.
    ranked = sorted(field, key=scores.get)
    if width is not None:
        ranked = ranked[:width]
        _require(event["kept"] == [list(s) for s in ranked], "Wrong beam survivors")
    if expected["stage"] in ("final", "rerank"):
        _require(event["ranked"] == [list(s) for s in ranked], "Wrong finalist ranking")
    report["races"] += 1
    report["blocks"] += len(field) * 2 * repetitions
    report["disputed_forks"] += int(disputed)
    return ranked, scores


def check_rerank(result, previous):
    """Check the independent finalist order against raw mirrored blocks."""
    from io import StringIO

    _require(result["previous_ranked"] == previous and len(previous) >= 2 and [] in previous,
             "Rerank field differs from original finalists")
    _require(type(result["pairs"]) is int and result["pairs"] > 0, "Invalid rerank pair count")
    event = StringIO(json.dumps(result, allow_nan=False) + "\n")
    counts = dict(races=0, blocks=0, disputed_forks=0)
    _race(event, counts, {tuple(s) for s in previous}, Random(result["seed"]), result["pairs"], stage="rerank")


def _trace(stream, search, roots, report):
    """Stream the planned subsets and keep bounded per-size leaderboards."""
    n, width = report["operations"], search["width"]
    forest = search["forest"]
    seed, pairs = forest["seed"], search["pairs"]
    finalists = {(), tuple(range(n))}
    sparse = []
    for size, progress in report["subsets"].items():
        rng = Random(f"{seed}/sparse/{size}")
        source = combinations(range(n), size)
        leaders = []
        while group := list(islice(source, forest["group_size"])):
            _, times = _race(stream, report, [(), *group], rng, pairs, stage="sparse",
                             swaps=size, offset=progress["done"])
            leaders.extend((times[s] / times[()], s) for s in group)
            leaders = sorted(leaders)[:width]
            progress["done"] += len(group)
        finalists.update(s for _, s in leaders)
        sparse.append(dict(swaps=size, measured=progress["done"], kept=[list(s) for _, s in leaders]))

    outcomes = []
    for root in roots:
        name = root["name"]
        rng = Random(f"{seed}/beam/{name}")
        beam = [tuple(root["active"])]
        finalists.update(beam)
        for sweep in range(1, search["passes"] + 1):
            order = root["order"]
            for i in (order if sweep % 2 else reversed(order)):
                field = set(beam) | {tuple(sorted(set(s) ^ {i})) for s in beam}
                beam, _ = _race(stream, report, field, rng, pairs, width=width, recheck=search["recheck"],
                                stage="branch", root=name, sweep=sweep, operation=i, parents=[list(s) for s in beam])
                report["branches"] += 1
                report["roots"][name]["done"] += 1
        finalists.update(beam)
        outcomes.append(dict(root=name, kept=[list(s) for s in beam]))

    ranked, times = _race(stream, report, finalists, Random(seed), max(4, pairs), stage="final")
    _require(not stream.readline(), "Unexpected record after final")
    selected = next(s for s in ranked if s)
    report.update(finalists=len(ranked), selected=list(selected), default_won=not ranked[0])
    return dict(roots=outcomes, sparse=sparse, finalists=len(ranked), selected=list(selected),
                disputed_forks=report["disputed_forks"], default_ms=times[()], all_ms=times[tuple(range(n))],
                candidate_ms=times[selected], default_won=not ranked[0], step_speedup=times[()] / times[selected],
                eligible=n, matched=n, forks=report["branches"])


def _check(folder, expected_candidates, report, *, recover_export=False):
    request = _load(folder / "request.json")
    _require(request["strategy"] == "forest" and not request.get("finalist_source"), "Expected a forest search")
    search = request["search"]
    cfg = search["forest"]
    _require(all(type(value) is int and value >= minimum for value, minimum in (
        (cfg["max_swaps"], 2), (cfg["group_size"], 1), (cfg["seed"], 0), (search["pairs"], 1),
        (search["width"], 1), (search["passes"], 1), (search["recheck"], 0), (search["steps"], 1),
        (search["warmup"], 0), (request["workspace_mib"], 1))), "Expected forest with --max-swaps >= 2")
    if not (folder / "operations.json").is_file():
        raise _Pending("operations.json")
    manifest = _load(folder / "operations.json")
    ops, stack = manifest["operations"], manifest["stack"]
    workspace = request["workspace_mib"] * 2**20
    _require(not manifest["unmatched"], "Some eligible candidates were not measured on this model")
    legacy = all("calls" not in op and "layout" not in op for op in ops)
    descriptors, records = _pool(request["candidates"], stack, workspace, legacy)
    _require(descriptors == ops, "Operation pool or engine settings changed")
    if expected_candidates is not None:
        expected, _ = _pool(expected_candidates, stack, workspace, legacy)
        _require(expected == ops, "Different external candidate pool")
        report["expected_candidates"] = str(expected_candidates)

    prior = _prior(cfg["prior_path"], stack, ops)
    roots = make_roots(ops, seed=cfg["seed"], names=cfg["names"], prior=prior)
    starts = {tuple(r["active"]) for r in roots}
    _require(len(starts) >= 2 and roots == manifest["roots"], "Wrong or incomplete multi-root schedule")
    n = len(ops)
    report.update(operations=n, distinct_starts=len(starts), branches=0, races=0, disputed_forks=0, blocks=0,
                  expected_branches=n * len(roots) * search["passes"],
                  roots={r["name"]: dict(done=0, total=n * search["passes"]) for r in roots},
                  subsets={k: dict(done=0, total=math.comb(n, k)) for k in range(1, min(n, cfg["max_swaps"]) + 1)})
    trace = folder / "tree.jsonl"
    if not trace.is_file():
        raise _Pending("tree.jsonl")
    with trace.open(encoding="utf-8") as stream:
        summary = _trace(stream, search, roots, report)
    if recover_export and not (folder / "screened.json").is_file():
        from optimize_cudnn.engine_search import decisions
        from optimize_cudnn.profiles import write_json

        with trace.open(encoding="utf-8") as stream:
            write_json(folder / "decisions.json", decisions(ops, map(json.loads, stream), summary["selected"]))
        write_json(folder / "screened.json", dict(schema_version=1, stack=stack, timing_method=TIMING_METHOD,
                                                 stage="tree", results=[records[i] for i in summary["selected"]],
                                                 summary=summary))
    if not (folder / "screened.json").is_file():
        raise _Pending("screened.json")
    screened = _load(folder / "screened.json")
    _require(screened["schema_version"] == 1 and screened["stack"] == stack and screened["stage"] == "tree"
             and screened["timing_method"] == TIMING_METHOD and screened["summary"] == summary
             and screened["results"] == [records[i] for i in summary["selected"]], "Inconsistent screened.json")
    report.update(complete=True, status="complete")


def check(folder, expected_candidates=None):
    """Return counts from a verified prefix, including when the run is incomplete."""
    folder = Path(folder)
    report = dict(folder=str(folder), complete=False)
    try:
        _check(folder, expected_candidates, report)
    except _Pending as pending:
        report.update(status="incomplete", waiting_for=pending.args[0])
        if (folder / "screened.json").exists() and pending.args[0] != "screened.json":
            report.update(status="invalid", error="Missing records despite a completed export")
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, ArithmeticError) as exc:
        report.update(status="invalid", error=str(exc))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--expected-candidates", type=Path, help="Verify against a second candidate file")
    parser.add_argument("--output", type=Path, help="Also save a combined JSON report in a new file")
    args = parser.parse_args(argv)
    if len(args.folders) != 1 and args.expected_candidates:
        parser.error("--expected-candidates requires a single search")
    reports = [check(path, args.expected_candidates) for path in args.folders]
    result = dict(complete=all(r["complete"] for r in reports), runs=reports)
    for report in reports:
        print(json.dumps(report, allow_nan=False))
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    return 2 if any(r["status"] == "invalid" for r in reports) else int(not result["complete"])


if __name__ == "__main__":
    raise SystemExit(main())
