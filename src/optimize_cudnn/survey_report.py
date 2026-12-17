"""Summarize version-dependent proposal changes, optionally joining locally tested winners."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from packaging.version import Version

from .engine_suite import _digest
from .profiles import write_json
from .survey_tune import _key


_MODES = ("A", "B", "FALLBACK")


def register(commands):
    cmd = commands.add_parser("survey-report", help="Compare ranked cuDNN recommendations across builds")
    cmd.add_argument("--database", type=Path, required=True)
    cmd.add_argument("--output", type=Path, required=True)
    cmd.add_argument("--winners", type=Path, help="Optional survey-tune JSON to trace each winner's origins")
    cmd.add_argument("--signature", help="Focus on one graph SHA-256 prefix")
    cmd.set_defaults(handler=_run)


def _describe(key):
    if not key:
        return None
    return dict(engine=key[0], knobs=json.loads(key[1]))


def _report(db, prefix=None, winners=None):
    builds = sorted([b for b, in db.execute("SELECT build FROM sources WHERE kind='capture'")], key=Version)
    graphs = [(sig, json.loads(graph)) for sig, graph in db.execute(
        "SELECT signature,graph FROM operations ORDER BY signature") if not prefix or sig.startswith(prefix.lower())]
    if not graphs or (prefix and len(graphs) != 1):
        raise ValueError(f"Expected a matching operation or unique prefix, found {len(graphs)}")
    selected = {}
    target = None
    if winners:
        target = winners["stack"]["cudnn_build"]
        for row in winners["results"]:
            recipe = row["recipe"]
            sig = row["signature"]
            if sig != _digest(row["graph"]) or recipe["signature"] != sig or recipe["stack"] != winners["stack"]:
                raise ValueError("Inconsistent winner metadata")
            selected[sig] = (row["speedup"], _key(recipe["engine_id"], recipe["knobs"]))
    operations = []
    changed_first = Counter()
    changed_set = Counter()
    for sig, graph in graphs:
        coverage = dict(db.execute("SELECT build,status FROM coverage WHERE signature=?", (sig,)))
        values = defaultdict(list)
        union = set()
        for build, mode, engine, knobs in db.execute(
                "SELECT build,mode,engine_id,knobs FROM proposals WHERE signature=? ORDER BY build,mode,rank",
                (sig,)):
            values[build, mode].append((engine, knobs))
            union.add((engine, knobs))
        row = dict(signature=sig, operation=graph["finalizeMode"], tensors=[
            dict(name=t["name"], shape=t["dim"], dtype=t.get("dataType")) for t in graph["tensors"]],
            unique_candidates=len(union), observed_builds=len(coverage), changes={})
        for mode in _MODES:
            changes = []
            previous = None
            for build in builds:
                if coverage.get(build) != "ok":
                    previous = None
                    continue
                configs = values[build, mode]
                if previous is not None:
                    prior = values[previous, mode]
                    if prior != configs:
                        changes.append(dict(before=previous, after=build,
                                            first_before=_describe(prior[0] if prior else None),
                                            first_after=_describe(configs[0] if configs else None),
                                            added=len(set(configs) - set(prior)), removed=len(set(prior) - set(configs))))
                previous = build
            if any(c["first_before"] != c["first_after"] for c in changes):
                changed_first[mode] += 1
            if any(c["added"] or c["removed"] for c in changes):
                changed_set[mode] += 1
            row["changes"][mode] = changes
        if sig in selected:
            speedup, key = selected[sig]
            origins = [dict(build=b, mode=m, rank=choices.index(key) + 1)
                       for (b, m), choices in values.items() if key in choices]
            row["winner"] = dict(**_describe(key), speedup=speedup, origins=origins,
                                 target_suggested=(any(key in values[target, m] for m in _MODES)
                                                   if coverage.get(target) == "ok" else None))
        operations.append(row)
    summary = dict(builds=builds, operations=len(operations), candidates=sum(
        row["unique_candidates"] for row in operations), first_changed=dict(changed_first),
        membership_changed=dict(changed_set), target=target,
        winners=sum("winner" in row for row in operations),
        winners_outside_target_lists=sum(row.get("winner", {}).get("target_suggested") is False
                                         for row in operations))
    return dict(schema_version=1, summary=summary, operations=operations)


def _run(args):
    if any(p and p.resolve() == args.output.resolve() for p in (args.database, args.winners)):
        raise ValueError("Write the survey report to a separate path")
    winners = json.loads(args.winners.read_text()) if args.winners else None
    try:
        with closing(sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            report = _report(db, args.signature, winners)
    except sqlite3.Error as exc:
        raise RuntimeError(f"Survey report database error ({exc})") from exc
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError(f"Invalid survey report input ({exc})") from exc
    write_json(args.output, report)
    print(json.dumps(report["summary"]))
    return 0
