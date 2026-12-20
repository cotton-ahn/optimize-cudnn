"""Check a survey-tune export against its baseline, survey index and local timing state.

Every distinct recommendation is counted once per operation, even when several
builds or modes returned it. A failed attempt counts towards coverage. Only
stored, locally validated recipes may appear in the exported winners.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
import sys

from optimize_cudnn.engine_suite import _capture, _digest
from optimize_cudnn.engine_tuning import _config
from optimize_cudnn.frontend import TIMING_METHOD
from optimize_cudnn.profiles import write_json
from optimize_cudnn.survey_tune import _key


PAIR = {"9.10.2.21", "9.29.0.40"}
MODES = {"A", "B", "FALLBACK"}
IDENTITY = ("schema_version", "stack", "frontend", "repeats", "timing_method", "workspace_mib", "max_vram_fraction")


def _connect(path):
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("BEGIN")
    return conn


def _build_order(build):
    return tuple(map(int, build.split(".")))


def _winning_key(row):
    recipe = row["recipe"]
    return _key(recipe["engine_id"], recipe["knobs"])


def _verified(plan, winner, trial, target):
    if not trial or trial["status"] != "ok" or not trial["recipe"]:
        return False
    recipe = winner["recipe"]
    stored = json.loads(trial["recipe"])
    # Knob spellings can differ between native capture and Frontend.
    if _winning_key(winner) != _key(stored["engine_id"], stored["knobs"]):
        return False
    if dict(recipe, knobs={}) != dict(stored, knobs={}):
        return False
    before, after = trial["baseline_ms"], trial["median_ms"]
    return (winner["status"] == "selected" and recipe["signature"] == plan["signature"]
            and winner["graph"] == plan["graph"] and winner.get("calls", 1) == plan.get("calls", 1)
            and _config(winner["baseline"]) == _config(plan["engine"])
            and _winning_key(winner) != _key(*_config(plan["engine"]))
            and recipe["stack"] == target["stack"] and recipe["frontend"] == target["frontend"]
            and recipe["workspace_bytes"] == trial["workspace_bytes"]
            and 0 <= recipe["workspace_bytes"] <= target["workspace_mib"] * 2**20
            and winner["baseline_ms"] == before and recipe["median_ms"] == after
            and math.isfinite(before) and 0 < after < before
            and math.isclose(winner["speedup"], before / after))


def _audit(index, state, plans, export, builds):
    target = {k: export[k] for k in IDENTITY}
    if target["schema_version"] != 1 or target["timing_method"] != TIMING_METHOD:
        raise ValueError("Unsupported timing identity")
    matches = [row["id"] for row in state.execute("SELECT * FROM targets")
               if json.loads(row["identity"]) == target]
    if len(matches) != 1:
        raise ValueError("No unique timing target matches the exported identity")
    target_id, = matches
    graphs = {row["signature"]: row for row in state.execute("SELECT * FROM graphs WHERE target=?", matches)}
    sources = {row["build"] for row in index.execute("SELECT build,stack FROM sources WHERE kind='capture'")
               if json.loads(row["stack"])["cudnn_build"] == row["build"]}
    winners = {row["signature"]: row for row in export["results"]}
    if (len(winners) != len(export["results"]) or not winners.keys() <= plans.keys()
            or export["summary"]["selected"] != len(winners) or export["summary"]["graphs"] != len(plans)):
        raise ValueError("Exported graph list disagrees with baseline or summary")
    missing_builds = sorted(builds - sources, key=_build_order)
    gaps, missing, selected, errors = [], [], [], []
    statuses = Counter()
    origins = Counter(beyond_pair=0, reference_pair=0, no_heuristic=0)
    covered = builds & sources
    for sig, plan in plans.items():
        descriptor = index.execute("SELECT graph FROM operations WHERE signature=?", (sig,)).fetchone()
        if not descriptor or _digest(json.loads(descriptor[0])) != sig:
            errors.append(f"{sig}: missing or inconsistent graph descriptor")
        coverage = {r["build"]: r["status"] for r in index.execute(
            "SELECT build,status FROM coverage WHERE signature=?", (sig,))}
        for build in sorted(builds & sources, key=_build_order):
            if coverage.get(build) != "ok":
                gaps.append(dict(signature=sig, build=build, status=coverage.get(build, "missing")))
                covered.discard(build)
        proposals = defaultdict(list)
        for row in index.execute("SELECT * FROM proposals WHERE signature=?", (sig,)):
            if row["build"] in builds:
                key = _key(row["engine_id"], json.loads(row["knobs"]))
                proposals[key].append(dict(build=row["build"], mode=row["mode"], rank=row["rank"]))

        trials = {}
        graph = graphs.get(sig)
        if graph is None or _key(*json.loads(graph["baseline"])) != _key(*_config(plan["engine"])):
            errors.append(f"{sig}: missing graph or changed baseline in timing state")
        else:
            for trial in state.execute("SELECT * FROM timings WHERE graph=?", (graph["id"],)):
                key = _key(trial["engine_id"], json.loads(trial["knobs"]))
                if key in trials:
                    errors.append(f"{sig}: duplicate normalized timing key {key}")
                if trial["status"]:
                    trials[key] = trial
        for key, evidence in proposals.items():
            if key in trials:
                statuses[trials[key]["status"]] += 1
            else:
                missing.append(dict(signature=sig, engine_id=key[0], knobs=json.loads(key[1]),
                                    builds=sorted({r["build"] for r in evidence}, key=_build_order)))
        if sig in winners:
            winner = winners[sig]
            key = _winning_key(winner)
            trial = trials.get(key)
            valid = _verified(plan, winner, trial, target)
            if not valid:
                errors.append(f"{sig}: winner does not match a validated local recipe")
            provenance = sorted(proposals.get(key, []), key=lambda r: (_build_order(r["build"]), r["mode"], r["rank"]))
            heuristic = {r["build"] for r in provenance if r["mode"] in MODES}
            origin = "reference_pair" if heuristic & PAIR else "beyond_pair" if heuristic else "no_heuristic"
            origins[origin] += 1
            selected.append(dict(signature=sig, engine_id=key[0], knobs=json.loads(key[1]), verified=valid,
                                 source=trial["source"] if trial else None, origin=origin,
                                 builds=sorted(heuristic, key=_build_order), provenance=provenance))
    attempted = sum(statuses.values())
    return dict(complete=not (errors or missing or gaps or missing_builds), target_id=target_id, target=target,
                expected_builds=len(builds), covered_builds=len(covered), graphs=len(plans),
                distinct_proposals=attempted + len(missing), attempted=attempted, statuses=dict(statuses),
                missing_attempts=missing, missing_builds=missing_builds, coverage_gaps=gaps, errors=errors,
                selected=len(selected), winner_origins=dict(origins), winners=selected)


def check(database, baseline, state, winners, runtimes):
    manifest = json.loads(runtimes.read_text())
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("Expected a nonempty runtime manifest")
    export = json.loads(winners.read_text())
    if not isinstance(json.loads(baseline.read_text()), dict):
        raise ValueError("Baseline capture must include the target stack")
    plans = {}
    for plan in _capture(baseline, target=export["stack"]):
        sig = plan["signature"]
        if sig in plans and _config(plan["engine"]) != _config(plans[sig]["engine"]):
            raise ValueError("Ambiguous baseline")
        plans[sig] = plan
    with closing(_connect(database)) as index, closing(_connect(state)) as timings:
        return _audit(index, timings, plans, export, set(manifest))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("database", "baseline", "state", "winners", "runtimes", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    paths = vars(parser.parse_args(argv))
    dest = paths.pop("output")
    if dest.resolve() in {path.resolve() for path in paths.values()}:
        parser.error("Output must differ from inputs")
    try:
        report = check(**paths)
        write_json(dest, report)
    except (KeyError, IndexError, TypeError, ValueError, OSError, sqlite3.Error) as exc:
        print(f"Coverage check failed: {exc}", file=sys.stderr)
        return 2
    fields = ("complete", "covered_builds", "expected_builds", "graphs", "distinct_proposals", "attempted",
              "statuses", "selected", "winner_origins")
    print(json.dumps({key: report[key] for key in fields}, sort_keys=True))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
