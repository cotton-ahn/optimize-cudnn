"""Verify the full build-by-operation survey offline, optionally including SQLite.

    python examples/check_survey_coverage.py --runtimes runtimes.json \
        --inputs mobile.json unet.json --captures runs/captures \
        --database runs/survey.sqlite3 --output runs/coverage.json

Use the original runtime manifest, including unavailable builds. Installed
libraries, GPU devices and the original absolute paths are not needed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import tempfile

if __package__:
    from .survey_matrix import _unique
else:
    from survey_matrix import _unique


MODES = ("A", "B", "FALLBACK")
VERSION = re.compile(r"9(?:\.\d+){3}")
INVALID = (ValueError, OSError, TypeError, KeyError, IndexError, AttributeError, OverflowError)


def _version(build):
    return tuple(map(int, build.split(".")))


def _digest(graph):
    return hashlib.sha256(json.dumps(graph, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _compact(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False)


def _baseline(path, index):
    data = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    plans = data if isinstance(data, list) else data["plans"]
    if not plans or any(not isinstance(p["graph"], dict) or p["signature"] != _digest(p["graph"]) for p in plans):
        raise ValueError("Invalid baseline graphs")
    sigs = {p["signature"] for p in plans}
    config = data.get("config", {}) if isinstance(data, dict) else {}
    item = dict(input=index, graphs=len(sigs))
    if re.fullmatch(r"[\w.-]+", str(config.get("model", ""))):
        item["model"] = config["model"]
    if type(config.get("batch_size")) is int:
        item["batch_size"] = config["batch_size"]
    if isinstance(config.get("shape"), list) and all(type(x) is int for x in config["shape"]):
        item["shape"] = config["shape"]
    return item, sigs


def _check_graph(row):
    sig, modes, engines = row["signature"], row["heuristics"], row["engines"]
    if (row["status"] != "ok" or "error" in row or row["mode_errors"] != {}
            or set(modes) != set(MODES) or not isinstance(row["graph"], dict) or _digest(row["graph"]) != sig
            or not engines or row["num"] != len(engines)):
        raise ValueError("Partial or inconsistent graph")
    sizes = []
    for index, engine in enumerate(engines):
        if engine["engine"] != index:
            raise ValueError("Missing engine record")
        if "error" in engine:
            # cuDNN lists global engine IDs, including engines unavailable on this GPU.
            if "CUDNN_STATUS_NOT_SUPPORTED" not in engine["error"]:
                raise ValueError("Unexpected engine query error")
            continue
        axes = engine["domains"]
        if (len({name for name, *_ in axes}) != len(axes)
                or any(not name or step <= 0 or hi < lo for name, lo, hi, step in axes)):
            raise ValueError("Malformed engine domain")
        size = math.prod(1 + (hi - lo) // step for _, lo, hi, step in axes)
        if engine["size"] != size:
            raise ValueError("Wrong domain size")
        sizes.append(size)
    if not sizes or sum(sizes) != row["cartesian"]:
        raise ValueError("Missing engine domains")
    for choices in modes.values():
        if not isinstance(choices, list):
            raise ValueError("Malformed heuristic list")
        for engine, knobs in choices:
            if (type(engine) is not int or not 0 <= engine < len(engines)
                    or not isinstance(knobs, dict) or any(type(v) is not int for v in knobs.values())):
                raise ValueError("Malformed heuristic recommendation")
    return len(engines) - len(sizes)


def _capture(path, build, expected):
    raw = path.read_bytes()
    doc = json.loads(raw, object_pairs_hook=_unique)
    stack = doc["stack"]
    release = _version(build)[:3]
    api = 10000 * release[0] + 100 * release[1] + release[2]
    if (doc["schema_version"] != 1 or stack["cudnn_build"] != build or stack["cudnn"] != api
            or stack["cudnn_runtime"] != list(release) or not stack["gpu"] or stack["settings"]["cudnn_benchmark"]
            or any(doc[key]["wheel_build"] != build or doc[key]["frontend_backend_version"] != api
                   or not doc[key]["cudnn_library_paths"] for key in ("before", "after"))):
        raise ValueError("Runtime evidence mismatch")
    rows = doc["graphs"]
    sigs = [row["signature"] for row in rows]
    if doc["signatures"] != sigs or len(sigs) != len(set(sigs)):
        raise ValueError("Duplicate or inconsistent graph signatures")
    ok = set()
    unsupported = 0
    by_mode = Counter()
    first = {}
    for row in rows:
        try:
            unsupported += _check_graph(row)
        except INVALID:
            continue
        sig = row["signature"]
        ok.add(sig)
        for mode, choices in row["heuristics"].items():
            by_mode[mode] += len(choices)
            first[sig, mode] = choices[0] if choices else None
    complete = (doc["status"] == "ok" and expected == ok == set(sigs)
                and doc.get("statuses", {"ok": len(rows)}) == {"ok": len(rows)})
    summary = dict(status="ok" if complete else "partial", verified=len(expected & ok),
                   missing=len(expected - set(sigs)), unexpected=len(set(sigs) - expected),
                   invalid=len(rows) - len(ok), proposals=dict(by_mode),
                   unsupported_engine_domains=unsupported, sha256=hashlib.sha256(raw).hexdigest())
    return doc, summary, first, expected & ok


def _check_index(db, build, doc, digest):
    source = db.execute("SELECT digest,status,stack,frontend FROM sources WHERE build=? AND kind='capture'",
                        (build,)).fetchone()
    if (not source or source[:2] != (digest, "ok") or json.loads(source[2]) != doc["stack"]
            or source[3] != doc.get("frontend")):
        return False
    coverage = {}
    domains = set()
    proposals = set()
    for row in doc["graphs"]:
        sig = row["signature"]
        unsupported = {f"engine_{e['engine']}": e["error"] for e in row["engines"] if "error" in e}
        coverage[sig] = ("ok", _compact(unsupported), row["num"])
        for e in row["engines"]:
            if "error" not in e:
                domains.add((sig, e["engine"], _compact(e["domains"]), str(e["size"])))
        for mode, choices in row["heuristics"].items():
            for rank, (engine, knobs) in enumerate(choices, 1):
                canonical = {k.removeprefix("CUDNN_KNOB_TYPE_"): v for k, v in knobs.items()}
                proposals.add((sig, mode, rank, engine, _compact(canonical)))
    actual = {s: (status, errors, n) for s, status, errors, n in db.execute(
        "SELECT signature,status,errors,engine_count FROM coverage WHERE build=?", (build,))}
    return (actual == coverage and domains == set(db.execute(
        "SELECT signature,engine_id,domains,size FROM domains WHERE build=?", (build,)))
        and proposals == set(db.execute(
            "SELECT signature,mode,rank,engine_id,knobs FROM proposals WHERE build=? AND mode IN ('A','B','FALLBACK')",
            (build,))))


def _index_coverage(db, builds, expected):
    recorded = {b for b, in db.execute("SELECT build FROM sources WHERE kind='capture'")}
    actual = {s: _digest(json.loads(graph)) for s, graph in db.execute("SELECT signature,graph FROM operations")}
    matching = (recorded == set(builds) and set(actual) == expected
                and all(s == digest for s, digest in actual.items()))
    for table in ("coverage", "domains", "proposals"):
        if {b for b, in db.execute("SELECT DISTINCT build FROM " + table)} != set(builds):
            matching = False
    return dict(complete=matching, builds=len(recorded), graphs=len(actual), verified_builds=[],
                missing_builds=sorted(set(builds) - recorded), unexpected_builds=sorted(recorded - set(builds)))


def check(runtimes, inputs, captures, database=None):
    manifest = json.loads(runtimes.read_bytes(), object_pairs_hook=_unique)
    if (not isinstance(manifest, dict) or not manifest or any(not VERSION.fullmatch(k)
            or not isinstance(v, dict) or not v.get("python") for k, v in manifest.items())):
        raise ValueError("Invalid expected build manifest")
    builds = sorted(manifest, key=_version)
    workloads = [_baseline(path, i) for i, path in enumerate(inputs)]
    expected = set().union(*(sigs for _, sigs in workloads))
    present = {p.stem for p in captures.glob("*.json")}
    partial = {p.name.removesuffix(".json.partial") for p in captures.glob("*.json.partial")}
    report = dict(complete=False, expected_builds=builds, graphs=len(expected),
                  expected_cells=len(builds) * len(expected), verified_cells=0,
                  inputs=[dict(item, verified_cells=0, expected_cells=len(sigs) * len(builds))
                          for item, sigs in workloads], builds={}, verified_builds=[],
                  missing_builds=[b for b in builds if b not in present], partial_builds=[], invalid_builds=[],
                  unexpected_builds=sorted((present | partial) - set(builds)))
    if database is not None:
        report["database"] = dict(complete=False, verified_builds=[])
    db = None
    try:
        if database is not None:
            try:
                db = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
                db.execute("BEGIN")
                report["database"] = _index_coverage(db, builds, expected)
            except (sqlite3.Error, *INVALID):
                report["database"]["error"] = "unreadable_or_invalid_index"
        previous = None
        for build in builds:
            if build in partial:
                report["partial_builds"].append(build)
            if build not in present:
                previous = None
                continue
            try:
                doc, info, first, valid = _capture(captures / f"{build}.json", build, expected)
            except INVALID:
                report["invalid_builds"].append(build)
                previous = None
                continue
            report["builds"][build] = info
            report["verified_cells"] += len(valid)
            for out, (_, sigs) in zip(report["inputs"], workloads):
                out["verified_cells"] += len(sigs & valid)
            if info["status"] != "ok" or build in partial:
                if build not in partial:
                    report["partial_builds"].append(build)
                previous = None
                continue
            report["verified_builds"].append(build)
            if previous is not None:
                info["first_choice_changes"] = {m: sum(first[s, m] != previous[s, m] for s in expected)
                                                for m in MODES}
            previous = first
            if db is not None and "error" not in report["database"]:
                try:
                    if _check_index(db, build, doc, info["sha256"]):
                        report["database"]["verified_builds"].append(build)
                except (sqlite3.Error, *INVALID):
                    report["database"]["error"] = "invalid_index_contents"
        if database is not None:
            info = report["database"]
            info["complete"] = info["complete"] and info["verified_builds"] == builds
            info["unverified_builds"] = [b for b in builds if b not in info["verified_builds"]]
        report["complete"] = (report["verified_builds"] == builds and not report["unexpected_builds"]
                              and (database is None or report["database"]["complete"]))
        return report
    finally:
        if db is not None:
            db.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtimes", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    dest = args.output.resolve()
    if dest.parent == args.captures.resolve() or dest in {
            p.resolve() for p in [args.runtimes, args.database, *args.inputs] if p is not None}:
        parser.error("Write the report separately from the captures, inputs and index")
    try:
        report = check(args.runtimes, args.inputs, args.captures, args.database)
    except INVALID:
        report = dict(complete=False, error="invalid_runtime_manifest_or_baseline")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=dest.parent, delete=False) as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(dest)
    print(_compact({key: val for key, val in report.items() if key not in {"inputs", "builds"}}))
    return int(not report["complete"])


if __name__ == "__main__":
    raise SystemExit(main())
