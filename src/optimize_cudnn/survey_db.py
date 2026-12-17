"""Build a searchable, resumable survey index from local cuDNN observations."""

from __future__ import annotations

from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3

from packaging.version import Version

from .engine_suite import _digest
from .engine_tuning import _config
from .survey_tune import _axes, _json, _key


def register(commands):
    cmd = commands.add_parser("survey-index", help="Index survey and PyTorch observations by graph and build")
    cmd.add_argument("--database", required=True, type=Path)
    cmd.add_argument("--inputs", nargs="+", type=Path, action="extend", default=[],
                     help="Survey JSON or native observations from examples/survey_native.py")
    cmd.set_defaults(handler=_run)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS sources(
 build TEXT, kind TEXT, digest TEXT, stack TEXT, frontend TEXT, status TEXT,
 PRIMARY KEY(build,kind));
CREATE TABLE IF NOT EXISTS operations(
 signature TEXT PRIMARY KEY, graph TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS coverage(
 build TEXT, signature TEXT REFERENCES operations, status TEXT, errors TEXT, engine_count INTEGER,
 PRIMARY KEY(build,signature));
CREATE TABLE IF NOT EXISTS proposals(
 build TEXT, signature TEXT REFERENCES operations, mode TEXT, rank INTEGER,
 engine_id INTEGER, knobs TEXT, PRIMARY KEY(build,signature,mode,rank)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS by_operation ON proposals(signature,engine_id,knobs);
CREATE TABLE IF NOT EXISTS domains(
 build TEXT, signature TEXT REFERENCES operations, engine_id INTEGER, domains TEXT, size TEXT,
 PRIMARY KEY(build,signature,engine_id)) WITHOUT ROWID;
"""


def _operation(db, row):
    sig = row["signature"]
    if sig != _digest(row["graph"]):
        raise ValueError("Graph digest mismatch")
    db.execute("INSERT OR IGNORE INTO operations VALUES (?,?)", (sig, _json(row["graph"])))
    return sig


def _inventory(db, build, doc):
    signatures = doc["signatures"]
    if (not signatures or signatures != [g["signature"] for g in doc["graphs"]]
            or len(signatures) != len(set(signatures))):
        raise ValueError("Expected complete, unique graph records")
    for row in doc["graphs"]:
        sig = _operation(db, row)
        errors = dict(row["mode_errors"])
        if "error" in row:
            errors["graph"] = row["error"]
        if set(row["heuristics"]) != {"A", "B", "FALLBACK"}:
            raise ValueError("Unexpected heuristic modes")
        for mode, configs in row["heuristics"].items():
            db.executemany("INSERT INTO proposals VALUES(?,?,?,?,?,?)", (
                (build, sig, mode, rank, *_key(engine, knobs))
                for rank, (engine, knobs) in enumerate(configs, 1)))
        if [e["engine"] for e in row["engines"]] != list(range(row["num"])):
            raise ValueError("Missing or unordered engine records")
        for item in row["engines"]:
            engine = item["engine"]
            if "error" in item:
                errors[f"engine_{engine}"] = item["error"]
                continue
            axes = _axes(item["domains"])
            size = math.prod(axis[-1] for axis in axes)
            if size != item["size"]:
                raise ValueError("Inconsistent Cartesian domain size")
            db.execute("INSERT INTO domains VALUES(?,?,?,?,?)",
                       (build, sig, engine, _json(item["domains"]), str(size)))
        db.execute("INSERT INTO coverage VALUES(?,?,?,?,?)",
                   (build, sig, row["status"], _json(errors), row["num"]))


def _native(db, build, kind, plans):
    if not isinstance(plans, list) or not plans:
        raise ValueError("Expected nonempty native plans")
    seen = set()
    for rank, row in enumerate(plans, 1):
        sig = _operation(db, row)
        engine, knobs = _key(*_config(row["engine"]))
        if (sig, engine, knobs) not in seen:
            db.execute("INSERT INTO proposals VALUES(?,?,?,?,?,?)", (build, sig, kind, rank, engine, knobs))
            seen.add((sig, engine, knobs))


def _import(db, path):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if db.execute("SELECT 1 FROM sources WHERE digest=?", (digest,)).fetchone():
        return False
    doc = json.loads(data)
    stack = doc["stack"]
    build = stack["cudnn_build"]
    kind = doc.get("policy", "capture")
    release = Version(build).release
    if len(release) != 4:
        raise ValueError("Supply a cuDNN version including its build number")
    api = release[0] * 10000 + release[1] * 100 + release[2]
    if (doc["schema_version"] != 1 or kind not in {"capture", "default", "search"}
            or not stack["gpu"] or stack["cudnn"] != api
            or stack["cudnn_runtime"] != list(release[:3])
            or stack["settings"]["cudnn_benchmark"] != (kind == "search")):
        raise ValueError("Unexpected survey metadata or version mismatch")
    for key in ("before", "after"):
        evidence = doc[key]
        if (evidence["wheel_build"] != build or not evidence["cudnn_library_paths"]
                or (kind == "capture" and evidence["frontend_backend_version"] != api)):
            raise ValueError("Build evidence mismatch")
    prior = db.execute("SELECT kind,stack FROM sources WHERE build=?", (build,)).fetchall()
    for other, raw in prior:
        earlier = json.loads(raw)
        if any(earlier[k] != stack[k] for k in ("cuda", "torch", "gpu", "driver")):
            raise ValueError("Use a separate database for a different stack on the same build")
        if other == kind:
            raise ValueError(f"{build} {kind} already indexed with different contents. Use a fresh database.")
    with db:
        if kind == "capture":
            _inventory(db, build, doc)
        else:
            _native(db, build, kind, doc["plans"])
        db.execute("INSERT INTO sources VALUES(?,?,?,?,?,?)",
                   (build, kind, digest, _json(stack), doc.get("frontend"), doc.get("status", "ok")))
    return True


def _summary(db):
    def count(query):
        return db.execute("SELECT count(*) FROM " + query).fetchone()[0]

    return dict(sources=dict(db.execute("SELECT kind,count(*) FROM sources GROUP BY kind")),
                operations=count("operations"), surveyed=count("coverage"),
                partial_or_unsupported=count("coverage WHERE status!='ok'"),
                domains=count("domains"), proposals=count("proposals"),
                unique_candidates=count("(SELECT DISTINCT signature,engine_id,knobs FROM proposals)"))


def _run(args):
    if not args.inputs and not args.database.is_file():
        raise ValueError("Provide --inputs to create a new survey database")
    if any(path.resolve() == args.database.resolve() for path in args.inputs):
        raise ValueError("Output database must differ from inputs")
    args.database.parent.mkdir(parents=True, exist_ok=True)
    try:
        with closing(sqlite3.connect(args.database, timeout=30)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            db.executescript(_SCHEMA)
            added = 0
            for path in args.inputs:
                try:
                    added += _import(db, path)
                except (KeyError, IndexError, TypeError, AttributeError, ValueError) as exc:
                    raise ValueError(f"{path} is not a valid survey input ({exc})") from exc
            print(json.dumps(dict(added=added, **_summary(db)), sort_keys=True))
    except sqlite3.Error as exc:
        raise RuntimeError(f"Survey index error ({exc})") from exc
    return 0
