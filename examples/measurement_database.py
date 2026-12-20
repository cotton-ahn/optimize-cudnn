"""Accumulate paired model measurements from completed searches, offline.

    python examples/measurement_database.py --database runs/steps.db runs/a runs/b

Re-import a run to append new training pairs or ablations. Exact copies are
idempotent. Include the original search alongside any engine-finalist folders.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

if __package__:
    from .export_engine_learning import rows
else:
    from export_engine_learning import rows


_SCHEMA = """
CREATE TABLE IF NOT EXISTS measurement_corpus_v1 (version INTEGER PRIMARY KEY CHECK(version = 1));
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, path TEXT, model TEXT, shape TEXT, batch_size INTEGER,
    precision TEXT, seed INTEGER, stack TEXT, strategy TEXT, request TEXT, trace_sha256 TEXT
);
CREATE TABLE IF NOT EXISTS operations (
    run_id TEXT REFERENCES runs, operation INTEGER, signature TEXT, descriptor TEXT,
    PRIMARY KEY (run_id, operation), UNIQUE (run_id, signature)
);
CREATE TABLE IF NOT EXISTS comparisons (
    run_id TEXT REFERENCES runs, stage TEXT, scope TEXT, seed INTEGER,
    operation INTEGER, source TEXT, timings TEXT, target TEXT, log_speedup REAL,
    PRIMARY KEY (run_id, source),
    FOREIGN KEY (run_id, operation) REFERENCES operations
);
CREATE UNIQUE INDEX IF NOT EXISTS one_singleton ON comparisons(run_id, operation)
    WHERE stage = 'sparse' AND operation IS NOT NULL;
"""


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _trace_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _import_run(db, folder):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    request, manifest, screened = map(read, ("request.json", "operations.json", "screened.json"))
    config = request["workload"]
    stack = screened["stack"]
    trace = _trace_hash(folder / "tree.jsonl")
    # Moving the run, copying its directory or appending pairs.json should
    # preserve its identity. A rerun with fresh timings has a different trace.
    workload = {k: v for k, v in config.items() if k not in {"data_dir", "cache_dir", "trace_dir"}}
    identity = [workload, request["strategy"], request["search"], bool(request.get("finalist_source")),
                screened["summary"]["selected"], stack, manifest, trace]
    run = hashlib.sha256(_json(identity).encode()).hexdigest()
    db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(run_id) DO NOTHING", (
        run, str(folder), config["model"], _json(config["shape"]), config["batch_size"], config["precision"],
        config["seed"], _json(stack), request["strategy"], _json(request), trace))
    db.executemany("INSERT INTO operations VALUES (?,?,?,?) ON CONFLICT(run_id,operation) DO NOTHING", (
        (run, i, op["signature"], _json(op)) for i, op in enumerate(manifest["operations"])))

    for row in rows(folder):
        src = dict(row["source"])
        del src["run"]  # stored separately in runs.path
        single = not src["fixed"] and len(src["added"]) == 1
        index = src["added"][0] if single else None
        if src["stage"] == "sparse" and src.get("swaps", len(src["added"])) != len(src["added"]):
            raise ValueError("Sparse comparison has inconsistent swap count")
        source, times, target = _json(src), _json(row["timings"]), _json(row["target"])
        prev = db.execute("SELECT timings,target FROM comparisons WHERE run_id=? AND source=?",
                          (run, source)).fetchone()
        if prev is None:
            db.execute("INSERT INTO comparisons VALUES (?,?,?,?,?,?,?,?,?)", (
                run, src["stage"], row["scope"], src["seed"], index, source, times,
                target, row["target"]["log_speedup"]))
        elif prev != (times, target):
            raise ValueError(f"Conflicting repeated measurement in {folder} for {source}")


def ingest(db_path, folders):
    """Import the given runs atomically and return cumulative and added counts."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=30)) as db, db:
        tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if tables and "measurement_corpus_v1" not in tables:
            raise ValueError("Choose a separate database for model measurements")
        db.execute("PRAGMA foreign_keys = ON")
        db.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA)
        before = db.execute("SELECT count(*) FROM comparisons").fetchone()[0]
        for folder in folders:
            _import_run(db, Path(folder).resolve())
        counts = dict(db.execute("SELECT stage,count(*) FROM comparisons GROUP BY stage"))
        total = sum(counts.values())
        return dict(runs=db.execute("SELECT count(*) FROM runs").fetchone()[0],
                    added=total - before, comparisons=total, stages=counts)


def single_switches(db_path, stack, exclude_models=()):
    """Yield single replacements against default, for the exact runtime only."""
    query = """
        SELECT r.run_id, r.path, r.model, r.shape, r.batch_size, r.precision,
               c.seed, o.descriptor, c.log_speedup
        FROM comparisons c JOIN runs r USING(run_id) JOIN operations o USING(run_id, operation)
        WHERE r.stack=? AND c.stage='sparse' AND c.scope='step'
        ORDER BY r.run_id, c.operation
    """
    excluded = set(exclude_models)
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        for run, folder, model, shape, batch, precision, seed, descriptor, score in db.execute(query, (_json(stack),)):
            if model in excluded:
                continue
            op = json.loads(descriptor)
            op.setdefault("calls", 1)
            yield dict(run=run, path=folder, model=model, shape=json.loads(shape), batch_size=batch,
                       precision=precision, seed=seed, op=op, log_speedup=score)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args(argv)
    print(_json(ingest(args.database, args.runs)))


if __name__ == "__main__":
    main()
