"""Use a locally measured cuDNN engine database in a fresh PyTorch process."""
from __future__ import annotations

import atexit
import ctypes as ct
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from threading import Lock

from . import native
from .engine_tuning import _config, _describe
from .runtime import get_stack, stack_key

_session = None
_lock = Lock()
_I = ct.c_int64


class _Rule(ct.Structure):
    _fields_ = [("flags", _I), ("engine", _I), ("workspace", _I), ("count", _I),
                ("keys", _I * 64), ("values", _I * 64), ("signature", ct.c_char * 65)]


_Callback = ct.CFUNCTYPE(ct.c_int, ct.c_char_p, ct.POINTER(_Rule), ct.c_int)


def _signature(graph):
    return hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest()


def _entries(paths, stack, min_speedup, workspace):
    if not math.isfinite(min_speedup) or min_speedup < 1 or workspace < 0:
        raise ValueError("Expected min_speedup >= 1 and a nonnegative workspace limit")
    if not stack.get("cudnn_build") or not stack.get("driver") or not stack.get("gpu"):
        raise ValueError("Cannot identify the loaded cuDNN build, GPU and driver")
    records = {}
    for path in paths:
        db = json.loads(Path(path).read_text())
        if db.get("schema_version") != 1 or db.get("stack") != stack:
            raise ValueError(f"Engine database {path} belongs to a different runtime or schema")
        for row in db["results"]:
            if row["status"] != "selected":
                continue
            recipe = row["recipe"]
            signature = row["signature"]
            if (signature != _signature(row["graph"]) or signature != recipe["signature"]
                    or recipe["stack"] != stack or recipe["schema_version"] != 1):
                raise ValueError("Inconsistent engine, graph or runtime identity")
            _describe(row["graph"])
            _config(row["baseline"])
            if (type(recipe["workspace_bytes"]) is not int or recipe["workspace_bytes"] < 0
                    or type(recipe["engine_id"]) is not int or not 0 <= recipe["engine_id"] < 2**31
                    or not isinstance(recipe["knobs"], dict) or len(recipe["knobs"]) > 64
                    or not all(type(v) is int and -(2**63) <= v < 2**63 for v in recipe["knobs"].values())):
                raise ValueError("Invalid replay engine or workspace")
            base, elapsed = row["baseline_ms"], recipe["median_ms"]
            if not (math.isfinite(base) and 0 < elapsed < base):
                raise ValueError("Invalid replay timings")
            if base / elapsed < min_speedup or recipe["workspace_bytes"] > workspace:
                continue
            if signature not in records or elapsed < records[signature]["recipe"]["median_ms"]:
                records[signature] = row
    return records


def _knob_ids():
    # The Python Frontend enum is dense and differs from cuDNN Backend ABI
    # numbers. Read the same header the interposer was compiled against.
    header = next(path / "cudnn_graph.h" for path in native._headers() if (path / "cudnn_graph.h").is_file())
    fields = re.findall(r"CUDNN_KNOB_TYPE_(\w+)(?:\s+CUDNN_DEPRECATED_ENUM)?\s*=\s*(\d+)", header.read_text())
    return {name: int(value) for name, value in fields if name != "COUNTS"}


def profile_path(stack):
    root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return root / "optimize-cudnn" / "engines" / (_signature(stack) + ".json")


def install(paths, *, device="cuda:0", min_speedup=1., max_workspace_bytes=64 * 1024**2):
    """Explicitly install selected rules for enable() on this exact stack."""
    from .profiles import write_json
    native.preload_overlay()
    stack = stack_key(get_stack(device))
    rows = _entries(paths, stack, min_speedup, max_workspace_bytes)
    if not rows:
        raise ValueError("No eligible rules. Existing profile unchanged")
    records = [{k: v for k, v in row.items() if k != "candidates"} for row in rows.values()]
    path = profile_path(stack)
    write_json(path, {"schema_version": 1, "stack": stack, "results": records})
    return {"entries": len(records), "path": str(path)}


class Replay:
    """One process-wide session. Install before loading PyTorch and before any plan cache fills."""

    def __init__(self, paths, device, min_speedup, workspace):
        start = time.perf_counter()
        self.lib = native.load()
        self.lib.oc_replay.argtypes = [ct.c_void_p]
        self.lib.oc_replay.restype = None
        self.lib.oc_replay_count.restype = ct.c_longlong
        self.lib.oc_replay_active.argtypes = [ct.POINTER(ct.c_char_p), _I]
        self.lib.oc_replay_counts.argtypes = [ct.POINTER(ct.c_char_p), _I, ct.POINTER(_I)]
        import torch
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Replay requires CUDA")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.stack = stack_key(get_stack(str(self.device)))
        if self.stack["settings"]["cudnn_benchmark"]:
            raise ValueError("Replay needs benchmark=False")
        if paths is None:
            paths = [profile_path(self.stack)]
            if not paths[0].is_file():
                raise ValueError("No installed engine database for this runtime. Use engine-install or pass a path.")
        try:
            self.records = _entries(paths, self.stack, min_speedup, workspace)
        except (AttributeError, KeyError, TypeError, OverflowError) as error:
            raise ValueError("Malformed engine-tune database") from error
        ids = _knob_ids()
        if any(key not in ids for r in self.records.values() for key in r["recipe"]["knobs"]):
            raise ValueError("Engine database contains knob names not supported by these cuDNN headers")
        self.choices = {
            sig: [(ids[key], value) for key, value in row["recipe"]["knobs"].items()]
            for sig, row in self.records.items()
        }
        self.matches = {}
        self.errors = []
        self.callback = _Callback(self._lookup)
        self.lib.oc_replay(self.callback)
        self.setup_seconds = time.perf_counter() - start

    def _lookup(self, text, ptr, verify):
        try:
            plan = json.loads(text)
            sig = _signature(plan["operationGraph"])
            row = self.records.get(sig)
            if row is None:
                return 0
            recipe = row["recipe"]
            current = _config(plan["engine"])
            expected = (recipe["engine_id"], recipe["knobs"])
            if verify:
                # Frontend Engine::knobs_set treats choice -1 as unset. Some
                # backend plans serialize these defaults even though the
                # Frontend recipe and the constructed config set no knobs.
                rule = ptr.contents
                if (rule.signature != sig.encode("ascii") or rule.count != len(expected[1])
                        or current[0] != rule.engine or rule.workspace != recipe["workspace_bytes"]
                        or current[0] != expected[0]):
                    return 0
                if current[1] != expected[1] and not (
                    not expected[1] and rule.count == 0 and all(v == -1 for v in current[1].values())
                ):
                    return 0
                self.matches[sig] = {"baseline": row["baseline"]["engineId"], "engine": current[0],
                                     "knobs": current[1], "workspace_bytes": recipe["workspace_bytes"]}
                return 1
            if current != _config(row["baseline"]) or self.torch.cuda.current_device() != self.device.index:
                return 0
            if stack_key(get_stack(str(self.device))) != self.stack:
                return 0
            rule = ptr.contents
            settings = self.stack["settings"]
            rule.flags = int(settings["deterministic_algorithms"] or settings["cudnn_deterministic"])
            if (not settings["cudnn_allow_tf32"] and
                    row["graph"]["tensors"][0]["dataType"] == "CUDNN_DATA_FLOAT"):
                rule.flags |= 2
            rule.engine, rule.workspace = recipe["engine_id"], recipe["workspace_bytes"]
            rule.signature = sig.encode("ascii")
            rule.count = len(self.choices[sig])
            for i, (key, value) in enumerate(self.choices[sig]):
                rule.keys[i], rule.values[i] = key, value
            return 1
        except Exception as exc:
            if len(self.errors) < 8:
                self.errors.append(str(exc))
            return 0

    def set_active(self, signatures: set[str] | None) -> None:
        """Choose which eligible replacements to dispatch in this process.

        None enables all eligible entries. An empty set executes only the
        original cuDNN plans. Verified replacements are still prepared and
        their workspace reserved even when inactive. Calls already dispatched
        keep their choice. Synchronize GPU work at timed comparison boundaries.
        """
        if signatures is not None:
            if not isinstance(signatures, (set, frozenset)):
                raise TypeError("Expected a set of full graph signatures or None")
            signatures = frozenset(signatures)
            if not signatures.issubset(self.records):
                raise ValueError("Unknown or ineligible graph signature")
        with _lock:
            if _session is not self:
                raise RuntimeError("Replay session is closed")
            count = -1 if signatures is None else len(signatures)
            names = (ct.c_char_p * count)(*(s.encode("ascii") for s in signatures)) if count > 0 else None
            if self.lib.oc_replay_active(names, count):
                raise RuntimeError("Could not update the replay selection")

    def execution_counts(self) -> dict[str, int]:
        """Return cumulative successful replacement calls per eligible signature."""
        with _lock:
            if _session is not self:
                raise RuntimeError("Replay session is closed")
            keys = tuple(self.records)
            names = (ct.c_char_p * len(keys))(*(s.encode("ascii") for s in keys))
            totals = (_I * len(keys))()
            if self.lib.oc_replay_counts(names, len(keys), totals):
                raise RuntimeError("Could not read replay counters")
            return dict(zip(keys, totals))

    def stats(self):
        keys = ("executions", "prepared", "failures", "unmatched", "error_line", "error_code")
        counts = {key: self.lib.oc_replay_count(i) for i, key in enumerate(keys)}
        return dict(counts, entries=len(self.records), matches=self.matches, errors=self.errors,
                    setup_seconds=self.setup_seconds)

    def close(self):
        global _session
        with _lock:
            if _session is not self:
                return
            self.lib.oc_replay(None)
            _session = None
            atexit.unregister(self.close)


def enable(database=None, *, device="cuda:0", min_speedup=1.0, max_workspace_bytes=64 * 1024**2):
    """Register matching measured plans from trusted local engine-tune reports before importing torch."""
    global _session
    with _lock:
        if _session is not None:
            raise RuntimeError("Replay is already active")
        paths = None
        if database is not None:
            paths = [database] if isinstance(database, (str, Path)) else list(database)
            if not paths:
                raise ValueError("Supply at least one measured database")
        _session = Replay(paths, device, min_speedup, max_workspace_bytes)
        atexit.register(_session.close)
        return _session
