"""Rank single cuDNN substitutions before timing a new model's training steps.

The caller supplies source runs on the target runtime, excluding the held-out
model. Operator timings are local CUDA Graph measurements available before
model timing. Whole-step measurements only enter via the source labels.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from statistics import median


def _identity(op):
    # The signature covers the full operation descriptor, including strides.
    # Calls and microbenchmarks can change without a change in engine settings.
    keys = ("signature", "baseline", "engine_id", "knobs", "workspace_bytes", "direction", "tensors")
    return json.dumps([op[k] for k in keys], allow_nan=False, sort_keys=True)


def _features(op):
    before, after, calls = op["baseline_ms"], op["candidate_ms"], op["calls"]
    if (not all(math.isfinite(t) and t > 0 for t in (before, after))
            or type(calls) is not int or calls < 1):
        raise ValueError("Expected positive operator timings and a positive call count")
    direction = op["direction"]
    base, engine = op["baseline"]["engineId"], op["engine_id"]
    values = Counter({
        "calls": math.log2(calls), "baseline": math.log(before),
        "total_saved_ms": calls * (before - after), "operator_gain": math.log(before / after),
        "workspace": math.log1p(op["workspace_bytes"]),
        "same_engine": int(base == engine), direction: 1,
        f"from/{direction}/{base}": 1, f"to/{direction}/{engine}": 1,
        f"choice/{direction}/{engine}/{json.dumps(op['knobs'], sort_keys=True)}": 1,
    })
    for name, dims in op["tensors"].items():
        kind = name.removeprefix("d")
        for axis, dim in enumerate(dims):
            values[f"{kind}/{axis}"] = math.log2(dim)
        if len(dims) == 4:
            values[f"{kind}/channel_multiple_8"] = int(dims[1] % 8 == 0)
            if kind == "W":
                values["pointwise"] = int(dims[2] == dims[3] == 1)
                values["one_channel_per_group"] = int(dims[1] == 1)
            strides = op.get("layout", {}).get(name)
            if strides:
                values[f"{kind}/unit_channel_stride"] = int(strides[1] == 1)
    return values


def _fit(samples):
    """Fit a source-only ridge regression with equal total weight per run."""
    import numpy as np

    columns = sorted({k for _, row, _ in samples for k in row})
    counts = Counter(run for run, _, _ in samples)
    weights = np.array([1 / counts[run] for run, _, _ in samples])
    weights /= weights.sum()
    x = np.array([[row[k] for k in columns] for _, row, _ in samples], dtype=float)
    y = np.array([label for _, _, label in samples])
    center, intercept = weights @ x, weights @ y
    scale = np.sqrt(weights @ (x - center) ** 2)
    # Constant columns cannot teach us how the new model reacts to a change.
    scale[scale < 1e-8] = np.inf
    x = (x - center) / scale
    weighted = x.T * weights
    coefficients = np.linalg.solve(weighted @ x + np.eye(len(columns)), weighted @ (y - intercept))

    def predict(row):
        target = np.array([row[k] for k in columns])
        z = np.clip((target - center) / scale, -3, 3)
        return float(intercept + z @ coefficients)

    return predict


def rank(training, targets):
    """Return every target candidate ordered by estimated log(off_ms / on_ms).

    Each training record contains model, run, op and log_speedup. Labels must
    compare a single enabled setting to default with every other setting fixed
    at default. Targets contain only the op dictionaries. An exact match is
    evidence from another run, never permission to bypass on-device validation.
    """
    targets = list(targets)
    signatures = [op["signature"] for op in targets]
    if len(set(signatures)) != len(signatures):
        raise ValueError("Expected one target candidate per signature")
    if not targets:
        return []
    evidence = defaultdict(list)
    samples = []
    seen = set()
    for record in training:
        op = record["op"]
        run = (record["model"], record["run"])
        label = record["log_speedup"]
        if not math.isfinite(label):
            raise ValueError("Expected a finite source log speedup")
        identity = _identity(op)
        if (run, identity) in seen:
            raise ValueError("Duplicate single-switch measurement in a source run")
        seen.add((run, identity))
        evidence[identity].append(label)
        samples.append((run, _features(op), label))
    if not samples:
        raise ValueError("At least one source measurement is required")
    predict = _fit(samples)
    results = []
    for op in targets:
        estimate = predict(_features(op))
        observations = evidence[_identity(op)]
        n = len(observations)
        exact = median(observations) if n else None
        # Heuristic shrinkage: one matching run and the regression have equal
        # weight. Several matching runs put more weight on their median.
        score = (estimate + n * exact) / (n + 1) if n else estimate
        results.append(dict(signature=op["signature"], predicted_log_speedup=score, exact_sources=n,
                            exact_log_speedup=exact, regression_log_speedup=estimate))
    return sorted(results, key=lambda row: (-row["predicted_log_speedup"], row["signature"]))
