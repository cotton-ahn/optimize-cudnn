"""Paired checks of locally tuned engines through eager PyTorch operators."""
from __future__ import annotations

from functools import partial
import math
from statistics import median
from time import perf_counter

from .engine_suite import _digest
from .engine_tuning import _describe


def _operator(torch, spec, device):
    """Reconstruct only the two actual inputs for the requested direction."""
    mode, (x, w, y), attrs, groups = spec
    dtype = torch.float16 if x["dataType"] == "CUDNN_DATA_HALF" else torch.float32
    # Use independent input data without consuming the caller's random stream.
    generator = torch.Generator(device=device).manual_seed(42821)

    def tensor(desc):
        t = torch.empty_strided(desc["dim"], desc["stride"], dtype=dtype, device=device)
        return t.normal_(0, .05, generator=generator)

    if mode == "CONV_FORWARD":
        fn = partial(torch.nn.functional.conv2d, tensor(x), tensor(w), groups=groups, **attrs)
        output = y
    elif mode == "CONV_BWD_DATA":
        fn = partial(torch.nn.grad.conv2d_input, x["dim"], tensor(w), tensor(y), groups=groups, **attrs)
        output = x
    else:
        fn = partial(torch.nn.grad.conv2d_weight, tensor(x), w["dim"], tensor(y), groups=groups, **attrs)
        output = w
    return fn, output, dtype


def _block(op, stream, start, end, repeats):
    stream.synchronize()
    before = perf_counter()
    start.record(stream)
    for _ in range(repeats):
        op()
    end.record(stream)
    end.synchronize()
    wall = (perf_counter() - before) * 1000
    return start.elapsed_time(end) / repeats, wall / repeats


def _pair(order, blocks):
    pair = {"order": order}
    for index, suffix in enumerate(("_ms", "_wall_ms")):
        a = sum(block[index] for label, block in zip(order, blocks) if label == "A") / 2
        b = sum(block[index] for label, block in zip(order, blocks) if label == "B") / 2
        pair["baseline" + suffix] = a
        pair["candidate" + suffix] = b
        pair["speedup" if index == 0 else "wall_speedup"] = a / b
    return pair


def _summarize(pairs, min_speedup):
    times = {key: median(p[key] for p in pairs)
             for key in ("baseline_ms", "candidate_ms", "baseline_wall_ms", "candidate_wall_ms")}
    cuda = median(p["speedup"] for p in pairs)
    wall = median(p["wall_speedup"] for p in pairs)
    wins = sum(min(p["speedup"], p["wall_speedup"]) > 1 for p in pairs)
    required = math.ceil(2 * len(pairs) / 3)
    if wins < required:
        status = "inconsistent_pairs"
    elif min(cuda, wall) < min_speedup:
        status = "insufficient_speedup"
    else:
        status = "accepted"
    return dict(times, status=status, paired_speedup=cuda, paired_wall_speedup=wall,
                winning_rounds=wins, required_rounds=required)


def _check_calls(session, report, before, label, count):
    after = session.stats()
    delta = after["executions"] - before[0]
    report["executions"] += delta
    if after["failures"] != before[1] or len(after["errors"]) != before[2]:
        return "replay_error"
    if label == "A" and delta:
        return "baseline_substituted"
    if label == "B" and (delta != count or report["signature"] not in after["matches"]):
        return "replay_mismatch"
    return None


def _counters(session):
    stats = session.stats()
    return stats["executions"], stats["failures"], len(stats["errors"])


def check_operator(session, row, *, rounds=6, repeats=32, min_speedup=1.05):
    """Compare default (A) and the chosen engine (B) on a single isolated CUDA device.

    One round averages two blocks per arm in ABBA or BAAB order. Each block
    measures repeated PyTorch dispatches with one CUDA event pair and a host
    timer ending after synchronization. The session must have no concurrent
    users. CUDA runtime errors propagate after restoring session selection.
    """
    if (type(rounds) is not int or rounds < 1 or type(repeats) is not int or repeats < 1
            or not math.isfinite(min_speedup) or min_speedup < 1):
        raise ValueError("Expected positive rounds and repeats and finite min_speedup >= 1")
    signature = row["signature"]
    if signature != _digest(row["graph"]):
        raise ValueError("Graph signature mismatch")
    spec = _describe(row["graph"])
    report = dict(signature=signature, rounds=rounds, repeats=repeats, min_speedup=min_speedup,
                  baseline_ms=None, candidate_ms=None, paired_speedup=None, baseline_wall_ms=None,
                  candidate_wall_ms=None, paired_wall_speedup=None, executions=0, timed_executions=0, pairs=[])
    installed = session.records.get(signature)
    if (installed is None or installed["recipe"] != row["recipe"] or installed["baseline"] != row["baseline"]):
        return dict(report, status="recipe_mismatch")
    torch = session.torch
    if torch.backends.cudnn.benchmark:
        raise ValueError("Operator comparison requires benchmark=False")
    active = {"A": set(), "B": {signature}}
    try:
        with torch.no_grad():
            op, output, dtype = _operator(torch, spec, session.device)
            stream = torch.cuda.current_stream(session.device)
            values = {}
            # Prepare B first, before PyTorch can populate a default-only cache.
            for label in "BA":
                session.set_active(active[label])
                before = _counters(session)
                for _ in range(7):
                    op()
                values[label] = op()
                stream.synchronize()
                error = _check_calls(session, report, before, label, 8)
                if error:
                    return dict(report, status=error)
            if any(t.dtype != dtype or list(t.shape) != output["dim"] or list(t.stride()) != output["stride"]
                   for t in values.values()):
                return dict(report, status="layout_mismatch")
            expected, actual = values["A"], values["B"]
            if not torch.isfinite(expected).all().item() or not torch.isfinite(actual).all().item():
                return dict(report, status="nonfinite_output")
            atol, rtol = (2e-3, 1e-2) if dtype == torch.float16 else (1e-4, 1e-3)
            report.update(atol=atol, rtol=rtol, max_abs_error=(actual.float() - expected.float()).abs().max().item())
            try:
                torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
            except AssertionError as exc:
                return dict(report, status="quality_failed", detail=str(exc)[:400])
            del expected, actual, values
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            # Allocate the lazy event resources outside the first timed group.
            start.record(stream)
            end.record(stream)
            end.synchronize()
            for index in range(rounds):
                order = "BAAB" if index % 2 else "ABBA"
                blocks = []
                for label in order:
                    session.set_active(active[label])
                    before = _counters(session)
                    timing = _block(op, stream, start, end, repeats)
                    error = _check_calls(session, report, before, label, repeats)
                    if error:
                        return dict(report, status=error)
                    if label == "B":
                        report["timed_executions"] += repeats
                    if any(not math.isfinite(value) or value <= 0 for value in timing):
                        return dict(report, status="invalid_timing")
                    blocks.append(timing)
                report["pairs"].append(_pair(order, blocks))
    finally:
        session.set_active(None)
    return dict(report, **_summarize(report["pairs"], min_speedup))
