"""Bounded direct engine proposals from cuDNN's backend knob domains."""

from __future__ import annotations

from collections import deque
from itertools import islice
from math import gcd, prod
from operator import index


def _spread(count):
    """Walk a permutation without allocating a potentially huge Cartesian product."""
    # Pick a coprime stride near the golden ratio fraction, so a short prefix
    # samples more than just the lowest IDs (or just one knob dimension).
    step = max(1, count * 618 // 1000)
    while gcd(step, count) != 1:
        step += 1
    for i in range(count):
        yield i * step % count


def _choices(knobs):
    axes = {}
    for knob in knobs:
        name = knob.type.name
        low, high, stride = map(index, (knob.min_value, knob.max_value, knob.stride))
        if not name or name == "NOT_SET" or name in axes or high < low or stride <= 0:
            raise ValueError("Invalid or unrepresentable knob domain")
        axes[name] = low, stride, 1 + (high - low) // stride

    def generate():
        for position in _spread(prod(size for _, _, size in axes.values())):
            settings = {}
            for key, (start, step, size) in axes.items():
                position, offset = divmod(position, size)
                settings[key] = start + step * offset
            yield settings

    return generate()


def enumerate_configs(graph, limit: int) -> list[tuple[int, dict[str, int]]]:
    """Propose up to limit direct engine/knob pairs for a built operation graph.

    No heuristic call, plan creation or execution occurs here. cuDNN can still
    reject a combination of individually allowed knobs. The caller must build,
    validate and time each candidate on the target device before using it.
    """
    if type(limit) is not int or limit < 0:
        raise ValueError("Direct engine limit must be a non-negative integer")
    if not limit or not hasattr(graph, "get_knobs_for_engine"):
        return []

    errors = (RuntimeError, ValueError, AttributeError, TypeError, OverflowError)
    try:
        from cudnn import cudnnGraphNotSupportedError
    except ImportError:  # Optional Frontend dependency.
        pass
    else:
        errors += (cudnnGraphNotSupportedError,)

    try:
        count = index(graph.get_engine_count())
    except errors:
        return []
    if count <= 0:
        return []

    # Try one setting for each engine before exploring more settings. A given
    # graph can reject most global IDs, so cap the number of failed probes too.
    active = deque()
    result = []
    for engine in islice(_spread(count), min(count, max(256, limit * 4))):
        try:
            choices = _choices(graph.get_knobs_for_engine(engine))
        except errors:
            continue
        result.append((engine, next(choices)))
        if len(result) == limit:
            return result
        active.append((engine, choices))
    while active and len(result) < limit:
        engine, choices = active.popleft()
        knobs = next(choices, None)
        if knobs is not None:
            result.append((engine, knobs))
            active.append((engine, choices))
    return result
