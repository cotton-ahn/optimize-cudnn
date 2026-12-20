"""Starting combinations and independent visit orders for multi-start search."""
from __future__ import annotations

import math
from random import Random


_DIRECTIONS = {"forward": "CONV_FORWARD", "dgrad": "CONV_BWD_DATA", "wgrad": "CONV_BWD_FILTER"}
_RANDOM = {"random20": 20, "random50": 50, "random80": 80}
ROOT_NAMES = ("default", "all", *_DIRECTIONS, "top10", *_RANDOM, "prior")


def _time_ratio(op):
    baseline, candidate = op.get("baseline_ms"), op.get("candidate_ms")
    if any(type(t) not in (float, int) or not math.isfinite(t) or t <= 0 for t in (baseline, candidate)):
        raise ValueError("Expected positive finite baseline and candidate timings")
    return candidate / baseline


def make_roots(operations, *, seed, names=None, prior=None):
    """Return JSON-ready roots indexed into the absolute-saving order of operations.

    For older operation manifests without GPU timings, top10 uses the supplied
    priority order. A prior comes from verified records mapped to this pool.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("Expected a nonnegative integer root seed")
    if not operations or any(not isinstance(op, dict) or op.get("direction") not in _DIRECTIONS.values()
                             for op in operations):
        raise ValueError("Expected a nonempty pool of convolution operations with directions")
    if names is None:
        names = ROOT_NAMES if prior is not None else ROOT_NAMES[:-1]
    if not isinstance(names, (tuple, list)) or not names or any(name not in ROOT_NAMES for name in names):
        raise ValueError(f"Expected root names from {ROOT_NAMES}")
    count = len(operations)
    indices = list(range(count))
    if "prior" in names:
        if (not isinstance(prior, (tuple, list)) or any(type(i) is not int or not 0 <= i < count for i in prior)
                or len(set(prior)) != len(prior)):
            raise ValueError("A prior root requires distinct operation indices from this pool")

    roots, seen = [], set()
    for name in names:
        order = indices.copy()
        if name == "default":
            active = []
        elif name == "all":
            active = indices
            order.reverse()
        elif name in _DIRECTIONS:
            active = [i for i in indices if operations[i]["direction"] == _DIRECTIONS[name]]
        elif name == "prior":
            active = prior
        elif name == "top10":
            if any("baseline_ms" in op or "candidate_ms" in op for op in operations):
                order.sort(key=lambda i: _time_ratio(operations[i]))
            active = order[:math.ceil(count / 10)]
        else:
            # Keep the same root when other roots are added, removed or reordered.
            rng = Random(f"{seed}/{name}")
            size = (count * _RANDOM[name] + 50) // 100
            active = rng.sample(indices, size)
            rng.shuffle(order)

        if name in _DIRECTIONS or name == "prior":
            enabled = set(active)
            order.sort(key=lambda i: i not in enabled)
        active = sorted(active)
        key = tuple(active), tuple(order)
        if key not in seen:
            seen.add(key)
            roots.append(dict(name=name, active=active, order=order))
    return roots
