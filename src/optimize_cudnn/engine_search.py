"""Sequential beam search over cuDNN replacements, scored by whole training steps."""
from __future__ import annotations

import json
import math
from itertools import combinations, islice
from pathlib import Path
from random import Random
from statistics import median

from .frontend import TIMING_METHOD
from .profiles import write_json
from .search_roots import make_roots


def _key(state):
    return len(state), sorted(state)


def _race(states, measure, rng, pairs, *, width=None, recheck=0):
    """Compare the whole field afresh. Don't rank unrelated, stale measurements."""
    states = sorted(set(states), key=_key)
    samples = {state: [] for state in states}
    orders = []

    def run_pair():
        order = list(range(len(states)))
        rng.shuffle(order)
        orders.append(order)
        for index in order + order[::-1]:
            state = states[index]
            value = measure(state)
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Training step timing must be finite and positive")
            samples[state].append(value)

    def survivors(offset):
        ranked = sorted(states, key=lambda s: (median(samples[s][offset::2]), _key(s)))
        return set(ranked[:width])

    for _ in range(pairs):
        run_pair()
    disputed = width is not None and survivors(0) != survivors(1)
    if disputed:
        # Repeat the whole race so the cut line can move in either direction.
        for _ in range(recheck):
            run_pair()
    times = {s: median((a + b) / 2 for a, b in zip(v[::2], v[1::2])) for s, v in samples.items()}
    ranked = sorted(states, key=lambda s: (times[s], _key(s)))
    return ranked, dict(orders=orders, disputed=disputed, nodes=[
        dict(active=sorted(s), blocks_ms=samples[s], step_ms=times[s]) for s in states
    ])


def search_tree(signatures, measure, *, width, passes, pairs, seed, log, recheck=0, previous=(),
                roots=None, max_swaps=0, group_size=8):
    """Search one legacy beam, independent beams, or just bounded subsets.

    A state is a set of indices into signatures. Each decision uses timings
    from the same race. No root competes with a different root until the final.
    """
    count = len(signatures)
    if not count or len(set(signatures)) != count:
        raise ValueError("Expected distinct, non-empty search signatures")
    if any(type(v) is not int or v < 1 for v in (width, passes, pairs, group_size)):
        raise ValueError("Search width, passes, pairs and group size must be positive integers")
    if any(type(v) is not int or v < 0 for v in (recheck, max_swaps)):
        raise ValueError("Recheck pairs and swap limit must be nonnegative integers")
    if roots == [] and not max_swaps:
        raise ValueError("Specify at least one root or a positive swap limit")
    empty = frozenset()
    full = frozenset(range(count))
    finalists = {empty}
    if roots != []:
        finalists.add(full)
    completed = iter(previous)

    def timer(state):
        return measure(frozenset(signatures[i] for i in state))

    def compare(states, rng, **event):
        saved = next(completed, None)
        measure_state = timer
        if saved is not None:
            # Reconstruct each race to advance the RNG and verify tie breaks.
            # Never mix old and fresh measurements within a fork.
            if any(saved.get(k) != v for k, v in event.items()):
                raise ValueError("Recorded search event does not match this search")
            cached = {frozenset(n["active"]): iter(n["blocks_ms"]) for n in saved["nodes"]}
            if set(cached) != set(states):
                raise ValueError("Recorded search combinations changed")
            measure_state = lambda s: next(cached[s], float("nan"))
        branch = event["stage"] == "branch"
        ranked, race = _race(states, measure_state, rng, pairs, width=width if branch else None, recheck=recheck)
        event.update(race)
        if branch:
            event["kept"] = [sorted(s) for s in ranked[:width]]
        if saved is None:
            log(event)
        elif saved != event:
            raise ValueError("Recorded search event does not match this search")
        return ranked[:width], race

    # Each size has a separate leaderboard. The width affects the number of
    # finalists only, never the number of subsets that receive a measurement.
    sparse = []
    for size in range(1, min(count, max_swaps) + 1):
        rng = Random(f"{seed}/sparse/{size}")
        subsets = combinations(range(count), size)
        best = []
        examined = 0
        while group := list(map(frozenset, islice(subsets, group_size))):
            _, race = compare([empty, *group], rng, stage="sparse", swaps=size, offset=examined)
            control = race["nodes"][0]["step_ms"]  # empty is first by _key
            best.extend((n["step_ms"] / control, n["active"]) for n in race["nodes"][1:])
            best = sorted(best)[:width]
            examined += len(group)
        finalists.update(frozenset(s) for _, s in best)
        sparse.append(dict(swaps=size, measured=examined, kept=[s for _, s in best]))

    disputed = 0
    outcomes = []
    final_rng = Random(seed)
    if roots is None:
        # Preserve the original combined beam, order and RNG for --strategy tree.
        roots = [dict(name=None, order=list(range(count)))]
    for root in roots:
        name = root["name"]
        if name is None:
            beam = [empty, full][:width]
            rng = final_rng
        else:
            beam = [frozenset(root["active"])]
            finalists.update(beam)
            rng = Random(f"{seed}/beam/{name}")
        for sweep in range(passes):
            order = root["order"]
            for index in (reversed(order) if sweep % 2 else order):
                states = set(beam) | {s ^ {index} for s in beam}
                event = dict(stage="branch", sweep=sweep + 1, operation=index, parents=[sorted(s) for s in beam])
                if name is not None:
                    event["root"] = name
                beam, race = compare(states, rng, **event)
                disputed += race["disputed"]
        finalists.update(beam)
        if name is not None:
            outcomes.append(dict(root=name, kept=[sorted(s) for s in beam]))

    if next(completed, None) is not None:
        raise ValueError("Too many recorded search events")
    # Even if default wins, keep the fastest alternative for independent training.
    ranked, race = _race(finalists, timer, final_rng, max(4, pairs))
    selected = next(s for s in ranked if s)
    log(dict(stage="final", ranked=[sorted(s) for s in ranked], **race))
    times = {frozenset(n["active"]): n["step_ms"] for n in race["nodes"]}
    result = dict(selected=sorted(selected), disputed_forks=disputed, default_ms=times[empty], all_ms=times.get(full),
                  candidate_ms=times[selected], default_won=ranked[0] == empty,
                  step_speedup=times[empty] / times[selected])
    if outcomes or sparse:
        result.update(roots=outcomes, sparse=sparse, finalists=len(ranked))
    return result


def decisions(operations, history, selected):
    """Summarize within-fork contrasts, holding every other switch fixed.

    Contexts are chosen adaptively and may recur in later sweeps. These are
    descriptive observations, not independent trials or additive savings.
    """
    contrasts = [[] for _ in operations]
    for event in history:
        if event["stage"] == "sparse" and event["swaps"] == 1:
            control = next(n["step_ms"] for n in event["nodes"] if not n["active"])
            for node in event["nodes"]:
                if node["active"]:
                    i, = node["active"]
                    contrasts[i].append(100 * (node["step_ms"] / control - 1))
            continue
        if event["stage"] != "branch":
            continue
        i = event["operation"]
        costs = {frozenset(n["active"]): n["step_ms"] for n in event["nodes"]}
        for other, off in costs.items():
            if i not in other:
                on = costs[other | {i}]
                contrasts[i].append(100 * (on / off - 1))
    return [dict(operation=i, **op, in_challenger=i in selected,
                 comparisons=len(deltas), faster=sum(x < 0 for x in deltas),
                 median_time_change_pct=median(deltas) if deltas else None, time_changes_pct=deltas)
            for i, (op, deltas) in enumerate(zip(operations, contrasts))]


def rerank_finalists(operations, previous, timer, *, seed, pairs):
    """Run an independent final comparison without changing the original ranking."""
    original = previous["ranked"]
    states = {frozenset(s) for s in original}
    if (len(states) != len(original) or len(states) < 2 or frozenset() not in states
            or {frozenset(n["active"]) for n in previous["nodes"]} != states
            or any(s != sorted(set(s)) or any(type(i) is not int or not 0 <= i < len(operations)
                                               for i in s) for s in original)):
        raise ValueError("Invalid finalist set or missing default")

    def measure(state):
        return timer(frozenset(operations[i]["signature"] for i in state))

    ranked, race = _race(states, measure, Random(seed), pairs)
    return dict(previous_ranked=original, ranked=[sorted(s) for s in ranked], **race)


def audit_swaps(signatures, selected, timer, *, seed, pairs):
    """Remeasure one switch at a time with all other final choices fixed."""
    if not selected.issubset(signatures) or not signatures or len(signatures) != len(set(signatures)) or pairs < 1:
        raise ValueError("Invalid signatures or repetition count for ablation")
    rng = Random(seed)
    indices = list(range(len(signatures)))
    rng.shuffle(indices)
    results = []
    # Share one reference across at most four neighbors. Mirror each order
    # and compute on/off ratios within a pair before taking the median.
    for start in range(0, len(indices), 4):
        group = indices[start:start + 4]
        variants = {i: selected ^ {signatures[i]} for i in group}
        _, race = _race([selected, *variants.values()], timer, rng, pairs)
        blocks = {frozenset(n["active"]): n["blocks_ms"] for n in race["nodes"]}
        for i in group:
            sig = signatures[i]
            on, off = blocks[selected], blocks[variants[i]]
            if sig not in selected:
                on, off = off, on
            deltas = [100 * ((on[j] + on[j + 1]) / (off[j] + off[j + 1]) - 1)
                      for j in range(0, len(on), 2)]
            results.append(dict(operation=i, signature=sig, in_challenger=sig in selected,
                                on_ms=on, off_ms=off, faster=sum(x < 0 for x in deltas),
                                median_time_change_pct=median(deltas), time_changes_pct=deltas))
        print(f"Checked {len(results)}/{len(signatures)} switches", flush=True)
    return sorted(results, key=lambda r: r["operation"])


def confirmed_operations(operations, selected, reports, fraction):
    """Intersect consistent single-switch wins across separate audit seeds."""
    if not reports or not 0 < fraction <= 1:
        raise ValueError("Supply ablations and a win fraction in (0, 1]")
    accepted = set(range(len(operations)))
    seeds = set()
    for report in reports:
        if report["stage"] != "ablation" or report["seed"] in seeds:
            raise ValueError("Ablations must use distinct seeds")
        seeds.add(report["seed"])
        if "challenger" in report and set(report["challenger"]) != set(selected):
            raise ValueError("Ablation used another combination")
        wins, seen = set(), set()
        for row in report["results"]:
            i = row["operation"]
            changes = row["time_changes_pct"]
            if (i in seen or not 0 <= i < len(operations) or row["signature"] != operations[i]["signature"]
                    or row["in_challenger"] != (row["signature"] in selected)
                    or not changes or len(changes) != report["pairs"] or not all(map(math.isfinite, changes))):
                raise ValueError("Inconsistent ablation or operation identity")
            seen.add(i)
            if sum(t < 0 for t in changes) / len(changes) >= fraction and median(changes) < 0:
                wins.add(i)
        accepted.intersection_update(wins)
    if not accepted:
        raise ValueError("No switch was consistently faster across the supplied ablations")
    return sorted(accepted)


def _prior_indices(path, stack, operations):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (data.get("stage") != "training" or data.get("summary", {}).get("status") != "accepted"
            or data.get("stack") != stack):
        raise ValueError("A prior must have passed training on this runtime stack")
    positions = {op["signature"]: i for i, op in enumerate(operations)}
    matched = set()
    for row in data["results"]:
        i = positions.get(row["signature"])
        if i is None or operations[i]["baseline"] != row["baseline"]:
            continue
        if all(operations[i][k] == row["recipe"][k] for k in ("engine_id", "knobs", "workspace_bytes")):
            matched.add(i)
    if not matched:
        raise ValueError("No prior engine settings match this search")
    print(f"Prior matched {len(matched)}/{len(data['results'])} rules", flush=True)
    return sorted(matched)


def _saved_races(trace, forest):
    """Replay a potentially large prefix before the first new log append."""
    allowed = ("branch", "sparse") if forest else ("branch",)
    with trace.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.endswith("\n"):
                raise ValueError("Incomplete last record in tree.jsonl. Preserve the original and use a fresh run")
            event = json.loads(line)
            if event.get("stage") not in allowed:
                raise ValueError("Use a new directory after the finalist comparison")
            yield event


def screen_tree(session, config, folder, **options):
    """Allow just one writer per run, including during --resume-tree."""
    import fcntl

    with (folder / ".search.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another process is already searching this directory") from exc
        return _screen_tree(session, config, folder, **options)


def operation_descriptor(row):
    """Describe a placement before any target model timings are available."""
    recipe = row["recipe"]
    tensors = {t["name"]: t for t in row["graph"]["tensors"]}
    node, = row["graph"]["nodes"]
    inputs = {key: tensors[node[key]] for key in ("X", "W", "Y", "dX", "dW", "dY") if key in node}
    return dict(signature=row["signature"], baseline=row["baseline"], engine_id=recipe["engine_id"],
                knobs=recipe["knobs"], direction=row["graph"]["finalizeMode"],
                tensors={key: t["dim"] for key, t in inputs.items()},
                layout={key: t["stride"] for key, t in inputs.items() if "stride" in t},
                calls=row.get("calls", 1), baseline_ms=row["baseline_ms"], candidate_ms=recipe["median_ms"],
                workspace_bytes=recipe.get("workspace_bytes", 0))


def _screen_tree(session, config, folder, *, width, passes, pairs, warmup, steps, recheck=0, forest=None):
    from .search_timer import make_timer

    timer = make_timer(session, config, warmup=warmup, steps=steps)
    # Inactive rules still prepare their plans. Restrict mixed databases to
    # those operations actually present in this model at this batch size.
    timer(frozenset())
    rows = session.records

    def priority(sig):
        row = rows[sig]
        return row["recipe"]["median_ms"] - row["baseline_ms"], sig

    signatures = sorted(session.matches, key=priority)
    if not signatures:
        raise ValueError("No matching, eligible engines on the full training batch")
    operations = []
    for sig in signatures:
        op = operation_descriptor(rows[sig])
        if not forest:
            for key in ("layout", "calls", "baseline_ms", "candidate_ms", "workspace_bytes"):
                op.pop(key)
        operations.append(op)
    total = len(signatures) * passes
    manifest = dict(operations=operations, unmatched=sorted(set(rows) - set(signatures)), stack=session.stack)
    options = {}
    seed = config.seed
    if forest:
        seed = forest["seed"]
        path = forest["prior_path"]
        prior = _prior_indices(path, session.stack, operations) if path else None
        names = forest["names"]
        roots = [] if names == [] else make_roots(operations, seed=seed, names=names, prior=prior)
        options.update(roots=roots, max_swaps=forest["max_swaps"], group_size=forest["group_size"])
        manifest.update(roots=roots)
        total *= len(roots)
        count = len(operations)
        subsets = sum(math.comb(count, k) for k in range(1, min(forest["max_swaps"], count) + 1))
        print(f"{len(roots)} independent beams, {subsets} nonempty subsets", flush=True)
    trace = folder / "tree.jsonl"
    previous = []
    if trace.exists():
        saved = json.loads((folder / "operations.json").read_text())
        # Earlier forest manifests omitted these two descriptive fields.
        if forest and all("calls" not in op and "layout" not in op for op in saved["operations"]):
            for op in operations:
                op.pop("calls")
                op.pop("layout")
        if saved != manifest:
            raise ValueError("Engine choices changed since the interrupted run")
        previous = _saved_races(trace, forest)
        print("Verifying saved races before continuing", flush=True)
    else:
        write_json(folder / "operations.json", manifest)
    print(f"Tree: {len(signatures)} matched operations, {total} forks", flush=True)
    with trace.open("a" if trace.exists() else "x", encoding="utf-8") as history:
        def log(race):
            history.write(json.dumps(race, allow_nan=False) + "\n")
            history.flush()
            if race["stage"] == "branch":
                print(f"{race.get('root', 'Tree')} sweep {race['sweep']}/{passes}, operation {race['operation']}, "
                      f"leader uses {len(race['kept'][0])} replacements", flush=True)
            elif race["stage"] == "sparse":
                n = race["offset"] + len(race["nodes"]) - 1
                print(f"{race['swaps']} swaps: {n}/{math.comb(len(operations), race['swaps'])}", flush=True)

        summary = search_tree(signatures, timer, width=width, passes=passes, pairs=pairs,
                              seed=seed, log=log, recheck=recheck, previous=previous, **options)
    summary.update(eligible=len(rows), matched=len(signatures), forks=total)
    selected = [rows[signatures[i]] for i in summary["selected"]]
    with (folder / "tree.jsonl").open(encoding="utf-8") as history:
        write_json(folder / "decisions.json", decisions(operations, map(json.loads, history), summary["selected"]))
    write_json(folder / "screened.json", dict(schema_version=1, stack=session.stack, timing_method=TIMING_METHOD,
                                              stage="tree", results=selected, summary=summary))
    print(json.dumps(summary), flush=True)
