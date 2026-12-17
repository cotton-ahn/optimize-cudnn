"""Paired measurements of replayed convolution plans inside a PyTorch model."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
import math
from statistics import median

from . import benchmark, native, profiling
from .engine_tuning import _config
from .layers import _complete
from .workloads import build_workload


@contextmanager
def _scoped_plans(torch, model):
    """Map exact graph IDs to modules on an untimed pass.

    Autograd node hooks bracket the convolution itself without adding output
    views (which conflict with in-place activations). For transposed convolution
    the cuDNN graph direction need not match the PyTorch forward/backward phase.
    """
    locations = defaultdict(Counter)
    handles = []
    current = None

    def begin(scope):
        nonlocal current
        if current is not None:
            raise RuntimeError("Overlapping convolution calls cannot be mapped unambiguously")
        capture = native.capture()
        current = scope, capture, capture.__enter__()

    def end(scope):
        nonlocal current
        if current is None or current[0] != scope:
            raise RuntimeError("Unbalanced convolution hooks during native plan capture")
        _, capture, plans = current
        current = None
        capture.__exit__(None, None, None)
        for plan in plans:
            locations[plan["signature"]][scope] += plan["calls"]

    def attach(name, module):
        forward, backward = (name, "forward"), (name, "backward")

        def finish(_, args, output):
            end(forward)
            node = getattr(output, "grad_fn", None)
            if node is not None and "ConvolutionBackward" in node.name():
                handles.append(node.register_prehook(lambda grads: begin(backward)))
                handles.append(node.register_hook(lambda inputs, outputs: end(backward)))

        handles.append(module.register_forward_pre_hook(lambda mod, args: begin(forward)))
        handles.append(module.register_forward_hook(finish))

    try:
        for name, module in model.named_modules():
            if type(module) in (torch.nn.Conv2d, torch.nn.ConvTranspose2d):
                attach(name or "<model>", module)
        yield locations
        if current is not None:
            raise RuntimeError("Incomplete convolution hook during native plan capture")
    finally:
        for handle in handles:
            handle.remove()
        if current is not None:
            current[1].__exit__(None, None, None)


def _groups(signatures, locations):
    """Never vary e.g. dgrad and wgrad of the same layer in the same pair."""
    groups = []
    for sig in sorted(signatures, key=lambda s: (-len(locations.get(s, {})), s)):
        if not locations.get(sig):
            continue
        sites = locations[sig].keys()
        for members, occupied in groups:
            if occupied.isdisjoint(sites):
                members.add(sig)
                occupied.update(sites)
                break
        else:
            groups.append(({sig}, set(sites)))
    return [members for members, _ in groups]


def _choice(engine_id, knobs):
    # cuDNN may serialize unset knobs as -1 even when the recipe has none.
    return engine_id, tuple(sorted((key, val) for key, val in knobs.items() if val != -1))


def _sample(profile, plans, executed):
    if not profile.get("cuda_kernel_visibility") or not _complete(profile):
        return None
    times = Counter()
    for row in profile["operation_kernels"]:
        times[row["layer"], row["phase"]] += row["device_us"]
    observed = defaultdict(Counter)
    for plan in plans:
        observed[plan["signature"]][_choice(*_config(plan["engine"]))] += plan["calls"]
    return times, observed, profile["layers"], executed


def _evidence(row, locations, before, after):
    if before is None or after is None:
        return "incomplete_profile"
    sig = row["signature"]
    sites = locations[sig]
    calls = sum(sites.values())
    baseline = _choice(*_config(row["baseline"]))
    replay = _choice(row["recipe"]["engine_id"], row["recipe"]["knobs"])
    if baseline == replay:
        return "unchanged_plan"
    if before[3] or after[3].get(sig) != calls:
        return "replay_count_mismatch"
    for sample, choice, error in (
        (before, baseline, "baseline_mismatch"), (after, replay, "replay_mismatch"),
    ):
        times, plans, layers, _ = sample
        # A functional convolution outside the mapped modules could share a
        # signature. Require *all* calls to be explained and use the same plan.
        if plans.get(sig) != {choice: calls}:
            return error
        for site in sites:
            if layers.get(site[0], {}).get("calls") != sites[site]:
                return "ambiguous_layer_calls"
            if not 0 < times[site] < math.inf:
                return "missing_layer_time"
    for other, scopes in locations.items():
        if other != sig and not scopes.keys().isdisjoint(sites):
            if before[1].get(other) != after[1].get(other):
                return "overlapping_plan_change"
    return None


def _score(sig, sites, pairs, min_speedup):
    layers = []
    for layer, phase in sorted(sites):
        lhs, rhs = zip(*((a[layer, phase], b[layer, phase]) for a, b in pairs))
        layers.append(dict(layer=layer, phase=phase, calls=sites[layer, phase],
                           baseline_us=median(lhs), replay_us=median(rhs)))
    baseline = [sum(a[site] for site in sites) for a, _ in pairs]
    replay = [sum(b[site] for site in sites) for _, b in pairs]
    ratios = [a / b for a, b in zip(baseline, replay)]
    speedup = median(ratios)
    wins = sum(ratio > 1 for ratio in ratios)
    if any(item["replay_us"] > item["baseline_us"] for item in layers):
        status = "layer_regression"
    elif wins < math.ceil(len(pairs) * 0.75):
        status = "inconsistent_pairs"
    elif speedup < min_speedup or median(baseline) < min_speedup * median(replay):
        status = "insufficient_speedup"
    else:
        status = "accepted"
    return dict(signature=sig, status=status, layers=layers, wins=wins, speedup=speedup,
                paired_speedups=ratios, baseline_us=baseline, replay_us=replay,
                verified_executions=sum(sites.values()) * len(pairs))


def _paired(rows, locations, capture, rounds, min_speedup):
    candidates = {row["signature"]: row for row in rows}
    groups = _groups(candidates, locations)
    results = {}
    for active in groups:
        timings = defaultdict(list)
        for i in range(rounds):
            samples = {}
            for enabled in ((False, True) if i % 2 == 0 else (True, False)):
                samples[enabled] = _sample(*capture(active if enabled else set()))
            before, after = samples[False], samples[True]
            for sig in sorted(active):
                if sig in results:
                    continue
                issue = _evidence(candidates[sig], locations, before, after)
                if issue:
                    results[sig] = dict(signature=sig, status=issue, failed_pair=i + 1)
                else:
                    timings[sig].append((before[0], after[0]))
        for sig in active - results.keys():
            results[sig] = _score(sig, locations[sig], timings[sig], min_speedup)
    return {
        "groups": [sorted(group) for group in groups],
        "results": [results.get(sig, dict(signature=sig, status="not_observed")) for sig in candidates],
    }


def _measure(torch, session, rows, config, rounds, min_speedup):
    device = session.device
    workload = build_workload(
        config.plugin or config.model, config.shape, config.batch_size, config.data_dir, config.seed,
        workers=config.workers, download=config.download, cache_dir=config.cache_dir,
        train_limit=config.train_limit, eval_limit=config.eval_limit, pin_memory=True,
    )
    batch = next(iter(workload.train_loader), None)
    if batch is None or batch[0].shape[0] != config.batch_size:
        raise ValueError("Model check requires one full training batch")
    batch = benchmark._move_batch(batch, device)
    model = workload.model.train()
    initial = deepcopy(model.state_dict())
    model.to(device)
    optimizer, _ = benchmark._optimizer(torch, model, workload.task)

    def run(active, *, profile=False, mapping=False):
        # Restore weights, batch-normalization buffers, optimizer, AMP and RNG
        # before each pass. Neither checkpoint loading nor hooks for mapping
        # enter the profiler measurements.
        session.set_active(active)
        model.load_state_dict(initial)
        optimizer.state.clear()
        scaler = torch.amp.GradScaler("cuda", enabled=config.precision == "fp16")

        def step(data):
            benchmark._train_step(torch, workload, optimizer, scaler, config, device, data)

        with benchmark._seeded(torch, device, config.seed):
            torch.cuda.synchronize(device)
            if profile:
                before = session.execution_counts()
                with native.capture() as plans:
                    measured = profiling.capture_profile(model, step, batch, device, None, config.model)
                diff = {sig: n - before[sig] for sig, n in session.execution_counts().items() if n != before[sig]}
                if not diff.keys() <= active:
                    raise RuntimeError("Observed a replay outside the requested comparison group")
                return measured, plans, diff
            if mapping:
                with _scoped_plans(torch, model) as sites:
                    step(batch)
                torch.cuda.synchronize(device)
                return sites
            step(batch)
            torch.cuda.synchronize(device)

    run(set())
    run({row["signature"] for row in rows})
    locations = run(set(), mapping=True)
    report = _paired(rows, locations, lambda active: run(active, profile=True), rounds, min_speedup)
    return dict(report, dataset=workload.dataset, model_fingerprint=workload.model_fingerprint)


def check_model(session, rows, config, *, rounds=4, min_speedup=1.05):
    """Gate candidate signatures on paired, alternating measurements of actual layers."""
    rows = list(rows)
    if type(rounds) is not int or rounds < 2 or not math.isfinite(min_speedup) or min_speedup < 1:
        raise ValueError("Model check needs at least two pairs and min_speedup >= 1")
    if len({r["signature"] for r in rows}) != len(rows):
        raise ValueError("Provide one candidate per graph signature")
    config.validate()
    report = dict(rounds=rounds, min_speedup=min_speedup, model=config.model,
                  shape=list(config.shape), batch_size=config.batch_size, precision=config.precision,
                  seed=config.seed, groups=[], results=[],
                  scope="Summed CUDA kernel durations per Conv2d or ConvTranspose2d layer and phase. "
                        "One fixed training batch, original first in odd pairs, replay first in even pairs.")
    try:
        if not rows:
            return report
        import torch
        if torch.backends.cudnn.benchmark:
            raise ValueError("Model check requires benchmark=False")
        device = torch.device(config.device)
        if device.type != "cuda" or (device.index is not None and device != session.device):
            raise ValueError("Model check must use the same CUDA device as replay")
        with torch.cuda.device(session.device), benchmark._seeded(torch, session.device, config.seed), \
                benchmark._cuda_budget(torch, session.device, config.max_vram_fraction, {}):
            report.update(_measure(torch, session, rows, config, rounds, min_speedup))
        return report
    finally:
        session.set_active(None)
