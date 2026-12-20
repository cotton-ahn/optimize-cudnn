"""Measure a replay selection by timing whole training steps on a fixed batch."""
from __future__ import annotations

from copy import deepcopy
from time import perf_counter

from . import benchmark
from .workloads import build_workload


def _verify_replay(session, active, before, steps):
    stats = session.stats()
    if stats["failures"] or stats["errors"]:
        raise RuntimeError(f"Engine replay failed during search: {stats['failures']} failures, "
                           f"errors={stats['errors']}")
    calls = {sig: count - before[sig] for sig, count in session.execution_counts().items()
             if count != before[sig]}
    if calls.keys() != active:
        raise RuntimeError(f"Engine replay mismatch: missing={sorted(active - calls.keys())}, "
                           f"unexpected={sorted(calls.keys() - active)}")
    # A signature can occur at multiple sites, but the same batch and static
    # model should visit all of them on every step.
    if any(count < steps or count % steps for count in calls.values()):
        raise RuntimeError("Inconsistent replay counts across repeated training steps")


def make_timer(session, config, *, warmup: int, steps: int):
    """Build a millisecond-per-step timer inside the caller's device and VRAM scope.

    The caller owns the replay session. Use one active block at a time. Loading
    data, restoring the model, warming up and checking counters are untimed.
    """
    if any(type(n) is not int or n < 1 for n in (warmup, steps)):
        raise ValueError("Search requires positive warmup and timing step counts")
    config.validate()
    torch, device = session.torch, session.device
    requested = torch.device(config.device)
    if requested.type != device.type or (requested.index is not None and requested != device):
        raise ValueError("Search and replay must use the same device")
    if torch.backends.cudnn.benchmark:
        raise ValueError("Engine search requires benchmark=False")
    with benchmark._seeded(torch, device, config.seed):
        workload = build_workload(
            config.plugin or config.model, config.shape, config.batch_size, config.data_dir, config.seed,
            workers=config.workers, download=config.download, cache_dir=config.cache_dir,
            train_limit=config.train_limit, eval_limit=config.eval_limit, pin_memory=True,
        )
        batch = next(iter(workload.train_loader), None)
        if batch is None or batch[0].shape[0] != config.batch_size:
            raise ValueError("Search requires one full training batch")
        batch = benchmark._move_batch(batch, device)
        if not batch[1].ne(workload.ignore_index).any().item():
            raise ValueError("Search requires a batch with labeled targets")
        model = workload.model.train()
        initial = deepcopy(model.state_dict())
        model.to(device)

    def measure(active: frozenset[str]) -> float:
        model.load_state_dict(initial)
        optimizer, _ = benchmark._optimizer(torch, model, workload.task)
        # Start conservatively and disable growth within the block. A reduction
        # then unambiguously means AMP skipped at least one optimizer update.
        scale = 128.
        scaler = torch.amp.GradScaler("cuda", enabled=config.precision == "fp16",
                                    init_scale=scale, growth_interval=warmup + steps + 1)
        losses = []

        def step():
            loss, _ = benchmark._train_step(torch, workload, optimizer, scaler, config, device, batch)
            losses.append(loss)

        session.set_active(active)
        try:
            with benchmark._seeded(torch, device, config.seed):
                for _ in range(warmup):
                    step()
                torch.cuda.synchronize(device)
                before = session.execution_counts()
                start = perf_counter()
                for _ in range(steps):
                    step()
                torch.cuda.synchronize(device)
                elapsed = perf_counter() - start
            _verify_replay(session, active, before, steps)
            if not torch.isfinite(torch.stack(losses)).all().item():
                raise FloatingPointError("Non-finite loss during engine search")
            if scaler.is_enabled() and scaler.get_scale() != scale:
                raise FloatingPointError("AMP skipped an optimizer step during engine search")
            return elapsed * 1000 / steps
        finally:
            session.set_active(set())

    return measure
