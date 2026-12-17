"""Train and evaluate a single workload in the current PyTorch environment."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import math
from pathlib import Path
import random
from statistics import mean, median
from time import perf_counter
from typing import Any


@dataclass(frozen=True)
class BenchmarkConfig:
    model: str
    shape: tuple[int, ...]
    batch_size: int
    data_dir: Path
    device: str = "cuda:0"
    epochs: int = 3
    seed: int = 1729
    trials: int = 1
    max_vram_fraction: float = 0.85
    precision: str = "fp32"
    policy: str = "default"
    profile: bool = True
    trace_dir: Path | None = None
    workers: int = 0
    download: bool = False
    train_limit: int | None = None
    eval_limit: int | None = None
    cache_dir: Path | None = None
    plugin: str | None = None
    cuda_step_timing: bool = False
    engine_trace: bool = False

    def validate(self) -> None:
        if not self.shape or any(dimension < 1 for dimension in self.shape):
            raise ValueError("Input dimensions must be positive")
        if min(self.batch_size, self.epochs, self.trials) < 1:
            raise ValueError("Batch size, epochs and trials must be positive")
        if self.workers < 0 or not 0 < self.max_vram_fraction <= 1:
            raise ValueError("Workers must be nonnegative and the VRAM fraction must be in (0, 1]")
        if any(limit is not None and limit < 1 for limit in (self.train_limit, self.eval_limit)):
            raise ValueError("Dataset limits must be positive")
        if self.precision not in {"fp32", "fp16", "bf16"}:
            raise ValueError("Precision must be fp32, fp16 or bf16")
        if self.seed < 0 or self.seed + self.trials > 2**32:
            raise ValueError("The seed and trial offsets must fit in an unsigned 32-bit integer")

    def record(self) -> dict[str, Any]:
        result = asdict(self)
        result["shape"] = list(self.shape)
        for key in ("data_dir", "trace_dir", "cache_dir"):
            if result[key] is not None:
                result[key] = str(result[key])
        return result


@contextmanager
def _seeded(torch, device, seed):
    devices = [device.index] if device.type == "cuda" else []
    python_state = random.getstate()
    with torch.random.fork_rng(devices=devices, device_type="cuda"):
        try:
            random.seed(seed)
            torch.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.default_generators[device.index].manual_seed(seed)
            yield
        finally:
            random.setstate(python_state)


@contextmanager
def _cuda_budget(torch, device, max_fraction, record):
    memory = torch.cuda.memory
    getter = getattr(memory, "get_per_process_memory_fraction", None)
    previous_fraction = min(1.0, getter(device)) if getter is not None else 1.0
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    reserved_bytes = torch.cuda.memory_reserved(device)
    budget_bytes = min(
        int(total_bytes * min(previous_fraction, max_fraction)),
        free_bytes + reserved_bytes,
    )
    record["memory_budget"] = {
        "allocator_limit_bytes": budget_bytes,
        "free_at_start_bytes": free_bytes,
        "total_bytes": total_bytes,
        "allocator": memory.get_allocator_backend(),
    }
    memory.set_per_process_memory_fraction(budget_bytes / total_bytes, device)
    try:
        yield
    finally:
        memory.set_per_process_memory_fraction(previous_fraction, device)


def _autocast(torch, device, precision):
    if precision == "fp32":
        return nullcontext()
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=dtype)


def _loss(torch, logits, targets, task, ignore_index):
    if task == "language":
        logits = logits.reshape(-1, logits.shape[-1])
        targets = targets.reshape(-1)
    return torch.nn.functional.cross_entropy(
        logits, targets, ignore_index=ignore_index, reduction="sum"
    )


def _move_batch(batch, device):
    inputs, targets = batch
    return inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)


def _optimizer(torch, model, task):
    learning_rate = 3e-4 if task == "language" else 1e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    return optimizer, {"name": "AdamW", "learning_rate": learning_rate, "weight_decay": 0.01}


def _train_step(torch, workload, optimizer, scaler, config, device, batch):
    inputs, targets = batch
    optimizer.zero_grad(set_to_none=True)
    valid = targets.ne(workload.ignore_index).sum()
    with _autocast(torch, device, config.precision):
        logits = workload.model(inputs)
        loss_sum = _loss(torch, logits, targets, workload.task, workload.ignore_index)
        loss = loss_sum / valid.clamp_min(1)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return loss_sum.detach(), valid


def _train_epoch(torch, workload, step, device, cuda_step_timing):
    workload.model.train()
    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    total_valid = torch.zeros((), dtype=torch.int64, device=device)
    batches = 0
    samples = 0
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    events = []
    start = perf_counter()
    for batch in workload.train_loader:
        device_batch = _move_batch(batch, device)
        if cuda_step_timing:
            before = torch.cuda.Event(enable_timing=True)
            after = torch.cuda.Event(enable_timing=True)
            before.record()
        loss, valid = step(device_batch)
        if cuda_step_timing:
            after.record()
            events.append((before, after))
        total_loss += loss
        total_valid += valid
        batches += 1
        samples += batch[0].shape[0]
    if cuda:
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    valid = total_valid.item()
    if valid == 0:
        raise ValueError("Training has no labeled examples, pixels or tokens")
    loss = total_loss.item() / valid
    if not math.isfinite(loss):
        raise FloatingPointError("Training produced a non-finite loss")
    result = {
        "epoch_seconds": elapsed,
        "mean_loss": loss,
        "batches": batches,
        "samples": samples,
        "labeled_elements": valid,
    }
    if cuda:
        result.update(_peak_memory(torch, device))
    if cuda_step_timing:
        result["cuda_step_seconds"] = sum(before.elapsed_time(after) for before, after in events) / 1000
    return result


def _peak_memory(torch, device):
    return {
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def _evaluate(torch, workload, device, precision):
    model = workload.model
    model.eval()
    task = workload.task
    classes = workload.num_classes
    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    total_valid = torch.zeros((), dtype=torch.int64, device=device)
    total_correct = torch.zeros((), dtype=torch.int64, device=device)
    confusion = None
    if task == "segmentation":
        confusion = torch.zeros((classes, classes), dtype=torch.int64, device=device)
    samples = 0
    with torch.inference_mode():
        for batch in workload.eval_loader:
            inputs, targets = _move_batch(batch, device)
            with _autocast(torch, device, precision):
                logits = model(inputs)
                total_loss += _loss(torch, logits, targets, task, workload.ignore_index)
            class_dim = -1 if task == "language" else 1
            predicted = logits.argmax(dim=class_dim)
            valid = targets.ne(workload.ignore_index)
            total_valid += valid.sum()
            total_correct += (predicted.eq(targets) & valid).sum()
            if confusion is not None:
                pair_ids = (targets[valid] * classes) + predicted[valid]
                confusion += torch.bincount(pair_ids, minlength=classes**2).reshape(classes, classes)
            samples += targets.shape[0]
    labeled_count = total_valid.item()
    if labeled_count == 0:
        raise ValueError("Evaluation has no labeled examples, pixels or tokens")
    loss = total_loss.item() / labeled_count
    if not math.isfinite(loss):
        raise FloatingPointError("Evaluation produced a non-finite loss")
    accuracy = total_correct.item() / labeled_count
    metrics = {"loss": loss, "samples": samples, "labeled_elements": labeled_count}
    if task == "classification":
        metrics["accuracy"] = accuracy
    elif task == "language":
        metrics["token_accuracy"] = accuracy
        try:
            metrics["perplexity"] = math.exp(loss)
        except OverflowError as exc:
            raise FloatingPointError("Evaluation perplexity exceeds numeric limits") from exc
    else:
        intersection = confusion.diag()
        union = confusion.sum(0) + confusion.sum(1) - intersection
        present = union.ne(0)
        metrics["pixel_accuracy"] = accuracy
        metrics["mean_iou"] = (intersection[present] / union[present]).mean().item()
    return metrics


def _torch_failure(torch, exc):
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return "oom"
    message = str(exc).lower()
    if "cuda out of memory" in message or "cudnn_status_alloc_failed" in message:
        return "oom"
    if "no viable backend for scaled_dot_product_attention" in message or "no available kernel" in message:
        return "skipped"
    return "error"


def _run_trial(torch, config, device, record, trial_index):
    from .workloads import build_workload

    seed = config.seed + trial_index
    trial = {"seed": seed, "epochs": []}
    record["trial_results"].append(trial)
    with _seeded(torch, device, seed):
        workload = build_workload(
            config.plugin or config.model,
            config.shape,
            config.batch_size,
            Path(config.data_dir),
            seed,
            workers=config.workers,
            download=config.download,
            train_limit=config.train_limit,
            eval_limit=config.eval_limit,
            cache_dir=Path(config.cache_dir) if config.cache_dir is not None else None,
            pin_memory=device.type == "cuda",
        )
        if workload.task not in {"classification", "segmentation", "language"}:
            raise ValueError(f"Unsupported workload task {workload.task!r}")
        record["task"] = workload.task
        record["num_classes"] = workload.num_classes
        if trial_index and record["model_fingerprint"] != workload.model_fingerprint:
            raise ValueError("The workload architecture changed between trials")
        record["model_fingerprint"] = workload.model_fingerprint
        record["complete_dataset"] = workload.complete_dataset and record.get("complete_dataset", True)
        trial["dataset"] = getattr(workload, "dataset", None)
        trial["ignore_index"] = workload.ignore_index
        workload.model.to(device)
        optimizer, record["optimizer"] = _optimizer(torch, workload.model, workload.task)
        scaler = torch.amp.GradScaler("cuda", enabled=config.precision == "fp16")

        def step(batch):
            return _train_step(torch, workload, optimizer, scaler, config, device, batch)

        from .runtime import use_policy
        scope = nullcontext()
        if config.policy == "channels-last":
            scope = use_policy(
                config.policy, module=workload.model, shape=config.shape, device=device,
                batch_size=config.batch_size, fingerprint=workload.model_fingerprint,
            )
        with scope as layout:
            _measure_trial(torch, config, device, record, trial_index, trial, workload, step)
        if layout is not None:
            record["layout_calls"] = record.get("layout_calls", 0) + layout["calls"]
            if not layout["calls"]:
                from .runtime import UnsupportedPolicy
                raise UnsupportedPolicy("No matching image batches")


def _measure_trial(torch, config, device, record, trial_index, trial, workload, step):
    for epoch in range(1, config.epochs + 1):
        metrics = _train_epoch(torch, workload, step, device, config.cuda_step_timing)
        trial["epochs"].append({"epoch": epoch, **metrics})
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    trial["metrics"] = _evaluate(torch, workload, device, config.precision)
    if device.type == "cuda":
        trial["evaluation_memory"] = _peak_memory(torch, device)
        for key, evaluation_peak in trial["evaluation_memory"].items():
            trial[key] = max(evaluation_peak, *(epoch[key] for epoch in trial["epochs"]))
    if not config.profile:
        return
    destination = record if trial_index == config.trials - 1 else trial
    from .profiling import capture_profile

    workload.model.train()
    try:
        batch = _move_batch(next(iter(workload.train_loader)), device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        from .native import capture
        with capture() as plans:
            destination["profile"] = capture_profile(
                workload.model, step, batch, device, config.trace_dir, config.model
            )
        if config.engine_trace or config.policy.startswith("heuristic-"):
            destination["profile"]["execution_plans"] = plans
    except Exception as exc:
        destination["profile"] = {
            "status": _torch_failure(torch, exc),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    """Measure a workload and return a JSON-serializable benchmark record."""
    from .runtime import POLICIES, UnsupportedPolicy, get_stack, use_policy
    from . import native

    config.validate()
    if config.policy not in POLICIES:
        raise ValueError(f"Unknown runtime policy {config.policy!r}")
    if config.engine_trace or config.policy in native.MODES:
        try:
            native.load()
        except (UnsupportedPolicy, OSError) as exc:
            return {"schema_version": 1, "status": "skipped", "config": config.record(), "error": str(exc)}
    import torch
    device = torch.device(config.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Benchmark devices must be CPU or CUDA")
    if config.precision == "fp16" and device.type != "cuda":
        raise ValueError("The fp16 training benchmark requires a CUDA device")
    if config.cuda_step_timing and device.type != "cuda":
        raise ValueError("CUDA event timing requires a CUDA device")
    record: dict[str, Any] = {
        "schema_version": 1,
        "status": "ok",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "config": config.record(),
        "trial_results": [],
        "timing": {
            "scope": "synchronized end-to-end training epoch",
            "warmup_batches": 0,
            "includes_loader_and_transfer": True,
            "preprocessing_scope": "built-in resizing and tokenization occur before training",
            "cuda_step_timing": config.cuda_step_timing,
            "includes_evaluation_or_profiling": False,
        },
    }
    if device.type == "cuda":
        if not torch.cuda.is_available():
            return {**record, "status": "skipped", "error": "CUDA is unavailable"}
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= torch.cuda.device_count():
            return {**record, "status": "skipped", "error": f"CUDA device {index} is unavailable"}
        device = torch.device("cuda", index)
    try:
        with (torch.cuda.device(device) if device.type == "cuda" else nullcontext()):
            record["stack"] = get_stack(device)
            budget = (
                _cuda_budget(torch, device, config.max_vram_fraction, record)
                if device.type == "cuda"
                else nullcontext()
            )
            with budget, use_policy("default" if config.policy == "channels-last" else config.policy):
                try:
                    record["effective_settings"] = get_stack(device)["settings"]
                    for trial in range(config.trials):
                        _run_trial(torch, config, device, record, trial)
                finally:
                    if config.engine_trace or config.policy in native.MODES:
                        record["native"] = native.stats()
                    # The CUDA loader opens some libraries on the first operation.
                    # Capture paths before leaving the context and restore the baseline flags.
                    record["stack"] = {**get_stack(device), "settings": record["stack"]["settings"]}
            trials = record["trial_results"]
            datasets = [trial["dataset"] for trial in trials]
            record["dataset"] = datasets[0] if all(item == datasets[0] for item in datasets) else datasets
            epochs = [epoch for trial in trials for epoch in trial["epochs"]]
            record["median_epoch_seconds"] = median(epoch["epoch_seconds"] for epoch in epochs)
            if config.cuda_step_timing:
                record["median_cuda_step_seconds"] = median(epoch["cuda_step_seconds"] for epoch in epochs)
            record["metrics"] = {
                name: mean(trial["metrics"][name] for trial in trials)
                for name in trials[0]["metrics"]
            }
    except Exception as exc:
        record.update(
            status="skipped" if isinstance(exc, UnsupportedPolicy) else _torch_failure(torch, exc),
            error_type=type(exc).__name__,
            error=str(exc),
        )
    if device.type == "cuda":
        gc.collect()
        try:
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
        except RuntimeError as exc:
            record["cleanup_error"] = str(exc)
    return record
