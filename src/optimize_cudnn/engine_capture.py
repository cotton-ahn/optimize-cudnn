"""Capture the actual cuDNN plans used by one warmed-up training step."""
from __future__ import annotations

from pathlib import Path

from . import benchmark, native
from .profiles import write_json
from .runtime import get_stack, stack_key, use_policy
from .workloads import build_workload


def _capture_step(torch, config, device):
    workload = build_workload(
        config.plugin or config.model, config.shape, config.batch_size, config.data_dir, config.seed,
        workers=config.workers, download=config.download, cache_dir=config.cache_dir,
        train_limit=config.train_limit, eval_limit=config.eval_limit, pin_memory=True,
    )
    batch = next(iter(workload.train_loader), None)
    if batch is None or batch[0].shape[0] != config.batch_size:
        raise ValueError("Engine capture needs one full training batch of the requested size")
    batch = benchmark._move_batch(batch, device)
    workload.model.to(device).train()
    optimizer, _ = benchmark._optimizer(torch, workload.model, workload.task)
    scaler = torch.amp.GradScaler("cuda", enabled=config.precision == "fp16")

    def step():
        benchmark._train_step(torch, workload, optimizer, scaler, config, device, batch)
        torch.cuda.synchronize(device)

    # Warm the same batch shape before recording. With --search the first
    # step can execute losing candidates, which must not look like winners.
    step()
    with native.capture() as plans:
        step()
    if not plans:
        raise RuntimeError("No cuDNN backend plans observed during the training step")
    return plans, workload.dataset, workload.model_fingerprint


def capture(config: benchmark.BenchmarkConfig) -> dict:
    """Run in a fresh process so another experiment's PyTorch cache cannot leak in."""
    config.validate()
    if config.policy not in {"default", "cudnn-benchmark", "cudnn-benchmark-all"}:
        raise ValueError("Engine capture supports default or cuDNN benchmark search")
    if config.device.partition(":")[0] != "cuda":
        raise ValueError("Engine capture requires a CUDA device")
    native.load()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    device = torch.device(config.device)
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if device.index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {device.index} is unavailable")

    with torch.cuda.device(device), use_policy(config.policy), \
            benchmark._cuda_budget(torch, device, config.max_vram_fraction, {}), \
            benchmark._seeded(torch, device, config.seed):
        with native.legacy_capture(torch.backends.cudnn.version()):
            plans, dataset, fingerprint = _capture_step(torch, config, device)
        # Record the effective search flags and the libraries loaded after
        # execution, while the requested policy is still active.
        stack = stack_key(get_stack(str(device)))
        if not stack.get("cudnn_build"):
            raise RuntimeError("Could not verify the loaded cuDNN build. Check the runtime library paths.")
        search = config.policy != "default"
        if stack["settings"]["cudnn_benchmark"] != search:
            raise RuntimeError("The effective cuDNN benchmark setting changed during capture")

    recorded = config.record()
    settings = {key: recorded[key] for key in (
        "model", "plugin", "shape", "batch_size", "precision", "policy", "seed", "max_vram_fraction",
    )}
    settings.update(device=str(device), search=search, dataset=dataset, model_fingerprint=fingerprint,
                    warmup_steps=1, captured_steps=1)
    return {"stack": stack, "plans": plans, "config": settings}


def _run(args) -> int:
    config = benchmark.BenchmarkConfig(
        model=args.model, shape=args.shape, batch_size=args.batch_size, device=args.device,
        precision=args.precision, data_dir=args.data_dir, cache_dir=args.cache_dir,
        train_limit=args.train_limit, eval_limit=args.eval_limit, workers=args.workers,
        plugin=args.plugin, seed=args.seed, download=args.download,
        max_vram_fraction=args.max_vram_fraction, policy=args.policy,
    )
    write_json(args.output, capture(config))
    return 0


def register(commands) -> None:
    from .cli import _fraction, _positive, _shape

    parser = commands.add_parser("engine-capture", help="Record cuDNN plans from one warmed-up training step")
    parser.add_argument("--model", required=True)
    parser.add_argument("--shape", type=_shape, required=True)
    parser.add_argument("--batch-size", type=_positive, required=True)
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--max-vram-fraction", type=_fraction, default=0.85)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--train-limit", type=_positive)
    parser.add_argument("--eval-limit", type=_positive)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--plugin", help="Python workload factory as module:callable")
    parser.add_argument("--output", type=Path, required=True)
    search = parser.add_mutually_exclusive_group()
    search.add_argument("--search", action="store_const", dest="policy", const="cudnn-benchmark",
                        help="Enable PyTorch convolution benchmarking during warm-up")
    search.add_argument("--search-all", action="store_const", dest="policy", const="cudnn-benchmark-all",
                        help="Enable benchmarking with benchmark_limit=0")
    parser.set_defaults(handler=_run, policy="default")
