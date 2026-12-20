"""Screen non-convolution paths, then train a finalist on four paired seeds.

    python -m examples.sequence_search --model gpt_small --shape 512 --batch-size 16 \
        --output-dir runs/gpt-512 --precision fp16

Each arm runs in its own process. See docs/sequence.md for the data contract.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

from optimize_cudnn import benchmark as bench
from optimize_cudnn import native
from optimize_cudnn.cli import _fraction, _positive, _shape
from optimize_cudnn.profiles import write_json
from optimize_cudnn.runtime import UnsupportedPolicy, get_stack, stack_key, use_policy
from optimize_cudnn.workloads import build_workload


BASE = "default/default"
LAYOUTS = {
    "gpt_small": ("default", "packed", "columns", "packed_columns"),
    "vit_tiny": ("default", "batch", "columns", "batch_columns"),
    "lstm_small": ("default", "time"),
}
ATTENTION = {"sdpa-math": "math", "sdpa-efficient": "efficient",
             "sdpa-flash": "flash", "sdpa-cudnn": "cudnn"}


def choices(model):
    policies = ("default", "cudnn-off") if model == "lstm_small" else ("default", *ATTENTION)
    return [f"{layout}/{policy}" for layout in LAYOUTS[model] for policy in policies]


def _config(args, route, seed):
    layout, policy = route.split("/")
    plugin = None
    if layout != "default" or args.model == "lstm_small":
        plugin = f"examples.sequence_models:{args.model.split('_')[0]}_{layout}"
    return bench.BenchmarkConfig(
        model=args.model, shape=args.shape, batch_size=args.batch_size, data_dir=args.data_dir,
        cache_dir=args.cache_dir, precision=args.precision, device=args.device, seed=seed,
        policy=policy, plugin=plugin, workers=args.workers, max_vram_fraction=args.max_vram_fraction,
        epochs=3, trials=1, cuda_step_timing=args.device.startswith("cuda"),
        train_limit=args.train_limit, eval_limit=args.eval_limit, download=args.download)


def _data(config):
    return build_workload(config.plugin or config.model, config.shape, config.batch_size,
                          config.data_dir, config.seed, train_limit=config.train_limit,
                          eval_limit=config.eval_limit, download=config.download, cache_dir=config.cache_dir)


def _values(torch, work, config, batch, device):
    # Backend-specific dropout masks need not coincide. Disable stochastic
    # layers only in this separate numerical check, keeping RNN training mode.
    model = work.model.train()
    model.zero_grad(set_to_none=True)
    saved = []
    try:
        for layer in model.modules():
            if isinstance(layer, (torch.nn.Dropout, torch.nn.MultiheadAttention)):
                name = "p" if isinstance(layer, torch.nn.Dropout) else "dropout"
                saved.append((layer, name, getattr(layer, name)))
                setattr(layer, name, 0.)
        with bench._autocast(torch, device, config.precision):
            y = model(batch[0])
            loss = bench._loss(torch, y, batch[1], work.task, work.ignore_index)
            loss = loss / batch[1].ne(work.ignore_index).sum()
        loss.backward()
        gradients = {k: p.grad.detach().float().cpu() for k, p in model.named_parameters() if p.requires_grad}
        return y.detach().float().cpu(), gradients, loss.item()
    finally:
        for layer, name, value in saved:
            setattr(layer, name, value)
        model.zero_grad(set_to_none=True)


def _relative_error(reference, candidate):
    if reference.keys() != candidate.keys():
        raise ValueError("Gradient parameter names changed")
    error = norm = 0.
    for k, x in reference.items():
        y = candidate[k]
        if x.shape != y.shape:
            raise ValueError(f"Shape changed for {k}")
        error += (x - y).norm().item() ** 2
        norm += x.norm().item() ** 2
    return math.sqrt(error) / max(math.sqrt(norm), 1e-12)


def _numbers(ref, output, precision):
    x, grad, loss = ref
    y, dy, other = output
    values = dict(logits=_relative_error({"out": x}, {"out": y}),
                  gradient=_relative_error(grad, dy), loss=abs(loss - other) / max(abs(loss), 1e-12))
    if not all(math.isfinite(v) for v in values.values()):
        raise FloatingPointError("Non-finite output, loss or gradient")
    limit = {"fp32": 5e-4, "fp16": .02, "bf16": .05}[precision]
    return dict(relative_errors=values, limit=limit, passed=max(values.values()) <= limit)


def _backend(operators, model):
    if model == "lstm_small":
        if "aten::_cudnn_rnn" in operators:
            return "cudnn-rnn"
        if "aten::mkldnn_rnn_layer" in operators:
            return "mkldnn-rnn"
        return "native-rnn" if "aten::lstm" in operators else None
    for key, name in (("flash_attention_for_cpu", "cpu-flash"), ("efficient_attention", "efficient"),
                      ("flash_attention", "flash"), ("cudnn_attention", "cudnn"),
                      ("attention_math", "math")):
        if any(key in op for op in operators):
            return name
    return None


def _block(torch, work, config, initial, batch, device, args, *, profile=False):
    work.model.load_state_dict(initial)
    work.model.train()
    optimizer, _ = bench._optimizer(torch, work.model, work.task)
    scaler = torch.amp.GradScaler("cuda", enabled=config.precision == "fp16", init_scale=128.,
                                  growth_interval=args.warmup + args.steps + 2)
    with bench._seeded(torch, device, args.screen_seed), use_policy(config.policy):
        def step():
            return bench._train_step(torch, work, optimizer, scaler, config, device, batch)[0]

        if profile:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
                step()
            ops = sorted({event.key for event in profiler.key_averages() if event.key.startswith("aten::")})
            return dict(backend=_backend(ops, config.model), operators=ops)
        losses = [step() for _ in range(args.warmup)]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        for _ in range(args.steps):
            losses.append(step())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ms = (perf_counter() - start) * 1000 / args.steps
        if not torch.isfinite(torch.stack(losses)).all().item() or (scaler.is_enabled() and scaler.get_scale() != 128.):
            raise FloatingPointError("Non-finite loss or skipped optimizer step")
        return ms


def _route(torch, args, route, base, initial, batch, device, ref, baseline):
    cfg = _config(args, route, args.screen_seed)
    work = _data(cfg)
    second = next(iter(work.train_loader))
    if (work.dataset != base.dataset or work.task != base.task or work.num_classes != base.num_classes
            or not all(torch.equal(a.cpu(), b) for a, b in zip(batch, second))):
        raise ValueError("Candidate changed dataset or first batch")
    state = work.model.state_dict()
    if state.keys() != initial.keys() or not all(torch.equal(state[k], initial[k]) for k in state):
        raise ValueError("Candidate changed initial weights")
    work.model.to(device)
    record = dict(route=route, fingerprint=work.model_fingerprint, plugin=cfg.plugin, policy=cfg.policy)
    with use_policy(cfg.policy):
        values = _values(torch, work, cfg, batch, device)
    record["numerical"] = _numbers(ref, values, cfg.precision)
    del values
    if not record["numerical"]["passed"]:
        return dict(record, status="numerical_mismatch")
    record.update(_block(torch, work, cfg, initial, batch, device, args, profile=True))
    if not record["backend"]:
        return dict(record, status="unverified_backend")
    if cfg.policy in ATTENTION and record["backend"] != ATTENTION[cfg.policy]:
        return dict(record, status="backend_mismatch")
    if cfg.policy == "cudnn-off" and record["backend"] == "cudnn-rnn":
        return dict(record, status="backend_mismatch")
    if route.split("/")[0] == "default" and record["backend"] == baseline["backend"]:
        return dict(record, status="same_backend")
    blocks = [[], []]
    default = _config(args, BASE, args.screen_seed)
    for _ in range(args.pairs):
        for i in (0, 1, 1, 0):
            ms = _block(torch, work if i else base, cfg if i else default, initial, batch, device, args)
            blocks[i].append(ms)
    speed = median((blocks[0][j] + blocks[0][j+1]) / (blocks[1][j] + blocks[1][j+1])
                   for j in range(0, len(blocks[0]), 2))
    return dict(record, status="ok", base_ms=blocks[0], candidate_ms=blocks[1], speedup=speed)


def _screen(args):
    if args.device.startswith("cuda"):
        native.preload_overlay()
    import torch

    cfg = _config(args, BASE, args.screen_seed)
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    if gpu and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    report = dict(schema_version=1, model=args.model, candidates=[])
    with (torch.cuda.device(device) if gpu else nullcontext()), (
            bench._cuda_budget(torch, device, cfg.max_vram_fraction, report) if gpu else nullcontext()):
        base = _data(cfg)
        initial = {k: v.clone() for k, v in base.model.state_dict().items()}
        base.model.to(device)
        batch = bench._move_batch(next(iter(base.train_loader)), device)
        if batch[0].shape[0] != args.batch_size:
            raise ValueError("Need one full training batch")
        ref = _values(torch, base, cfg, batch, device)
        _numbers(ref, ref, cfg.precision)
        baseline = _block(torch, base, cfg, initial, batch, device, args, profile=True)
        if not baseline["backend"]:
            raise RuntimeError("Could not identify default backend")
        report.update(stack=stack_key(get_stack(device)), dataset=base.dataset, complete=base.complete_dataset,
                      baseline=dict(baseline, fingerprint=base.model_fingerprint))
        _check_build(args.device, report)
        for route in args.candidate:
            try:
                row = _route(torch, args, route, base, initial, batch, device, ref, baseline)
            except (UnsupportedPolicy, RuntimeError, FloatingPointError) as exc:
                status = bench._torch_failure(torch, exc)
                if isinstance(exc, UnsupportedPolicy):
                    status = "skipped"
                row = dict(route=route, status=status, reason=str(exc))
            print(route, row["status"], row.get("speedup", ""), flush=True)
            report["candidates"].append(row)
            write_json(args.output_dir / "progress.json", report)
    report["challenger"] = _best(args.candidate, report)
    write_json(args.output_dir / "screened.json", report)


def _check_build(device, report):
    expected = os.getenv("OPTIMIZE_CUDNN_RUNTIME_BUILD")
    if device.startswith("cuda") and expected and report["stack"].get("cudnn_build") != expected:
        raise ValueError(f"Expected cuDNN {expected}, got {report['stack'].get('cudnn_build')}")


def _best(routes, report):
    rows = report["candidates"]
    if [r["route"] for r in rows] != routes:
        raise ValueError("Screen changed or is missing candidates")
    valid = [row for row in rows if row["status"] == "ok"]
    if any(not row["numerical"]["passed"] or not row["backend"]
           or not math.isfinite(row["speedup"]) or row["speedup"] <= 0 for row in valid):
        raise ValueError("Invalid candidate evidence")
    return max(valid, key=lambda r: r["speedup"], default=None)


def _pair(base, candidate, screen, seed, first):
    times = []
    for r, key in ((base, "baseline"), (candidate, "challenger")):
        if (r["status"] != "ok" or stack_key(r["stack"]) != screen["stack"]
                or len(r["trial_results"]) != 1 or r["trial_results"][0]["seed"] != seed
                or r["model_fingerprint"] != screen[key]["fingerprint"]):
            raise ValueError("Runtime, seed, model or training status changed")
        epochs = r["trial_results"][0]["epochs"]
        elapsed = [e["epoch_seconds"] for e in epochs]
        if len(elapsed) != 3 or not all(math.isfinite(t) and t > 0 for t in elapsed):
            raise ValueError("Expected three finite epoch durations")
        times.append(elapsed)
    if any(base[k] != candidate[k] for k in ("dataset", "task", "optimizer", "complete_dataset", "num_classes")):
        raise ValueError("Unmatched training records")
    if base["complete_dataset"] and base["dataset"] != screen["dataset"]:
        raise ValueError("Dataset changed after screening")
    for x, y in zip(base["trial_results"][0]["epochs"], candidate["trial_results"][0]["epochs"]):
        if any(x[k] != y[k] for k in ("samples", "batches", "labeled_elements")):
            raise ValueError("Training data lengths differ")
    a, b = base["metrics"], candidate["metrics"]
    metric = "token_accuracy" if base["task"] == "language" else "accuracy"
    if any(a[k] != b[k] for k in ("samples", "labeled_elements")):
        raise ValueError("Evaluation data lengths differ")
    if not all(math.isfinite(m[metric]) and 0 <= m[metric] <= 1 for m in (a, b)):
        raise ValueError("Invalid accuracy")
    reasons = []
    if not base["complete_dataset"]:
        reasons.append("subset")
    if any(r.get("profile", {}).get("status") != "ok" for r in (base, candidate)):
        reasons.append("missing_profile")
    if sum(times[1]) >= sum(times[0]):
        reasons.append("training_speed")
    if a[metric] - b[metric] > .01 + 1e-12:
        reasons.append("test_quality")
    if metric == "token_accuracy":
        if not all(math.isfinite(m["perplexity"]) and m["perplexity"] > 0 for m in (a, b)):
            raise ValueError("Invalid perplexity")
        if b["perplexity"] > a["perplexity"] * 1.01:
            reasons.append("perplexity")
    return dict(seed=seed, first_arm=first, metric=metric, baseline_metrics=a, candidate_metrics=b,
                baseline_epochs=times[0], candidate_epochs=times[1],
                time_change_pct=100 * (sum(times[1]) / sum(times[0]) - 1), reasons=reasons)


def _arm(cfg, path, resume, lock_fd):
    if not resume:
        args = [sys.executable, "-m", "examples.sequence_search", "--bench-worker", "--output", str(path),
                "--shape", "x".join(map(str, cfg.shape))]
        for k, v in cfg.record().items():
            if k in ("shape", "profile") or v is None or v is False:
                continue
            args.append("--" + k.replace("_", "-"))
            if v is not True:
                args.append(str(v))
        with path.with_suffix(".log").open("a") as log:
            subprocess.run(args, check=True, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
    record = json.loads(path.read_text())
    if record["config"] != cfg.record() or record["status"] != "ok":
        raise ValueError(f"Unexpected arm {path}: {record.get('error', 'configuration mismatch')}")
    return record


def _hashes(files):
    return {arm: hashlib.sha256(path.read_bytes()).hexdigest() for arm, path in files.items()}


def _train(args, screen, lock_fd):
    best = screen["challenger"]
    if not best:
        raise RuntimeError("No valid alternative. See screened.json for each reason.")
    trials = []
    for i in range(4):
        seed = args.seed + i
        order = ("candidate", "baseline") if i in (1, 2) else ("baseline", "candidate")
        files = {arm: args.output_dir / f"{seed}-{arm}.json" for arm in order}
        receipt = args.output_dir / f"{seed}-pair.json"
        # A resumed campaign may run on a different physical GPU. Never pair
        # an orphan arm from the previous launch with a newly timed arm.
        reuse = (args.resume and receipt.is_file() and all(path.is_file() for path in files.values())
                 and json.loads(receipt.read_text())["hashes"] == _hashes(files))
        records = {}
        for arm in order:
            route = BASE if arm == "baseline" else best["route"]
            cfg = _config(args, route, seed)
            print("reuse" if reuse else "train", seed, arm, route, flush=True)
            records[arm] = _arm(cfg, files[arm], reuse, lock_fd)
        pair = _pair(records["baseline"], records["candidate"], screen, seed, order[0])
        if not reuse:
            write_json(receipt, dict(pair=pair, hashes=_hashes(files), device=args.device,
                                     visible_devices=os.getenv("CUDA_VISIBLE_DEVICES")))
        trials.append(pair)
        write_json(args.output_dir / "pairs.json", trials)
    accepted = all(not t["reasons"] for t in trials)
    totals = [sum(sum(t[key]) for t in trials) for key in ("baseline_epochs", "candidate_epochs")]
    summary = dict(status="accepted" if accepted else "keep_default", model=args.model,
                   selected=best["route"] if accepted else BASE, challenger=best["route"], trials=trials,
                   stack=screen["stack"], workload=_config(args, best["route"] if accepted else BASE,
                                                          args.seed).record(),
                   time_change_pct=100 * (totals[1] / totals[0] - 1))
    write_json(args.output_dir / "validated.json", summary)
    print(summary["status"], summary["selected"], summary["time_change_pct"], flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["--bench-worker"]:
        # The standard bench command normally preloads an overlay only if the
        # native tracing adapter is enabled. Here we also need it for SDPA/RNN.
        if argv[argv.index("--device") + 1].startswith("cuda"):
            native.preload_overlay()
        from optimize_cudnn.cli import main as run
        return run(["bench", *argv[1:]])

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(LAYOUTS), required=True)
    parser.add_argument("--shape", type=_shape, required=True)
    parser.add_argument("--batch-size", type=_positive, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp16")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-vram-fraction", type=_fraction, default=.85)
    parser.add_argument("--seed", type=int, default=1755)
    parser.add_argument("--screen-seed", type=int, default=1729)
    parser.add_argument("--warmup", type=_positive, default=2)
    parser.add_argument("--steps", type=_positive, default=8)
    parser.add_argument("--pairs", type=_positive, default=2)
    parser.add_argument("--candidate", action="append", help="layout/policy, repeat to restrict the grid")
    parser.add_argument("--train-limit", type=_positive)
    parser.add_argument("--eval-limit", type=_positive)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--screen-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--screen-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    available = [c for c in choices(args.model) if c != BASE]
    args.candidate = args.candidate or available
    if len(set(args.candidate)) != len(args.candidate) or not set(args.candidate) <= set(available):
        parser.error(f"Use unique alternatives from {available}")
    for seed in (args.screen_seed, args.seed, args.seed + 3):
        _config(args, BASE, seed).validate()
    if args.seed <= args.screen_seed <= args.seed + 3:
        parser.error("Use independent screening and training seeds")
    if args.device == "cpu" and args.precision == "fp16":
        parser.error("CPU requires --precision fp32 or bf16")
    if args.screen_worker:
        return _screen(args)
    import fcntl

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    request = dict(workload=_config(args, BASE, args.seed).record(), candidates=args.candidate,
                   cudnn_build=os.getenv("OPTIMIZE_CUDNN_RUNTIME_BUILD") if args.device.startswith("cuda") else None,
                   screen_seed=args.screen_seed, pairs=args.pairs, steps=args.steps, warmup=args.warmup)
    with (out / ".lock").open("a") as lock:
        # Keep the lock in the child even if the controller exits midway.
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = out / "request.json"
        if any(f.name != ".lock" for f in out.iterdir()):
            if not args.resume or not saved.is_file() or json.loads(saved.read_text()) != request:
                parser.error("Use an empty output directory or --resume with the same request")
        write_json(saved, request)
        if not (out / "screened.json").is_file():
            subprocess.run([sys.executable, "-m", "examples.sequence_search", *argv, "--screen-worker"],
                           check=True, pass_fds=(lock.fileno(),))
        screened = json.loads((out / "screened.json").read_text())
        _check_build(args.device, screened)
        if screened["model"] != args.model or _best(args.candidate, screened) != screened["challenger"]:
            raise ValueError("Inconsistent model or candidate selection")
        if not args.screen_only:
            _train(args, screened, lock.fileno())


if __name__ == "__main__":
    raise SystemExit(main())
