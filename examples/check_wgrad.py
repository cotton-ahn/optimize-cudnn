"""Time repeated PyTorch weight gradients on the MobileNet fixture, then disable replay.

Run in a new process. Use a database with only the 0b64ce9a weight-gradient rule
to isolate one change. Times include PyTorch dispatch and supporting kernels.
"""
import argparse
import statistics

from optimize_cudnn import enable, native
from optimize_cudnn.profiles import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine-db", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    session = enable(args.engine_db)
    import torch

    torch.manual_seed(1729)
    x = torch.empty(128, 24, 8, 8, device="cuda", dtype=torch.float16).normal_(0, 0.05)
    dy = torch.empty(128, 88, 8, 8, device="cuda", dtype=torch.float16).normal_(0, 0.05)

    def op():
        return torch.nn.grad.conv2d_weight(x, (88, 24, 1, 1), dy)

    def measure():
        for _ in range(50):
            op()
        torch.cuda.synchronize()
        timings = []
        for _ in range(30):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(100):
                op()
            end.record()
            end.synchronize()
            timings.append(start.elapsed_time(end) * 1000 / 100)
        with native.capture() as plans:
            gradient = op()
            torch.cuda.synchronize()
        target, = [p for p in plans if p["signature"].startswith("0b64ce9a")]
        return gradient, dict(plan=target, median_us=statistics.median(timings), block_means_us=timings)

    if torch.backends.cudnn.benchmark:
        raise RuntimeError("This comparison needs benchmark=False")
    actual, replay = measure()
    stats = session.stats()
    session.close()
    reference, baseline = measure()
    torch.testing.assert_close(actual, reference, rtol=1e-2, atol=2e-3)
    if (stats["executions"] != 3051 or stats["failures"] or stats["errors"]
            or replay["plan"]["engine"] == baseline["plan"]["engine"]):
        raise RuntimeError(f"Expected exactly one substitution per weight gradient. Observed {stats}")
    write_json(args.output, dict(
        stack=session.stack, baseline=baseline, replay=replay, stats=stats,
        max_abs_error=(actual - reference).abs().max().item(), rtol=1e-2, atol=2e-3,
        speedup=baseline["median_us"] / replay["median_us"],
    ))


if __name__ == "__main__":
    main()
