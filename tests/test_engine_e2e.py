"""Opt-in 2080 Ti integration test. Requires a local CIFAR-100 dataset and cuDNN Frontend.

Set OPTIMIZE_CUDNN_GPU_TEST=1 and optionally OPTIMIZE_CUDNN_DATA_DIR (default data).
Use CUDA_VISIBLE_DEVICES to select a single card.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


def _verify_replay(database):
    # This process has never seen MobileNet, PyTorch or the preceding search.
    from optimize_cudnn import enable, native

    session = enable(database)
    import torch

    assert not torch.backends.cudnn.benchmark
    torch.manual_seed(1729)
    row, = json.loads(database.read_text())["results"]
    recipe = row["recipe"]
    target = row["signature"]

    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(24, 88, kernel_size=1, bias=False)

        def forward(self, x):
            return self.conv(x)

    model = Probe().cuda().half()

    def tensors(batch):
        def sample(channels):
            return torch.empty(batch, channels, 8, 8, dtype=torch.float16, device="cuda").normal_(0, .05)
        return sample(24).requires_grad_(), sample(88)

    def gradient(inputs):
        x, dy = inputs
        model.zero_grad(set_to_none=True)
        x.grad = None
        with native.capture() as plans:
            model(x).backward(dy)
            torch.cuda.synchronize()
        weight_plan, = [p for p in plans if p["graph"]["finalizeMode"] == "CONV_BWD_FILTER"]
        return model.conv.weight.grad.clone(), weight_plan

    known, other = tensors(128), tensors(64)
    try:
        actual, plan = gradient(known)
        stats = session.stats()
        assert stats["executions"] == 1 and stats["prepared"] == 1, stats
        assert target in stats["matches"], stats
        assert plan["signature"] == target and plan["calls"] == 1, plan
        assert plan["engine"]["engineId"] == recipe["engine_id"], plan
        knobs = {k.removeprefix("CUDNN_KNOB_TYPE_"): v
                 for k, v in (plan["engine"].get("knobChoices") or {}).items()}
        assert knobs == recipe["knobs"], (knobs, recipe)
        assert plan["engine"] != row["baseline"]

        # The same graph must hit the already prepared plan. A new batch
        # shape must bypass it even though the module and weights are shared.
        repeated, second_plan = gradient(known)
        assert second_plan == plan
        stats = session.stats()
        assert stats["executions"] == 2 and stats["prepared"] == 1, stats
        fallback, missing_plan = gradient(other)
        after = session.stats()
        assert missing_plan["signature"] != target
        assert after["executions"] == 2 and after["prepared"] == 1, after
        assert after["unmatched"] > stats["unmatched"], after
        assert not after["failures"] and not after["errors"], after
        assert not torch.backends.cudnn.benchmark
    finally:
        session.close()

    reference, original = gradient(known)
    assert original["signature"] == target and original["engine"] == row["baseline"], original
    other_reference, original_other = gradient(other)
    assert missing_plan == original_other
    for result, expected in ((actual, reference), (repeated, reference), (fallback, other_reference)):
        torch.testing.assert_close(result, expected, rtol=1e-2, atol=2e-3)
    print(json.dumps(after, sort_keys=True))


@unittest.skipUnless(os.environ.get("OPTIMIZE_CUDNN_GPU_TEST") == "1", "Opt-in cuDNN GPU integration test")
class EngineReplayTests(unittest.TestCase):
    def test_mobilenet_wgrad_reused_by_another_model_after_restart(self):
        with TemporaryDirectory() as folder:
            baseline, proposals, database = (Path(folder, name) for name in ("default.json", "search.json", "db.json"))
            cli = [sys.executable, "-m", "optimize_cudnn"]
            capture = [*cli, "engine-capture", "--model", "mobilenet_v3_small", "--batch-size", "128",
                       "--precision", "fp16", "--shape", "32x32", "--data-dir",
                       os.environ.get("OPTIMIZE_CUDNN_DATA_DIR", "data")]
            subprocess.run([*capture, "--output", baseline], check=True, timeout=600)
            prefix = "0b64ce9a"  # [128,24,8,8] -> [128,88,8,8] FP16 filter gradient
            if not any(p["signature"].startswith(prefix) for p in json.loads(baseline.read_text())["plans"]):
                self.skipTest("MobileNet did not execute this cuDNN wgrad graph on the current runtime")
            subprocess.run([*capture, "--search", "--output", proposals], check=True, timeout=600)
            tuning = subprocess.run(
                [*cli, "engine-tune", "--baseline", baseline, "--proposals", proposals,
                 "--output", database, "--max-candidates", "10", "--signature", prefix],
                timeout=600,
            )
            if database.exists():
                result, = json.loads(database.read_text())["results"]
                if result["status"] in {"baseline_fastest", "insufficient_speedup", "no_valid_candidate"}:
                    self.skipTest(f"No faster verified plan on this runtime ({result['status']})")
            tuning.check_returncode()
            subprocess.run([sys.executable, __file__, "--replay", database], check=True, timeout=600)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--replay"] and os.environ.get("OPTIMIZE_CUDNN_GPU_TEST") == "1":
        _verify_replay(Path(sys.argv[2]))
    else:
        unittest.main()
