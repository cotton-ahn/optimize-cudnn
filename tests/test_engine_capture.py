"""Exercise capture without loading a native library or needing CUDA."""

import argparse
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from optimize_cudnn import engine_capture as recorder
from optimize_cudnn.benchmark import BenchmarkConfig
from optimize_cudnn.workloads import Workload


class CaptureTests(unittest.TestCase):
    def test_command_policy_and_output(self):
        parser = argparse.ArgumentParser()
        recorder.register(parser.add_subparsers())
        result = {"stack": {}, "plans": [{"calls": 1}], "config": {}}
        with TemporaryDirectory() as folder, patch.object(recorder, "capture", return_value=result) as capture:
            output = Path(folder) / "plans.json"
            for flags, policy in [([], "default"), (["--search"], "cudnn-benchmark"),
                                  (["--search-all"], "cudnn-benchmark-all")]:
                args = parser.parse_args([
                    "engine-capture", "--model", "custom", "--plugin", "library:model",
                    "--batch-size", "8", "--shape", "32x32", "--output", str(output), *flags,
                ])
                self.assertEqual(args.handler(args), 0)
                config = capture.call_args.args[0]
                self.assertEqual((config.policy, config.plugin, config.shape), (policy, "library:model", (32, 32)))
                self.assertEqual(json.loads(output.read_text()), result)

    def test_cpu_and_invalid_config_rejected_before_loading(self):
        with patch.object(recorder.native, "load") as load:
            for kwargs in ({"device": "cpu"}, {"workers": -1}, {"policy": "cudnn-off"}):
                with self.assertRaises(ValueError):
                    recorder.capture(BenchmarkConfig("test", (4,), 2, Path("data"), **kwargs))
            load.assert_not_called()

    def test_warmup_is_outside_capture_and_batch_is_reused(self):
        import torch

        model = torch.nn.Linear(3, 2)
        batch = torch.randn(2, 3), torch.tensor([0, 1])
        workload = Workload(model, [batch], [], "classification", dataset="test", model_fingerprint="net")
        observed = []
        model.register_forward_hook(lambda _, inputs, output: observed.append(inputs[0]))

        @contextmanager
        def trace():
            self.assertEqual(len(observed), 1)
            yield [{"calls": 1}]
            self.assertEqual(len(observed), 2)

        config = BenchmarkConfig("custom", (3,), 2, Path("data"), plugin="demo:model")
        with patch.object(recorder, "build_workload", return_value=workload) as build, \
                patch.object(recorder.native, "capture", trace), patch.object(torch.cuda, "synchronize"):
            result = recorder._capture_step(torch, config, torch.device("cpu"))
        self.assertEqual(result, ([{"calls": 1}], "test", "net"))
        self.assertEqual(build.call_args.args[0], "demo:model")
        self.assertIs(observed[0], observed[1])
        self.assertIsNotNone(model.weight.grad)

    def test_empty_or_partial_batch_cannot_be_mislabeled(self):
        import torch

        config = BenchmarkConfig("custom", (3,), 4, Path("data"))
        for batches in ([], [(torch.randn(2, 3), torch.tensor([0, 1]))]):
            with patch.object(recorder, "build_workload", return_value=Workload(None, batches, [], "classification")), \
                    self.assertRaisesRegex(ValueError, "full training batch"):
                recorder._capture_step(torch, config, torch.device("cpu"))

    def test_stack_reflects_search_and_rejects_unverified_build(self):
        import torch

        config = BenchmarkConfig("custom", (3,), 2, Path("data"), policy="cudnn-benchmark")

        def stack(device):
            return {"cudnn_package": version, "settings": {"cudnn_benchmark": torch.backends.cudnn.benchmark}}

        with patch.object(recorder.native, "load"), \
                patch.object(recorder.benchmark, "_seeded", return_value=nullcontext()), \
                patch.object(recorder.benchmark, "_cuda_budget", return_value=nullcontext()), \
                patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.backends.cudnn, "version", return_value=91002), \
                patch.object(torch.backends.cudnn, "is_available", return_value=True), \
                patch.object(torch.cuda, "device_count", return_value=1), \
                patch.object(torch.cuda, "device", return_value=nullcontext()), \
                patch.object(recorder, "_capture_step", return_value=([{"calls": 1}], "test", "net")), \
                patch.object(recorder, "get_stack", side_effect=stack):
            before = torch.backends.cudnn.benchmark
            for version in ("9.10.2.21", "9.29.0.40"):
                doc = recorder.capture(config)
                self.assertTrue(doc["config"]["search"])
                self.assertEqual(doc["stack"]["cudnn_build"], version)
                self.assertEqual(doc["config"]["shape"], [3])
                self.assertNotIn("epochs", doc["config"])
            version = None
            with self.assertRaisesRegex(RuntimeError, "verify"):
                recorder.capture(config)
            self.assertEqual(torch.backends.cudnn.benchmark, before)
