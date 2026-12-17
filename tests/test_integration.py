"""CPU-only checks for CLI, engine evidence, layout scope and profile activation."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from optimize_cudnn import cli, native, profiles
from optimize_cudnn.frontend import observed_configs
from optimize_cudnn.layout import channels_last
from optimize_cudnn.layers import compare_layers
from optimize_cudnn.workloads import _architecture


class NativeTests(unittest.TestCase):
    def test_unsupported_dependency_does_not_run_benchmark(self):
        from optimize_cudnn.benchmark import BenchmarkConfig, run_benchmark
        from optimize_cudnn.runtime import UnsupportedPolicy
        with patch("optimize_cudnn.native.load", side_effect=UnsupportedPolicy("headers missing")):
            result = run_benchmark(BenchmarkConfig("unet", (96, 96), 4, Path("."), policy="heuristic-a"))
        self.assertEqual(result["status"], "skipped")
        self.assertIn("headers", result["error"])

    def test_real_plan_schema_dedup_and_config_export(self):
        def plan(engine):
            return json.dumps({
                "GPUProfile": {"pciDeviceId": 0},
                "operationGraph": {"finalizeMode": "CONV_BWD_DATA", "tensors": [{"dim": [3, 4]}]},
                "engine": {"engineId": engine, "payload": {"cubin": "binary"}, "knobChoices": {"CUDNN_KNOB_TYPE_TILE_SIZE": 2}},
            }).encode()
        choices = native._summarize([plan(7), plan(7), plan(2), b"{}", b"invalid"])
        self.assertEqual([c["calls"] for c in choices], [2, 1])
        self.assertEqual(choices[0]["signature"], choices[1]["signature"])
        self.assertNotIn("GPUProfile", choices[0])
        self.assertNotIn("payload", choices[0]["engine"])
        stack = {"torch": "test"}
        sample = {"config": {}, "trial_results": [{"seed": 1}],
                  "profile": {"status": "ok", "execution_plans": choices, "operation_kernels": [
                      {"calls": 2, "device_us": 5, "operator": "op", "name": "k", "phase": "backward"}]}}
        report = {"kernel_analysis": compare_layers(
            {json.dumps(stack, separators=(",", ":")): [sample]},
            [{"stack": stack, "policies": [{"policy": "default", "seeds": [1], "quality_pass": True, "trials": 1}]}],
        )}
        self.assertTrue(report["kernel_analysis"]["execution_plans"][0]["config_changed"])
        self.assertEqual(observed_configs(report, choices[0]["signature"]), [(7, {"TILE_SIZE": 2}), (2, {"TILE_SIZE": 2})])
        self.assertEqual(observed_configs(report, "unknown"), [])

    def test_heuristic_cleanup_on_failure(self):
        with patch.object(native, "load") as get:
            with self.assertRaises(RuntimeError), native.heuristic("heuristic-b"):
                raise RuntimeError("failure")
        self.assertEqual([c.args[0] for c in get.return_value.oc_mode.call_args_list], [2, 0])


class LayoutTests(unittest.TestCase):
    def test_discovery_and_direct_layout_restore_on_exception(self):
        import torch

        class Dummy(torch.nn.Module):
            def forward(self, x):
                return x

        model = Dummy()
        other = torch.nn.Identity()
        images = torch.rand(3, 3, 8, 9)
        for module in (model, None):
            with self.assertRaisesRegex(ValueError, "failure"), channels_last(
                shape=(8, 9), batch_size=3, device="cpu", fingerprint=_architecture(model), module=module
            ):
                self.assertIs(other(images), images)
                output = model(images)
                self.assertTrue(output.is_contiguous(memory_format=torch.channels_last))
                torch.testing.assert_close(output, images)
                self.assertTrue(model(images[:2]).is_contiguous(memory_format=torch.channels_last))
                self.assertFalse(model(images[:, :, :, :5]).is_contiguous(memory_format=torch.channels_last))
                raise ValueError("failure")
            self.assertIs(model(images), images)


class CliTests(unittest.TestCase):
    def test_tune_rejects_an_incomplete_job(self):
        with TemporaryDirectory() as directory, patch("sys.stderr", new=StringIO()), self.assertRaises(SystemExit):
            cli.main(["tune", "--model", "unet", "--train-limit", "4", "--output-dir", directory])

    def test_tune_writes_report_without_enabling_unmeasured_policy(self):
        summary = {"files": [], "statuses": {"skipped": 1}}
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()), \
                patch("optimize_cudnn.suite.run_suite", return_value=summary):
            self.assertEqual(cli.main(["tune", "--model", "unet", "--output-dir", directory]), 1)
            self.assertEqual(profiles.read_profile(Path(directory, "profile.json"))["entries"], [])
            self.assertTrue(Path(directory, "summary.md").exists())

    def test_activation_preserves_unrelated_stack_and_revokes_regression(self):
        entries = [{"workload": {"model": name}, "stack": {}, "policy": "cudnn-off"} for name in ("a", "b")]
        report = {"comparisons": [{"protocol": {"workload": {"model": "a"}}, "stacks": [
            {"stack": {}, "policies": [{"policy": "default", "ineligibility_reasons": []}]}]}]}
        with TemporaryDirectory() as directory:
            path = Path(directory, "active.json")
            profiles.write_json(path, {"schema_version": 1, "entries": entries})
            profiles.activate_profile(report, {"schema_version": 1, "entries": []}, path)
            self.assertEqual(profiles.read_profile(path)["entries"], entries[1:])
