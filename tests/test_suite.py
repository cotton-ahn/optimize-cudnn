"""Check suite scheduling and worker failures without requiring a GPU or torch."""

from argparse import ArgumentParser
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from optimize_cudnn import cli, suite
from optimize_cudnn.benchmark import BenchmarkConfig


class SuiteTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.options = [
            "--model", "resnet18", "--shape", "32x32", "--batch-size", "64", "--no-profile",
            "--devices", "cuda:0", "cuda:1", "--output-dir", str(self.root),
        ]
        self.commands = []
        self.stack = {"gpu": {"name": "example"}, "torch": "test"}
        stack.enter_context(patch.object(suite, "_devices", side_effect=list))
        stack.enter_context(patch.object(suite, "get_stack", return_value=self.stack))
        self.tool = stack.enter_context(patch.object(suite, "_tool_signature", return_value="version1"))
        self.current = stack.enter_context(patch.object(
            suite, "_current_workload", return_value=("data1", "arch1", True),
        ))
        self.worker = stack.enter_context(patch.object(suite.subprocess, "run", side_effect=self._worker))

    def _worker(self, command, check):
        self.assertEqual(command[1:4], ["-m", "optimize_cudnn", "bench"])
        parser = ArgumentParser()
        cli._bench_parser(parser)
        options = vars(parser.parse_args(command[4:]))
        output = options.pop("output")
        config = BenchmarkConfig(**options)
        self.commands.append(config)
        trial = {"seed": config.seed, "epochs": [{}] * config.epochs, "metrics": {"accuracy": 0.4}}
        data = {
            "status": "ok", "config": config.record(), "stack": self.stack,
            "trial_results": [trial], "dataset": "data1", "model_fingerprint": "arch1",
            "complete_dataset": True,
        }
        output.write_text(json.dumps(data))
        return subprocess.CompletedProcess(command, 0)

    def run_cases(self, *extra):
        parser = ArgumentParser()
        cli._bench_parser(parser, suite=True)
        args = parser.parse_args([*self.options, *extra])
        return suite.run_suite(args, cli._child_args)

    def test_per_seed_process_and_group_affinity(self):
        summary = self.run_cases("--shape", "64x64", "--seed", "9", "--policy", "cudnn-off")
        self.assertEqual(summary["statuses"], {"ok": 8})
        self.assertEqual(len(set(summary["files"])), 8)
        self.assertEqual({config.trials for config in self.commands}, {1})
        self.current.assert_not_called()
        for device, shape in (("cuda:0", (32, 32)), ("cuda:1", (64, 64))):
            group = [config for config in self.commands if config.device == device]
            self.assertEqual({config.shape for config in group}, {shape})
            self.assertEqual(
                [(config.seed, config.policy) for config in group],
                [(9, "default"), (9, "cudnn-off"), (10, "cudnn-off"), (10, "default")],
            )

    def test_resume_revalidates_data_architecture_and_tool(self):
        self.run_cases("--trials", "1")
        self.assertEqual(self.run_cases("--resume")["resumed"], 3)
        self.assertEqual(self.worker.call_count, 6)
        self.current.assert_called_once()
        for expected in (("other", "arch1", True), ("data1", "other", True), ("data1", "arch1", False)):
            self.current.return_value = expected
            self.assertEqual(self.run_cases("--resume")["resumed"], 0)
        self.current.return_value = ("data1", "arch1", True)
        self.tool.return_value = "version2"
        self.assertEqual(self.run_cases("--resume")["resumed"], 0)

    def test_invalid_cached_or_aborted_worker_does_not_report_old_success(self):
        summary = self.run_cases()
        output = Path(summary["files"][0])
        output.write_text("{")
        self.worker.side_effect = lambda command, check: subprocess.CompletedProcess(command, -9)
        failed = self.run_cases("--resume")
        self.assertEqual(failed["statuses"], {"ok": 5, "error": 1})
        self.assertEqual(failed["failures"], [{"file": str(output), "status": "error"}])
        record = json.loads(output.read_text())
        self.assertEqual(record["suite"]["returncode"], -9)
        self.assertEqual(record["config"]["seed"], 1729)
        self.worker.side_effect = self._worker
        self.assertEqual(self.run_cases("--resume")["resumed"], 5)

    def test_failed_profile_is_reported_and_retried(self):
        self.options.remove("--no-profile")
        summary = self.run_cases()
        self.assertEqual(summary["statuses"], {"ok": 6})
        self.assertEqual(len(summary["profile_failures"]), 6)
        self.assertEqual(self.run_cases("--resume")["resumed"], 0)

    def test_factories_with_external_dependencies_are_rerun(self):
        self.run_cases("--plugin", "custom:build")
        self.assertEqual(self.run_cases("--plugin", "custom:build", "--resume")["resumed"], 0)
        self.current.assert_not_called()

    def test_seed_overflow_rejected_before_launch(self):
        with self.assertRaisesRegex(ValueError, "seed"):
            self.run_cases("--seed", str(2**32 - 1))
        self.worker.assert_not_called()
