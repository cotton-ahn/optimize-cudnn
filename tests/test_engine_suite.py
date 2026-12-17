import argparse
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from optimize_cudnn import engine_suite as suite


def plan(graph_id, engine_id):
    graph = {"graph": graph_id}
    return dict(graph=graph, signature=suite._digest(graph), engine={"engineId": engine_id})


class EngineSuiteTests(unittest.TestCase):
    def setUp(self):
        available = patch("torch.cuda.is_available", return_value=True)
        available.start()
        self.addCleanup(available.stop)
        budget = patch("torch.cuda.set_per_process_memory_fraction")
        self.memory_budget = budget.start()
        self.addCleanup(budget.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.base, self.foreign, self.out = (root / name for name in ("base.json", "other.json", "result.json"))
        self.stack = dict(gpu={"name": "test"}, cudnn_runtime=[9, 10, 2], cudnn_build="9.10.2.21")
        self.defaults = [plan("x", 9), plan("y", 12)]
        self.base.write_text(json.dumps(dict(stack=self.stack, plans=self.defaults)))
        self.foreign.write_text(json.dumps(dict(stack={"gpu": "other"}, plans=[plan("x", 1), plan("z", 7)])))
        self.parser = argparse.ArgumentParser()
        suite.register(self.parser.add_subparsers())

    def run_cli(self, *flags):
        args = self.parser.parse_args(["engine-tune", "--baseline", str(self.base), "--output", str(self.out),
                                       "--proposals", str(self.foreign), *flags])
        with patch.object(suite, "get_stack", return_value=self.stack), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            return args.handler(args)

    def test_raw_and_foreign_proposals_are_grouped_by_exact_graph(self):
        raw = self.out.parent / "raw.json"
        raw.write_text(json.dumps([plan("x", 1), plan("x", 3), plan("y", 5)]))
        target = self.defaults[0]
        trial = dict(signature=target["signature"], status="selected", candidates=[{"status": "ok"}])
        with patch.object(suite, "tune_graph", return_value=trial) as tune:
            self.assertEqual(self.run_cli(str(raw), "--signature", target["signature"][:8],
                                          "--device", "cuda:1", "--workspace-mib", "2", "--explore-limit", "3"), 0)
            self.memory_budget.assert_called_once_with(.85, "cuda:1")
            tune.assert_called_once_with(target, [{"engineId": 1}, {"engineId": 3}], "cuda:1",
                                         min_speedup=1., max_candidates=32, explore_limit=3,
                                         repeats=16, max_workspace_bytes=2 * 2**20)
        result = json.loads(self.out.read_text())
        self.assertEqual(result["stack"], self.stack)
        self.assertEqual(result["results"], [trial])
        self.assertGreaterEqual(result["tuning_seconds"], 0)

    def test_only_matching_checkpoints_are_resumed_after_interrupt(self):
        self.base.write_text(json.dumps(self.defaults))
        x, y = (dict(signature=row["signature"], status="baseline_fastest") for row in self.defaults)
        with patch.object(suite, "tune_graph", side_effect=[x, RuntimeError("interrupted")]):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.run_cli()
        self.assertEqual(json.loads(self.out.read_text())["results"], [x])
        with patch.object(suite, "tune_graph", return_value=y) as tune:
            with self.assertRaisesRegex(ValueError, "Cannot resume"):
                self.run_cli("--resume", "--repeats", "3")
            self.assertEqual(self.run_cli("--resume"), 0)
            self.assertEqual(tune.call_count, 1)
            self.assertEqual(tune.call_args.args[0], self.defaults[1])
        self.assertEqual(json.loads(self.out.read_text())["results"], [x, y])

    def test_mismatch_and_invalid_inputs_fail_before_tuning(self):
        with patch.object(suite, "tune_graph") as tune:
            with self.assertRaisesRegex(ValueError, "Expected one graph"):
                self.run_cli("--signature", "missing")
            with self.assertRaisesRegex(ValueError, "separate output"):
                self.run_cli("--output", str(self.base))
            self.base.write_text(self.foreign.read_text())
            with self.assertRaisesRegex(ValueError, "stack differs"):
                self.run_cli()
            self.base.write_text(json.dumps([plan("x", 1), plan("x", 2)]))
            with self.assertRaisesRegex(ValueError, "Multiple baseline"):
                self.run_cli()
            self.base.write_text(json.dumps([dict(plan("x", 1), signature="wrong")]))
            with self.assertRaisesRegex(ValueError, "graph signature"):
                self.run_cli()
            tune.assert_not_called()
