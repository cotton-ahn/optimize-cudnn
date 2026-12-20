import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from optimize_cudnn import search_timer
from optimize_cudnn.benchmark import BenchmarkConfig
from optimize_cudnn.workloads import Workload


class ReplayEvidenceTests(unittest.TestCase):
    def test_counts_exclude_warmup_and_require_requested_signatures(self):
        counts = dict(a=10, b=15)
        stats = dict(failures=0, errors=[])
        session = SimpleNamespace(stats=lambda: stats, execution_counts=lambda: counts.copy())
        before = dict(a=2, b=15)

        def verify(*active):
            search_timer._verify_replay(session, frozenset(active), before, 4)

        verify("a")  # two invocations per training step
        with self.assertRaisesRegex(RuntimeError, "missing=.*b"):
            verify("a", "b")
        with self.assertRaisesRegex(RuntimeError, "unexpected=.*a"):
            verify()
        counts["a"] -= 1
        with self.assertRaisesRegex(RuntimeError, "Inconsistent"):
            verify("a")
        stats["failures"] += 1
        with self.assertRaisesRegex(RuntimeError, "replay failed"):
            verify("a")

    def test_requires_warmup_and_timed_steps(self):
        for warmup, steps in [(0, 1), (1, 0), (1, False)]:
            with self.assertRaisesRegex(ValueError, "positive"):
                search_timer.make_timer(None, None, warmup=warmup, steps=steps)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Needs PyTorch")
class TrainingTimerTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.config = BenchmarkConfig("demo", (2,), 4, Path("."), device="cpu")
        self.counts = {"a": 0}
        self.trace = []
        self.outputs = []
        self.session = SimpleNamespace(
            torch=torch, device=torch.device("cpu"), stats=lambda: {"failures": 0, "errors": []},
            execution_counts=self.counts.copy, set_active=lambda value: setattr(self, "active", value),
        )
        self.model = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.Dropout(.3), torch.nn.Linear(4, 2))

        def record(module, args, result):
            self.trace.append("step")
            self.outputs.append(result.detach().clone())
            if "a" in self.active:
                self.counts["a"] += 1

        self.model.register_forward_hook(record)
        self.batch = torch.arange(8, dtype=torch.float32).reshape(4, 2), torch.tensor([0, 1, 0, 1])
        self.workload = Workload(self.model, [self.batch], [], "classification")
        self.build = patch.object(search_timer, "build_workload", return_value=self.workload)
        self.builder = self.build.start()
        self.addCleanup(self.build.stop)
        sync = patch.object(torch.cuda, "synchronize", side_effect=lambda _: self.trace.append("sync"))
        sync.start()
        self.addCleanup(sync.stop)

    def test_restarts_model_optimizer_and_rng_without_reloading_or_timing_warmup(self):
        timer = search_timer.make_timer(self.session, self.config, warmup=1, steps=2)
        state = self.torch.random.get_rng_state()
        times = iter([0, .02, 1, 1.04])

        def clock():
            self.trace.append("clock")
            return next(times)

        with patch.object(search_timer, "perf_counter", side_effect=clock):
            self.assertAlmostEqual(timer(frozenset()), 10)
            self.assertAlmostEqual(timer(frozenset({"a"})), 20)
        self.assertEqual(self.trace, ["step", "sync", "clock", "step", "step", "sync", "clock"] * 2)
        self.builder.assert_called_once()
        self.assertEqual(self.counts["a"], 3)
        self.assertFalse(self.active)
        self.assertTrue(self.torch.equal(state, self.torch.random.get_rng_state()))
        for lhs, rhs in zip(self.outputs[:3], self.outputs[3:]):
            self.torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)

    def test_incomplete_or_unlabeled_batch_rejected(self):
        self.workload.train_loader[0] = (self.batch[0][:3], self.batch[1][:3])
        with self.assertRaisesRegex(ValueError, "full training batch"):
            search_timer.make_timer(self.session, self.config, warmup=1, steps=1)
        self.workload.train_loader[0] = self.batch
        self.batch[1].fill_(-100)
        with self.assertRaisesRegex(ValueError, "labeled"):
            search_timer.make_timer(self.session, self.config, warmup=1, steps=1)

    def test_invalid_loss_and_skipped_optimizer_update_are_rejected(self):
        timer = search_timer.make_timer(self.session, self.config, warmup=1, steps=1)
        with patch.object(search_timer.benchmark, "_train_step",
                          return_value=(self.torch.tensor(float("nan")), 4)):
            with self.assertRaisesRegex(FloatingPointError, "Non-finite"):
                timer(frozenset())
        with patch.object(self.torch.amp, "GradScaler") as scaler:
            scaler.return_value.get_scale.return_value = 64
            with self.assertRaisesRegex(FloatingPointError, "skipped"):
                timer(frozenset())
        self.assertFalse(self.active)
