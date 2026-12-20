"""CPU tests of the alternative layouts and the paired training contract."""
from importlib.util import find_spec
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from examples import sequence_search as search
from optimize_cudnn.workloads import build_workload


class SequenceSearchTests(unittest.TestCase):
    def test_candidates(self):
        for model, n in [("vit_tiny", 20), ("gpt_small", 20), ("lstm_small", 4)]:
            routes = search.choices(model)
            self.assertEqual((len(routes), len(set(routes))), (n, n))
            self.assertEqual(routes[0], search.BASE)

    def test_detect_backend_does_not_infer_cudnn_from_attention_wrapper(self):
        for op, expected in [
            ("aten::scaled_dot_product_attention", None),
            ("aten::_scaled_dot_product_attention_math", "math"),
            ("aten::_scaled_dot_product_efficient_attention", "efficient"),
            ("aten::_scaled_dot_product_flash_attention_for_cpu", "cpu-flash"),
            ("aten::_scaled_dot_product_cudnn_attention", "cudnn"),
        ]:
            self.assertEqual(search._backend([op], "gpt_small"), expected)
        self.assertEqual(search._backend(["aten::_cudnn_rnn", "aten::lstm"], "lstm_small"), "cudnn-rnn")
        self.assertEqual(search._backend(["aten::lstm"], "lstm_small"), "native-rnn")

    def test_training_guards(self):
        def result(who, elapsed, **kwargs):
            epochs = [dict(epoch_seconds=elapsed, samples=5, batches=3, labeled_elements=10)] * 3
            record = dict(status="ok", stack={}, model_fingerprint=who, dataset="sample", task="language",
                          num_classes=4, optimizer={}, complete_dataset=True, profile={"status": "ok"},
                          trial_results=[dict(seed=7, epochs=epochs)],
                          metrics=dict(samples=5, labeled_elements=10, token_accuracy=.5, perplexity=100))
            return {**record, **kwargs}

        screen = dict(stack={"cudnn_build": None}, dataset="sample",
                      baseline=dict(fingerprint="baseline"), challenger=dict(fingerprint="candidate"))
        a, b = result("baseline", 5), result("candidate", 4)
        pair = lambda: search._pair(a, b, screen, 7, "candidate")
        self.assertEqual(pair()["reasons"], [])
        self.assertAlmostEqual(pair()["time_change_pct"], -20.)
        b["metrics"].update(token_accuracy=.48, perplexity=102)
        self.assertEqual(pair()["reasons"], ["test_quality", "perplexity"])
        b = result("candidate", 5, profile={})
        a["complete_dataset"] = b["complete_dataset"] = False
        self.assertEqual(pair()["reasons"], ["subset", "missing_profile", "training_speed"])
        b["dataset"] = "different"
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            pair()

    def test_preload_overlay_in_bench_child(self):
        with patch.object(search.native, "preload_overlay") as preload, patch("optimize_cudnn.cli.main") as run:
            run.side_effect = lambda args: preload.call_count
            self.assertEqual(search.main(["--bench-worker", "--device", "cpu"]), 0)
            self.assertEqual(search.main(["--bench-worker", "--device", "cuda:0"]), 1)
            run.assert_called_with(["bench", "--device", "cuda:0"])
        with patch.dict(os.environ, OPTIMIZE_CUDNN_RUNTIME_BUILD="9.29.0.40"):
            with self.assertRaisesRegex(ValueError, "Expected cuDNN"):
                search._check_build("cuda:0", {"stack": {"cudnn_build": "9.10.2.21"}})

    @unittest.skipUnless(find_spec("fcntl"), "requires POSIX file locking")
    def test_resume_requires_identical_request(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            args = ["--model", "gpt_small", "--shape", "32", "--batch-size", "4",
                    "--output-dir", str(path), "--screen-only"]
            screen = dict(model="gpt_small", stack={}, challenger=None,
                          candidates=[dict(route=c, status="skipped") for c in search.choices("gpt_small")[1:]])
            with patch.dict(os.environ, OPTIMIZE_CUDNN_RUNTIME_BUILD=""), patch.object(search.subprocess, "run") as child:
                child.side_effect = lambda *a, **k: search.write_json(path / "screened.json", screen)
                search.main(args)
                self.assertEqual(child.call_count, 1)
                search.main([*args, "--resume"])
                self.assertEqual(child.call_count, 1)
                with self.assertRaises(SystemExit):
                    search.main([*args, "--resume", "--seed", "123"])
                screen["candidates"].pop()
                search.write_json(path / "screened.json", screen)
                with self.assertRaisesRegex(ValueError, "missing candidates"):
                    search.main([*args, "--resume"])
            self.assertEqual(len(json.loads((path / "request.json").read_text())["candidates"]), 19)

    def test_resume_never_combines_a_previous_arm_with_a_new_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            args = SimpleNamespace(output_dir=directory, seed=41, model="lstm_small", resume=True, device="cpu")
            screen = dict(challenger=dict(route="time/default"), stack={})
            cfg = SimpleNamespace(record=lambda: {})
            runs = []

            def arm(config, path, reuse, fd):
                if not reuse:
                    runs.append(path.name)
                    path.write_text(path.name)
                return {}

            trial = dict(baseline_epochs=[3.] * 3, candidate_epochs=[2.] * 3, reasons=[])
            with (patch.object(search, "_config", return_value=cfg),
                  patch.object(search, "_arm", side_effect=arm),
                  patch.object(search, "_pair", return_value=trial)):
                search._train(args, screen, 7)
                self.assertEqual(len(runs), 8)
                runs.clear()
                search._train(args, screen, 7)
                self.assertEqual(runs, [])
                (directory / "42-baseline.json").unlink()
                (directory / "43-pair.json").unlink()
                (directory / "44-candidate.json").write_text("altered")
                search._train(args, screen, 7)
                self.assertEqual(runs, ["42-candidate.json", "42-baseline.json",
                                        "43-candidate.json", "43-baseline.json",
                                        "44-baseline.json", "44-candidate.json"])


@unittest.skipUnless(all(find_spec(pkg) for pkg in ("numpy", "PIL", "torch", "filelock")),
                     "requires benchmark dependencies")
class SequenceLayoutsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "wiki.train.tokens").write_text("a b c d a b c d\n" * 10)
        (self.root / "wiki.test.tokens").write_text("a b c z a b c d\n" * 4)

    def _equal(self, name, plugins, shape):
        import torch
        reference = build_workload(name, shape, 3, self.root, 7, train_limit=6, eval_limit=3)
        batch, targets = next(iter(reference.train_loader))
        state = torch.get_rng_state()
        self.addCleanup(torch.set_rng_state, state)

        def step(model):
            torch.random.default_generator.manual_seed(17)
            logits = model.train()(batch)
            logits.square().mean().backward()
            grads = {k: p.grad for k, p in model.named_parameters()}
            return logits.detach(), grads

        first, grads = step(reference.model)
        for plugin in plugins:
            with self.subTest(plugin=plugin):
                torch.set_rng_state(state)
                other = build_workload("examples.sequence_models:" + plugin,
                                       shape, 3, self.root, 7, train_limit=6, eval_limit=3)
                self.assertTrue(torch.equal(torch.get_rng_state(), state))
                self.assertNotEqual(reference.model_fingerprint, other.model_fingerprint)
                self.assertEqual(reference.dataset, other.dataset)
                self.assertFalse(other.complete_dataset)
                x, y = next(iter(other.train_loader))
                self.assertTrue(torch.equal(batch, x) and torch.equal(targets, y))
                torch.testing.assert_close(other.model.state_dict(), reference.model.state_dict(), atol=0, rtol=0)
                if name == "gpt_small":
                    self.assertIs(other.model.head.weight, other.model.token_embedding.weight)
                if "columns" in plugin:
                    internal = [m for m in other.model.modules()
                                if isinstance(m, torch.nn.Linear) and m is not other.model.head]
                    self.assertTrue(internal and all(m.weight.stride(0) == 1 for m in internal))
                output, other_grads = step(other.model)
                torch.testing.assert_close(output, first, atol=2e-5, rtol=1e-4)
                torch.testing.assert_close(other_grads, grads, atol=2e-5, rtol=1e-4)

    def test_gpt(self):
        self._equal("gpt_small", ["gpt_packed", "gpt_columns", "gpt_packed_columns"], (8,))

    def test_lstm(self):
        self._equal("examples.sequence_models:lstm_default", ["lstm_time"], (8,))

    @unittest.skipUnless(find_spec("torchvision"), "requires torchvision")
    def test_vit_including_training_dropout(self):
        from PIL import Image

        raw = self.root / "cifar-100-python"
        raw.mkdir()
        for split in ("train", "test", "meta"):
            (raw / split).touch()

        class CIFAR:
            def __init__(self, root, train):
                self.label = 3 if train else 7

            def __getitem__(self, index):
                return Image.new("RGB", (32, 32), (12, 66, index % 256)), self.label

        with patch("torchvision.datasets.CIFAR100", CIFAR):
            self._equal("vit_tiny", ["vit_batch", "vit_columns", "vit_batch_columns"], (32, 32))

    def test_numerical_check_catches_gradient_change(self):
        import torch
        x = torch.ones(3)
        ref = (x, {"a": x}, 1.)
        self.assertTrue(search._numbers(ref, ref, "fp16")["passed"])
        self.assertFalse(search._numbers(ref, (x, {"a": x * 2}, 1.), "fp16")["passed"])
        with self.assertRaises(FloatingPointError):
            search._numbers(ref, (x, {"a": x * torch.inf}, 1.), "fp16")
