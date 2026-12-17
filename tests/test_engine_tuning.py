import hashlib
import json
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from optimize_cudnn import engine_tuning as tuning
from optimize_cudnn.frontend import PlanRecipe


def capture(mode="CONV_BWD_FILTER"):
    op = dict(mode="CUDNN_CROSS_CORRELATION", mathPrec="CUDNN_DATA_FLOAT",
              alpha=1, beta=0, pad=[0, 0], stride=[1, 1], dilation=[1, 1])
    op.update(zip(tuning._CONV[mode], ["x", "w", "y"]))
    tensors = [
        dict(name="x", dim=[1, 4, 3, 3], stride=[36, 9, 3, 1], dataType="CUDNN_DATA_FLOAT"),
        dict(name="w", dim=[6, 2, 1, 1], stride=[2, 1, 1, 1], dataType="CUDNN_DATA_FLOAT"),
        dict(name="y", dim=[1, 6, 3, 3], stride=[54, 9, 3, 1], dataType="CUDNN_DATA_FLOAT"),
    ]
    graph = dict(finalizeMode=mode, nodes=[op], tensors=tensors)
    signature = hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest()
    return dict(graph=graph, signature=signature, engine={"engineId": 54})


class CaptureTests(unittest.TestCase):
    def test_invalid_settings_and_signature_checked_before_importing_cuda(self):
        row = capture()
        row["graph"]["tensors"][0]["dim"][0] += 1
        with patch.object(tuning, "_modules") as load:
            self.assertEqual(tuning.tune_graph(row, [], "cuda:0")["status"], "signature_mismatch")
            for options in ({"min_speedup": .9}, {"min_speedup": float("nan")}, {"repeats": 0},
                            {"max_candidates": 0}, {"explore_limit": -1}, {"max_workspace_bytes": -1}):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    tuning.tune_graph(row, [], "cuda:0", **options)
            load.assert_not_called()

    def test_invalid_graphs_rejected_before_allocation(self):
        for update in (dict(dim=[1, 3, 3, 3]), dict(dim=[1, 4, 3, 4]), dict(stride=[36, 4, 3, 1]),
                       dict(dataType="CUDNN_DATA_INT8"), dict(isVirtual=True), dict(vectCount=4)):
            graph = capture()["graph"]
            graph["tensors"][0].update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                tuning._describe(graph)

    def test_grouped_references_match_autograd_in_all_three_directions(self):
        import torch

        for mode in tuning._CONV:
            with self.subTest(mode=mode):
                spec = tuning._describe(capture(mode)["graph"])
                self.assertEqual(spec[-1], 2)
                frontend = MagicMock()
                frontend.pygraph.return_value.tensor_like.side_effect = ["a", "b"]
                _, pack, refs = tuning._build(torch, frontend, spec, "cpu", torch.Generator())
                ref = next(iter(refs.values()))
                a, b = pack["a"], pack["b"]
                if mode == "CONV_FORWARD":
                    expected = torch.nn.functional.conv2d(a, b, groups=2)
                elif mode == "CONV_BWD_DATA":
                    x = torch.zeros_like(ref, requires_grad=True)
                    torch.nn.functional.conv2d(x, b, groups=2).backward(a)
                    expected = x.grad
                else:
                    w = torch.zeros_like(ref, requires_grad=True)
                    torch.nn.functional.conv2d(a, w, groups=2).backward(b)
                    expected = w.grad
                torch.testing.assert_close(ref, expected)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.row = capture()
        self.trial = dict(status="ok", source="explicit", engine_id=54, knobs={}, median_ms=.16)
        self.recipe = PlanRecipe(self.row["signature"], {}, "1.35.1", 28, {"TILE_SIZE": 8}, "engine", 0, .02)

    def test_baseline_must_be_explicit_and_identical(self):
        for changes in (dict(knobs={"TILE_SIZE": 4}), dict(source="local"), dict(status="workspace_limit")):
            report = dict(candidates=[dict(self.trial, **changes)])
            self.assertEqual(tuning._assess(report, (54, {}), self.recipe, 1), "baseline_unavailable")

    def test_identical_plan_cannot_win_by_noise(self):
        baseline = PlanRecipe("key", {}, "1.35.1", 54, {}, "baseline", 0, .15)
        report = dict(candidates=[self.trial])
        self.assertEqual(tuning._assess(report, (54, {}), baseline, 1), "baseline_fastest")
        self.assertEqual(report["speedup"], 1)
        self.assertEqual(tuning._assess(report, (54, {}), self.recipe, 9), "insufficient_speedup")

    def test_requires_new_inputs_and_passed_replay(self):
        torch = MagicMock()
        torch.cuda.OutOfMemoryError = MemoryError
        torch.testing = SimpleNamespace(assert_close=MagicMock())
        cudnn = SimpleNamespace(cudnnGraphNotSupportedError=RuntimeError)
        proposal = dict(engineId=28, knobChoices={"CUDNN_KNOB_TYPE_TILE_SIZE": 8})
        for fail in (False, True):
            torch.testing.assert_close.side_effect = AssertionError("bad output") if fail else None
            with (
                self.subTest(fail=fail),
                patch.object(tuning, "_modules", return_value=(torch, cudnn)),
                patch.object(tuning, "_build", side_effect=[("first", {}, {}), ("second", {"y": MagicMock()}, {"y": 1})]) as build,
                patch.object(tuning, "autotune_plan", return_value=(self.recipe, [self.trial])) as time,
                patch.object(tuning, "prepare_plan") as prepare,
            ):
                result = tuning.tune_graph(self.row, [proposal, proposal], "cuda:0", explore_limit=3)
                self.assertEqual(build.call_count, 2)
                self.assertEqual(time.call_args.kwargs["engine_configs"], [(54, {}), (28, {"TILE_SIZE": 8})])
                self.assertEqual(time.call_args.kwargs["explore_limit"], 3)
                self.assertEqual(prepare.call_args.args[0], "second")
                self.assertEqual(result["baseline_ms"], .16)
                self.assertEqual(result["speedup"], 8)
                self.assertEqual(result["status"], "replay_failed" if fail else "selected")
                self.assertEqual(result["recipe"], None if fail else self.recipe.to_dict())
