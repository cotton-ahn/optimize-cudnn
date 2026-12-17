from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from optimize_cudnn import operator_check as check


def _row(mode="CONV_FORWARD", data_type="CUDNN_DATA_FLOAT"):
    names = {"CONV_FORWARD": ("X", "W", "Y"), "CONV_BWD_DATA": ("dX", "W", "dY"),
             "CONV_BWD_FILTER": ("X", "dW", "dY")}[mode]
    op = dict(mode="CUDNN_CROSS_CORRELATION", mathPrec="CUDNN_DATA_FLOAT", alpha=1, beta=0,
              stride=[1, 1], dilation=[1, 1], pad=[0, 0])
    op.update(zip(names, "xwy"))
    graph = dict(finalizeMode=mode, nodes=[op], tensors=[
        dict(name="x", dim=[1, 4, 3, 3], stride=[36, 9, 3, 1], dataType=data_type),
        dict(name="w", dim=[6, 2, 1, 1], stride=[2, 1, 1, 1], dataType=data_type),
        dict(name="y", dim=[1, 6, 3, 3], stride=[54, 9, 3, 1], dataType=data_type),
    ])
    return dict(graph=graph, signature=check._digest(graph), recipe={"engine_id": 28}, baseline={"engineId": 54})


class OperatorTests(unittest.TestCase):
    def test_grouped_reference_all_three_directions(self):
        import torch

        for mode in ("CONV_FORWARD", "CONV_BWD_DATA", "CONV_BWD_FILTER"):
            with self.subTest(mode=mode):
                spec = check._describe(_row(mode)["graph"])
                fn, output, dtype = check._operator(torch, spec, "cpu")
                self.assertEqual(dtype, torch.float32)
                self.assertEqual(fn.keywords["groups"], 2)
                actual = fn()
                self.assertEqual(list(actual.shape), output["dim"])
                if mode == "CONV_FORWARD":
                    x, w = fn.args
                    expected = torch.nn.functional.conv2d(x, w, groups=2)
                elif mode == "CONV_BWD_DATA":
                    _, w, dy = fn.args
                    x = torch.zeros_like(actual, requires_grad=True)
                    torch.nn.functional.conv2d(x, w, groups=2).backward(dy)
                    expected = x.grad
                else:
                    x, _, dy = fn.args
                    w = torch.zeros_like(actual, requires_grad=True)
                    torch.nn.functional.conv2d(x, w, groups=2).backward(dy)
                    expected = w.grad
                torch.testing.assert_close(actual, expected)

    def test_nonstandard_strides_and_half_precision_preserved(self):
        import torch

        row = _row(data_type="CUDNN_DATA_HALF")
        row["graph"]["tensors"][0]["stride"] = [36, 1, 12, 4]
        fn, _, dtype = check._operator(torch, check._describe(row["graph"]), "cpu")
        self.assertEqual(dtype, torch.float16)
        self.assertEqual(fn.args[0].stride(), (36, 1, 12, 4))
        self.assertEqual(fn.args[0].dtype, torch.float16)

    def test_group_timers_wrap_multiple_calls(self):
        op, stream, start, end = (MagicMock() for _ in range(4))
        start.elapsed_time.return_value = 4.
        with patch.object(check, "perf_counter", side_effect=[1, 1.008]):
            cuda, wall = check._block(op, stream, start, end, 8)
        self.assertEqual(op.call_count, 8)
        start.record.assert_called_once_with(stream)
        end.record.assert_called_once_with(stream)
        end.synchronize.assert_called_once()
        self.assertAlmostEqual(cuda, .5)
        self.assertAlmostEqual(wall, 1.)

    def test_paired_threshold_uses_median_ratios_and_consistency(self):
        fast = check._pair("ABBA", [(4, 4), (2, 2), (2, 2), (4, 4)])
        slow = check._pair("BAAB", [(40, 40), (10, 10), (10, 10), (40, 40)])
        noise = check._pair("ABBA", [(2, 4), (1, 3.99), (1, 3.99), (2, 4)])
        self.assertEqual(check._summarize([fast] * 4 + [slow] * 2, 1.05)["status"], "accepted")
        self.assertEqual(check._summarize([fast] * 3 + [slow] * 3, 1.05)["status"], "inconsistent_pairs")
        self.assertEqual(check._summarize([noise] * 6, 1.05)["status"], "insufficient_speedup")


class PairedExecutionTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.row = _row()
        self.key = self.row["signature"]
        self.options = []
        self.stats = dict(executions=100, failures=0, errors=[], matches={self.key: {}})
        api = SimpleNamespace(no_grad=torch.no_grad, cuda=MagicMock(), isfinite=torch.isfinite,
                              float16=torch.float16, testing=torch.testing,
                              backends=SimpleNamespace(cudnn=SimpleNamespace(benchmark=False)))
        self.session = SimpleNamespace(records={self.key: self.row}, device="cpu", torch=api,
                                       stats=lambda: self.stats, set_active=self.options.append)
        self.value = torch.zeros(1, 6, 3, 3)

    def run_check(self, *, shift=0., replay=True, fail=False):
        def call():
            if self.options[-1] and replay:
                self.stats["executions"] += 1
                return self.value + shift
            return self.value

        def block(fn, stream, start, end, repeats):
            if fail:
                raise RuntimeError("CUDA launch failure")
            for _ in range(repeats):
                fn()
            return (1., 2.) if self.options[-1] else (2., 4.)

        output = self.row["graph"]["tensors"][-1]
        with (patch.object(check, "_operator", return_value=(call, output, self.value.dtype)),
              patch.object(check, "_block", side_effect=block)):
            return check.check_operator(self.session, self.row, rounds=2, repeats=3)

    def test_balanced_order_and_exact_replay_count(self):
        result = self.run_check()
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["paired_speedup"], 2.)
        self.assertEqual(result["executions"], 20)
        self.assertEqual(result["timed_executions"], 12)
        self.assertEqual([p["order"] for p in result["pairs"]], ["ABBA", "BAAB"])
        self.assertEqual(self.options, [{self.key} if letter == "B" else set() for letter in "BAABBABAAB"] + [None])

    def test_missed_substitution_and_bad_outputs_do_not_pass(self):
        self.assertEqual(self.run_check(replay=False)["status"], "replay_mismatch")
        self.assertEqual(self.run_check(shift=1.)["status"], "quality_failed")
        self.assertEqual(self.run_check(shift=float("inf"))["status"], "nonfinite_output")
        self.assertIsNone(self.options[-1])

    def test_cuda_failure_propagates_after_cleanup(self):
        with self.assertRaisesRegex(RuntimeError, "CUDA launch failure"):
            self.run_check(fail=True)
        self.assertIsNone(self.options[-1])
