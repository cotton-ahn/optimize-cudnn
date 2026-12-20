from importlib.util import find_spec
import json
import math
import unittest

from optimize_cudnn.transfer import rank


def op(sig, **overrides):
    item = dict(signature=sig, baseline={"engineId": 3, "knobChoices": {"CUDNN_KNOB_TYPE_K": 1}},
                direction="CONV_BWD_DATA", engine_id=4, knobs={"K": 2}, workspace_bytes=128,
                tensors={"dX": [32, 32, 8, 8], "W": [24, 32, 3, 3], "dY": [32, 24, 8, 8]},
                calls=1, baseline_ms=1., candidate_ms=.8)
    return dict(item, **overrides)


def source(item, label=.02, run="train-1"):
    return dict(op=item, model="train", run=run, log_speedup=label)


@unittest.skipUnless(find_spec("numpy"), "Install benchmark extras for the CPU predictor")
class TransferTests(unittest.TestCase):
    def test_exact_evidence_is_per_run_and_shrunk_toward_regression(self):
        training = [source(op("a"), .05), source(op("a"), .01, "train-2"), source(op("b"), -.1)]
        first, second = rank(training, [op("b"), op("a", calls=5, baseline_ms=2.)])
        self.assertEqual(first["signature"], "a")
        self.assertEqual(first["exact_sources"], 2)
        self.assertAlmostEqual(first["exact_log_speedup"], .03)
        self.assertAlmostEqual(first["predicted_log_speedup"], (first["regression_log_speedup"] + .06) / 3)
        self.assertEqual(second["exact_sources"], 1)
        self.assertAlmostEqual(second["predicted_log_speedup"], (second["regression_log_speedup"] - .1) / 2)
        # Each of the two runs contributes half of the intercept estimate.
        self.assertAlmostEqual(first["regression_log_speedup"], ((.05 - .1) / 2 + .01) / 2)
        json.dumps([first, second], allow_nan=False)

    def test_near_matches_are_never_exact(self):
        for changed in (dict(engine_id=5), dict(knobs={"K": 3}), dict(workspace_bytes=64),
                        dict(baseline={"engineId": 3}), dict(direction="CONV_FORWARD"),
                        dict(tensors={"X": [32, 64, 8, 8]}), dict(signature="different")):
            with self.subTest(changed=changed):
                target = dict(op("a"), **changed)
                row, = rank([source(op("a"))], [target])
                self.assertEqual(row["exact_sources"], 0)
                self.assertIsNone(row["exact_log_speedup"])
                self.assertAlmostEqual(row["predicted_log_speedup"], .02)

    def test_unseen_operation_prediction_only_uses_pretraining_features(self):
        training = [source(op("fast", candidate_ms=.1), .02), source(op("slow", candidate_ms=.99), -.02)]
        fast, slow = op("new-fast", candidate_ms=.1), op("new-slow", candidate_ms=.99)
        rows = rank(training, [slow, fast])
        self.assertEqual([r["signature"] for r in rows], ["new-fast", "new-slow"])
        self.assertGreater(rows[0]["predicted_log_speedup"], 0)
        self.assertLess(rows[1]["predicted_log_speedup"], 0)
        # Neither target outcomes nor the other candidate's features can influence the prediction.
        fake = dict(fast, step_ms=10000., log_speedup=-42., selected=False, rank=999)
        self.assertEqual(rank(training, [fake]), rows[:1])
        self.assertEqual(rank(training, [fake, slow]), rows)
        extended = rank(training, [slow, fast, op("extra", calls=10000)])
        self.assertEqual([r for r in extended if r["signature"] != "extra"], rows)

    def test_all_negative_still_sorted_with_signature_ties(self):
        rows = rank([source(op("train"), -.1)], [op("b"), op("a")])
        self.assertEqual([r["signature"] for r in rows], ["a", "b"])
        self.assertTrue(all(r["predicted_log_speedup"] < 0 for r in rows))

    def test_invalid_or_duplicate_training_evidence(self):
        target = op("a")
        self.assertEqual(rank([], []), [])
        for bad in ([], [source(target, math.nan)], [source(op("b", calls=0))],
                    [source(op("b", baseline_ms=0.))], [source(op("b", candidate_ms=math.inf))],
                    [source(target), source(target)]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rank(bad, [target])
        with self.assertRaises(ValueError):
            rank([source(target)], [target, target])
