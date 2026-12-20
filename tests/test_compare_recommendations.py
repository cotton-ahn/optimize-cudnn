import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from examples import compare_recommendations as compare
from optimize_cudnn.engine_search import operation_descriptor
from optimize_cudnn.engine_validation import _operation_record


class RecommendationTests(unittest.TestCase):
    def test_controls_and_learned_subsets_use_the_same_operation_numbers(self):
        ops = [dict(signature=str(i), direction="F" if i < 3 else "G") for i in range(6)]
        order = [4, 3, 2, 1, 5, 0]
        scores = [dict(signature=str(i), predicted_log_speedup=1-j) for j, i in enumerate(order)]
        combos = compare.proposals(ops, scores)
        self.assertEqual(combos["default"], [])
        self.assertEqual(combos["all"], list(range(6)))
        self.assertEqual(combos["operator/25pct"], [0, 1])
        self.assertEqual(combos["predicted/25pct"], [3, 4])
        self.assertEqual(combos["predicted/positive"], [4])
        self.assertEqual(combos["F"], [0, 1, 2])
        with self.assertRaises(ValueError):
            compare.proposals(ops, scores[1:])
        with self.assertRaises(ValueError):
            compare.proposals([])

    def test_cross_model_reuse_requires_same_baseline_and_uses_target_calls(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(baseline=root / "base.json", candidates=root / "candidates.json",
                                   output_dir=root / "out", database=root / "measurements",
                                   exclude_model=["also_held_out"], data_dir=root, cache_dir=None,
                                   workers=0, seed=7, trials=4, steps=8, warmup=2, pairs=5, workspace_mib=100)
            config = dict(model="new", precision="fp16", shape=[32, 32], batch_size=64, policy="default",
                          max_vram_fraction=.85, model_fingerprint="new-architecture", dataset="example")
            args.baseline.write_text(json.dumps(dict(config=config, stack={"device": "same"})))
            args.candidates.write_text(json.dumps(dict(timing_method=compare.TIMING_METHOD)))
            plan = dict(signature="x", calls=8, engine={"engineId": 1})
            row = dict(signature="x", baseline=plan["engine"], baseline_ms=1, calls=4,
                       recipe=dict(median_ms=.5, engine_id=3, knobs={}, workspace_bytes=16),
                       graph=dict(finalizeMode="CONV_FORWARD", nodes=[{"X": "1"}],
                                  tensors=[dict(name="1", dim=[64, 1, 32, 32], stride=[1024, 1024, 32, 1])]))
            source = dict(model="old", run="1", precision="fp16", op=operation_descriptor(row), log_speedup=.1)
            bad = dict(row, signature="bad", baseline={"engineId": 99})
            with (patch.object(compare, "_capture", return_value=[plan, dict(plan, signature="bad")]),
                  patch.object(compare, "_entries", return_value={"x": row, "bad": bad}),
                  patch.object(compare, "single_switches", return_value=[source, dict(source, precision="fp32")]) as db,
                  patch.object(compare, "rank", return_value=[dict(signature="x", predicted_log_speedup=.1)]) as rank):
                cfg, settings, manifest, _ = compare.prepare(args)
                db.assert_called_once_with(args.database, {"device": "same"}, ["also_held_out", "new"])
                self.assertEqual(cfg.model, "new")
                self.assertEqual(settings["workload"]["epochs"], 3)
                self.assertEqual(manifest["operations"][0]["calls"], 8)
                exported = _operation_record({"x": row}, manifest["operations"][0])
                self.assertEqual(exported["calls"], 8)
                self.assertEqual(row["calls"], 4)
                self.assertEqual(manifest["omitted"], ["bad"])
                self.assertEqual(manifest["source_models"], {"old": 1})
                self.assertEqual(rank.call_args.args[0], [source])
                self.assertEqual(manifest["combinations"]["predicted/25pct"], [0])
                db.return_value = []
                with self.assertRaisesRegex(ValueError, "No eligible"):
                    compare.prepare(args)
