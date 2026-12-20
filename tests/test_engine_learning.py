import json
import math
from pathlib import Path
import tempfile
import unittest
from importlib.util import find_spec

from examples import export_engine_learning as export
from examples.evaluate_transfer import evaluate, features


class EngineLearningTests(unittest.TestCase):
    def save(self, name, data):
        (self.root / name).write_text(json.dumps(data))

    def trace(self, *events):
        (self.root / "tree.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.request = dict(strategy="forest", search=dict(steps=5, warmup=1, forest=dict(seed=12)),
                            workload=dict(model="demo", shape=[8, 8], batch_size=2, precision="fp16", seed=9))
        self.save("request.json", self.request)
        self.save("operations.json", dict(operations=[
            dict(signature=sig, baseline=dict(engineId=2), direction="CONV_FORWARD", engine_id=10,
                 knobs=dict(K=i), candidate_ms=1, baseline_ms=2)
            for i, sig in enumerate(("a", "b"))]))
        self.save("screened.json", dict(stage="tree", stack=dict(cudnn=92900), summary=dict(selected=[1]),
                                        results=[dict(signature="b")]))
        self.control = dict(active=[], blocks_ms=[11, 9])
        self.single = dict(active=[1], blocks_ms=[8, 8])
        self.double = dict(active=[0, 1], blocks_ms=[4, 4])
        self.trace(dict(stage="branch", root="all", operation=0, orders=[[0, 1]],
                        nodes=[self.double, self.single]))

    def test_branch_conditions_on_other_swaps_without_timing_leakage(self):
        row, = export.rows(self.root)
        self.assertEqual(row["model_group"], "demo")
        self.assertEqual(row["source"]["root"], "all")
        self.assertEqual(row["source"]["fixed"], [1])
        self.assertEqual(row["source"]["search_seed"], 12)
        self.assertEqual(row["source"]["seed"], 9)
        self.assertEqual(row["features"]["other_swaps"], {"CONV_FORWARD": 1})
        change, = row["features"]["added"]
        self.assertEqual(change["signature"], "a")
        self.assertNotIn("candidate_ms", change)
        self.assertEqual(row["timings"]["off"], [8, 8])
        self.assertAlmostEqual(row["target"]["log_speedup"], math.log(2))

    def test_finalist_training_copy_does_not_duplicate_the_search(self):
        self.request["finalist_source"] = "previous"
        self.save("request.json", self.request)
        self.assertEqual(list(export.rows(self.root)), [])

    @unittest.skipUnless(find_spec("numpy"), "Transfer example needs numpy")
    def test_held_out_models_and_features_exclude_target_and_identifier(self):
        self.trace(dict(stage="sparse", swaps=1, orders=[[0, 1]], nodes=[self.control, self.single]))
        first, = export.rows(self.root)
        for op in first["features"]["added"]:
            op["tensors"] = {"X": [4, 8, 6, 6]}
        change = first["features"]["added"]
        self.assertEqual(features(change), features([dict(change[0], candidate_ms=42, signature="different")]))
        second = dict(first, model_group="unseen", source=dict(first["source"], run="new"),
                      target=dict(log_speedup=-.001))
        with self.assertRaisesRegex(ValueError, "two distinct models"):
            evaluate([first])
        scores = evaluate([first, second])
        self.assertEqual({r["held_out"] for r in scores}, {"unseen", "demo"})
        self.assertTrue(all(r["train"] == r["test"] == 1 and r["correlation"] is None for r in scores))
        with self.assertRaisesRegex(ValueError, "matching stacks"):
            evaluate([first, dict(second, features=dict(second["features"], stack={}))])

    def test_sparse_and_final_combinations_are_one_contrast_each(self):
        self.request["strategy"] = "sparse"
        self.save("request.json", self.request)
        self.trace(dict(stage="sparse", swaps=2, orders=[[1, 0]], nodes=[self.double, self.control]),
                   dict(stage="final", orders=[[1, 0]], nodes=[self.control, self.single]))
        path = self.root / "export" / "train.jsonl"
        export.main([str(self.root), "--output", str(path)])
        first, second = map(json.loads, path.read_text().splitlines())
        self.assertEqual(first["source"]["added"], [0, 1])
        self.assertEqual(first["target"]["comparisons"], 1)
        self.assertAlmostEqual(first["target"]["log_speedup"], math.log(20 / 8))
        self.assertEqual(second["source"]["stage"], "final")
        self.assertEqual(second["source"]["line"], 2)
        with self.assertRaises(FileExistsError):
            export.main([str(self.root), "--output", str(path)])

    def test_ablation_and_training_are_distinct_keep_slow_or_inaccurate_runs(self):
        self.request["strategy"] = "tree"
        del self.request["search"]["forest"]
        self.save("request.json", self.request)
        audit = dict(stage="ablation", seed=13, steps=3, warmup=1, pairs=1, results=[
            dict(operation=1, signature="b", in_challenger=True, on_ms=[21, 19], off_ms=[10, 10])])
        self.save("ablation-13.json", audit)
        pair = dict(seed=17, first_arm="candidate", reasons=["test_quality"], failures=0, executions=42,
                    baseline_epochs=[5, 1, 1], candidate_epochs=[2, 2, 2], metric="accuracy",
                    baseline_metric=0.8, candidate_metric=0.6)
        self.save("pairs.json", [pair, dict(pair, reasons=["incomplete_replay"])])
        _, check, training = export.rows(self.root)
        self.assertEqual(check["source"]["fixed"], [])
        self.assertFalse(check["target"]["faster"])
        self.assertEqual(training["scope"], "training")
        self.assertAlmostEqual(training["target"]["log_speedup"], math.log(7 / 6))
        self.assertEqual(training["target"]["reasons"], ["test_quality"])
        self.assertEqual(training["source"]["added"], [1])
        audit["results"][0]["signature"] = "a"
        self.save("ablation-13.json", audit)
        with self.assertRaisesRegex(ValueError, "Ablation"):
            list(export.rows(self.root))

    def test_reject_unpaired_nonfinite_or_wrong_control_and_remove_partial_output(self):
        for bad in ([3], [3, 0], [3, float("nan")], [3, 4, 3, 4]):
            with self.assertRaises(ValueError):
                export._contrast([3, 3], bad)
        self.trace(dict(stage="sparse", orders=[[1, 0]], nodes=[self.control, self.single]),
                   dict(stage="sparse", orders=[[1, 0]], nodes=[self.single, self.double]))
        output = self.root / "train.jsonl"
        with self.assertRaisesRegex(ValueError, "missing default"):
            export.main([str(self.root), "--output", str(output)])
        self.assertFalse(output.exists())
