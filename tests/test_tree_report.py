import csv
import json
from pathlib import Path
import tempfile
import unittest

from examples import tree_report


def graph():
    op = dict(X="x", W="w", Y="y", alpha=1, beta=0, mathPrec="CUDNN_DATA_FLOAT",
              mode="CUDNN_CROSS_CORRELATION", pad=[0, 0], stride=[1, 1], dilation=[1, 1])
    tensors = [dict(name=name, dataType="CUDNN_DATA_HALF", dim=[n, 1, 1, 1], stride=[1] * 4)
               for name, n in (("x", 4), ("w", 1), ("y", 4))]
    return dict(finalizeMode="CONV_FORWARD", nodes=[op], tensors=tensors)


class TreeReportTests(unittest.TestCase):
    def save(self, name, data):
        (self.root / name).write_text(json.dumps(data))

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        config = dict(model="tiny", shape=[1, 1], batch_size=4, precision="fp16")
        self.save("request.json", dict(strategy="tree", workload=config))
        common = dict(baseline=dict(engineId=10, knobChoices={"CUDNN_KNOB_TYPE_K": 1}),
                      direction="CONV_FORWARD", engine_id=20, knobs={"K": 2})
        self.save("operations.json", dict(operations=[
            dict(common, signature="b"), dict(common, signature="a", tensors={"X": [4, 3, 2, 2]})]))
        self.save("screened.json", dict(stage="tree", summary=dict(selected=[0]),
                                        results=[dict(signature="b", graph=graph())]))
        with (self.root / "tree.jsonl").open("w") as stream:
            for i, cost in enumerate([7.5, 12]):
                event = dict(stage="branch", operation=i, nodes=[
                    dict(active=[], step_ms=10), dict(active=[i], step_ms=cost)])
                stream.write(json.dumps(event) + "\n")
            stream.write(json.dumps(dict(stage="final")) + "\n")

    def test_finalist_report_joins_provenance_and_independent_times_by_active_set(self):
        race = dict(stage="final", ranked=[[], [0]], nodes=[dict(active=[], step_ms=4), dict(active=[0], step_ms=5)])
        (self.root / "tree.jsonl").write_text(json.dumps(race) + "\n")
        summary = dict(roots=[dict(name="all", root="all", kept=[[0]])], sparse=[dict(swaps=1, kept=[[0]])])
        self.save("screened.json", dict(stack={}, summary=summary))
        ops = json.loads((self.root / "operations.json").read_text())["operations"]
        rerank = dict(stage="rerank", stack={}, operations=ops, previous_ranked=race["ranked"], ranked=[[0], []],
                      nodes=[dict(active=[], step_ms=10), dict(active=[0], step_ms=7.5)])
        self.save("second.json", rerank)
        base, changed = tree_report.finalists(self.root, self.root / "second.json")
        self.assertEqual(base["training_rank"], "")
        self.assertEqual(changed["origins"], "beam/all|sparse/1")
        self.assertEqual(changed["training_rank"], 1)
        self.assertEqual(changed["time_change_pct"], 25)
        self.assertEqual(changed["recheck_change_pct"], -25)
        self.save("second.json", dict(rerank, operations=[]))
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            list(tree_report.finalists(self.root, self.root / "second.json"))

    def test_search_only_preserves_order_and_missing_evidence(self):
        output = self.root / "export" / "report.csv"
        tree_report.main([str(self.root), "--output", str(output)])
        with output.open(newline="") as stream:
            first, second = csv.DictReader(stream)
        self.assertEqual((first["signature"], second["signature"]), ("b", "a"))
        self.assertEqual((first["in_challenger"], second["in_challenger"]), ("yes", "no"))
        self.assertEqual(first["approved"], "unvalidated")
        self.assertEqual((first["inferred_modules"], second["ablation_pairs"]), ("", ""))
        self.assertEqual(json.loads(first["default_knobs"]), {"K": 1})
        self.assertEqual(json.loads(first["tensors"])["X"], [4, 1, 1, 1])
        self.assertEqual(json.loads(second["tensors"])["X"], [4, 3, 2, 2])
        self.assertEqual(float(first["context_median_change_pct"]), -25)
        self.assertEqual((first["context_wins"], first["context_contrasts"]), ("1", "1"))

    def test_inferred_labels_require_unambiguous_sites_and_matching_call_counts(self):
        layer = dict(type="Conv2d", input_signatures=[[dict(shape=[4, 1, 1, 1])]],
                     parameters={"weight": [1, 1, 1, 1]}, calls=1,
                     settings=dict(stride=[1, 1], dilation=[1, 1], padding=[0, 0], groups=1))
        plan = dict(signature="b", calls=2, graph=graph())
        profile = dict(execution_plans=[plan], layers={"z": layer, "a": layer})
        self.save("1-baseline.json", {"profile": profile})
        self.assertEqual(next(tree_report.rows(self.root))["inferred_modules"], "a|z")
        plan["calls"] = 1
        self.assertEqual(tree_report._inferred_modules(profile), {})
        plan["calls"] = 2
        profile["execution_plans"].append(dict(plan, signature="ambiguous"))
        self.assertEqual(tree_report._inferred_modules(profile), {})

    def test_ablation_and_whole_model_approval_are_separate(self):
        check = dict(operation=0, signature="b", in_challenger=True, faster=0,
                     time_changes_pct=[1, 3], median_time_change_pct=2)
        self.save("ablation.json", dict(results=[check]))
        self.save("validated.json", dict(summary=dict(status="keep_default"), results=[]))
        row = next(tree_report.rows(self.root))
        self.assertEqual((row["in_challenger"], row["approved"]), ("yes", "no"))
        self.assertEqual((row["ablation_median_change_pct"], row["ablation_wins"], row["ablation_pairs"]),
                         (2, 0, 2))
        self.save("validated.json", dict(summary=dict(status="accepted"), results=[dict(signature="b")]))
        self.assertEqual([r["approved"] for r in tree_report.rows(self.root)], ["yes", "no"])
        self.save("ablation.json", dict(results=[dict(check, in_challenger=False)]))
        with self.assertRaisesRegex(ValueError, "Ablation"):
            list(tree_report.rows(self.root))

    def test_transposed_convolution_uses_the_output_side_of_the_graph(self):
        layer = dict(type="ConvTranspose2d", input_signatures=[[dict(shape=[4, 2, 1, 1])]],
                     parameters={"weight": [2, 1, 1, 1]}, calls=1,
                     settings=dict(stride=[1, 1], dilation=[1, 1], padding=[0, 0], groups=1))
        operation = graph()
        operation["tensors"][1]["dim"][0] = 2
        operation["tensors"][2].update(dim=[4, 2, 1, 1], stride=[2, 1, 1, 1])
        plan = dict(signature="t", graph=operation, calls=1)
        profile = dict(execution_plans=[plan], layers={"up": layer})
        self.assertEqual(tree_report._inferred_modules(profile), {"t": "up"})
