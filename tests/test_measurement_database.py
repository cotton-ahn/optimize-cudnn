from contextlib import closing
import json
import math
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from examples.measurement_database import ingest, single_switches


class MeasurementDatabaseTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "measurements.db"
        self.stack = {"gpu": {"name": "test"}, "cudnn": 92900}

    def make(self, name, model="tiny", size=32, *, finalist=False):
        folder = self.root / name
        folder.mkdir()
        request = dict(strategy="sparse", workload=dict(model=model, shape=[size, size], batch_size=16,
                       precision="fp16", seed=42), search=dict(warmup=1, steps=2), output_dir=str(folder))
        if finalist:
            request["finalist_source"] = "original"
        ops = [dict(signature=s, direction="CONV_FORWARD", engine_id=i, knobs={},
                    baseline=dict(engineId=3), tensors=dict(X=[16, 64, size, size]),
                    workspace_bytes=12, baseline_ms=2, candidate_ms=1) for i, s in enumerate("ab")]
        ops[1]["calls"] = 4
        screened = dict(stage="tree", stack=self.stack, summary=dict(selected=[0]), results=[dict(signature="a")])
        for key, value in [("request", request), ("operations", dict(operations=ops, stack=self.stack)),
                           ("screened", screened)]:
            (folder / f"{key}.json").write_text(json.dumps(value))
        default = dict(active=[], blocks_ms=[10, 10])
        a, b = dict(active=[0], blocks_ms=[5, 5]), dict(active=[1], blocks_ms=[20, 20])
        ab = dict(active=[0, 1], blocks_ms=[4, 4])
        records = [
            dict(stage="sparse", swaps=1, orders=[[2, 1, 0]], nodes=[default, a, b]),
            dict(stage="sparse", swaps=2, orders=[[1, 0]], nodes=[default, ab]),
            dict(stage="final", orders=[[1, 0]], nodes=[default, a]),
        ]
        (folder / "tree.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        return folder

    def test_exact_copy_and_reimport_are_idempotent_and_raw_timings_preserved(self):
        run = self.make("a")
        copy = shutil.copytree(run, self.root / "copy")
        self.assertEqual(ingest(self.db, [run, copy]), dict(runs=1, added=4, comparisons=4,
                         stages={"sparse": 3, "final": 1}))
        self.assertEqual(ingest(self.db, [copy])["added"], 0)
        with closing(sqlite3.connect(self.db)) as db:
            raw, = db.execute("SELECT timings FROM comparisons WHERE stage='sparse' AND operation=0").fetchone()
            self.assertEqual(json.loads(raw)["on"], [5, 5])
        a, b = single_switches(self.db, self.stack)
        self.assertEqual((a["op"]["calls"], b["op"]["calls"]), (1, 4))
        self.assertEqual((a["op"]["candidate_ms"], a["op"]["baseline_ms"]), (1, 2))
        self.assertAlmostEqual(a["log_speedup"], math.log(2))
        self.assertAlmostEqual(b["log_speedup"], -math.log(2))

    def test_holdout_and_runtime_filters_kept_across_multiple_shapes(self):
        ingest(self.db, [self.make("s"), self.make("m", size=64), self.make("t", "test")])
        self.assertEqual(list(single_switches(self.db, dict(self.stack, cudnn=92601))), [])
        records = list(single_switches(self.db, self.stack, exclude_models=["test"]))
        self.assertEqual(len(records), 4)
        self.assertEqual({r["model"] for r in records}, {"tiny"})
        self.assertEqual({r["shape"][0] for r in records}, {32, 64})
        self.assertEqual(len({r["run"] for r in records}), 2)

    def test_finalist_copy_does_not_duplicate_search_or_overwrite_training(self):
        source, trained = self.make("original"), self.make("finalist", finalist=True)
        pair = dict(reasons=[], failures=0, executions=6, first_arm="baseline", seed=12,
                    baseline_epochs=[4, 3, 3], candidate_epochs=[3, 2, 2], metric="accuracy",
                    baseline_metric=.5, candidate_metric=.6)
        trials = trained / "pairs.json"
        trials.write_text(json.dumps([pair]))
        counts = ingest(self.db, [source, trained])
        self.assertEqual(counts["stages"], {"sparse": 3, "final": 1, "training": 1})
        trials.write_text(json.dumps([pair, dict(pair, seed=13)]))
        self.assertEqual(ingest(self.db, [trained])["added"], 1)
        trials.write_text(json.dumps([dict(pair, candidate_metric=.4)]))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            ingest(self.db, [trained])
        self.assertEqual(len(list(single_switches(self.db, self.stack))), 2)

    def test_malformed_input_rolls_back_entire_import(self):
        ingest(self.db, [self.make("good")])
        bad = self.make("bad", "bad")
        path = bad / "tree.jsonl"
        path.write_text(path.read_text().replace('"swaps": 2', '"swaps": 1'))
        with self.assertRaisesRegex(ValueError, "swap count"):
            ingest(self.db, [self.make("new", size=64), bad])
        self.assertEqual(len(list(single_switches(self.db, self.stack))), 2)

    def test_unrelated_database_is_untouched(self):
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("CREATE TABLE timings (result REAL)")
        with self.assertRaisesRegex(ValueError, "separate"):
            ingest(self.db, [self.make("a")])
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT name FROM sqlite_master").fetchall(), [("timings",)])
