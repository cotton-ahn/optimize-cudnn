from contextlib import closing, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from examples import check_timing_coverage as coverage
from optimize_cudnn.engine_suite import _digest
from optimize_cudnn.frontend import TIMING_METHOD
from optimize_cudnn.survey_db import _SCHEMA
from optimize_cudnn.survey_tune import _initialize, _json


class TimingCoverageTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.paths = {name: self.root / name for name in ("database", "state", "winners", "baseline", "runtimes")}
        self.extra, self.ref = "9.28.1.4", "9.29.0.40"
        builds = [self.extra, self.ref, "9.10.2.21"]
        self.save("runtimes", dict.fromkeys(builds, {}))
        graph = {"nodes": [{"X": "1"}]}
        self.sig = _digest(graph)
        baseline = dict(engineId=0, knobChoices={})
        self.plan = dict(signature=self.sig, graph=graph, engine=baseline, calls=2)
        stack = dict(cudnn_build=self.ref, gpu="A")
        self.save("baseline", dict(stack=stack, plans=[self.plan]))
        identity = dict(schema_version=1, stack=stack, frontend="1.35.1", repeats=24, timing_method=TIMING_METHOD,
                        workspace_mib=1024, max_vram_fraction=.85)
        recipe = dict(engine_id=1, knobs=dict(K=2), workspace_bytes=16, median_ms=.5,
                      stack=stack, signature=self.sig, frontend="1.35.1")
        row = dict(signature=self.sig, graph=graph, baseline=baseline, recipe=recipe,
                   status="selected", baseline_ms=1., speedup=2., calls=2)
        self.export = dict(identity, summary=dict(graphs=1, selected=1), results=[row])
        self.save("winners", self.export)
        with closing(sqlite3.connect(self.paths["database"])) as db, db:
            db.executescript(_SCHEMA)
            db.execute("INSERT INTO operations VALUES (?,?)", (self.sig, _json(graph)))
            for build in builds:
                db.execute("INSERT INTO sources VALUES (?,'capture','d',?,'1.35.1','ok')",
                           (build, _json(dict(cudnn_build=build))))
                db.execute("INSERT INTO coverage VALUES (?,?,'ok','{}',5)", (build, self.sig))
            db.executemany("INSERT INTO proposals VALUES (?,?,?,?,?,?)", [
                (self.ref, self.sig, "A", 1, 0, "{}"),
                (self.ref, self.sig, "B", 1, 2, "{}"),
                (self.extra, self.sig, "A", 1, 1, _json({"CUDNN_KNOB_TYPE_K": 2})),
                (self.extra, self.sig, "B", 1, 1, _json({"K": 2})),
                (self.extra, self.sig, "FALLBACK", 1, 2, "{}")])
        with closing(sqlite3.connect(self.paths["state"])) as db, db:
            graph_id = _initialize(db, _json(identity), {self.sig: self.plan})[self.sig]
            db.executemany("INSERT INTO timings VALUES(?,?,?,?,?,?,?,?,?,?)", [
                (graph_id, 0, "{}", "baseline", "ok", 1., 1., 0, None, None),
                (graph_id, 1, _json(dict(K=2)), "probe", "ok", .5, 1., 16, None, _json(recipe)),
                (graph_id, 2, "{}", "history", "unsupported", None, 1., 0, "failed", None),
                (graph_id, 3, "{}", "cartesian", "ok", .3, 1., 8, None, None)])

    def save(self, name, data):
        self.paths[name].write_text(json.dumps(data))

    def edit(self, name, sql, params=()):
        with closing(sqlite3.connect(self.paths[name])) as db, db:
            db.execute(sql, params)

    def check(self):
        return coverage.check(**self.paths)

    def test_normalized_distinct_keys_and_failed_attempts(self):
        result = self.check()
        self.assertTrue(result["complete"])
        self.assertEqual(result["attempted"], 3)
        self.assertEqual(result["statuses"], {"ok": 2, "unsupported": 1})
        self.assertEqual(result["winner_origins"], dict(reference_pair=0, beyond_pair=1, no_heuristic=0))
        winner, = result["winners"]
        self.assertEqual(winner["source"], "probe")
        self.assertEqual(winner["builds"], [self.extra])
        self.assertEqual([r["mode"] for r in winner["provenance"]], ["A", "B"])

    def test_provenance_uses_builds_and_modes_independent_of_measurement_source(self):
        self.edit("database", "INSERT INTO proposals VALUES(?,?,'A',2,1,?)",
                  (self.ref, self.sig, _json(dict(K=2))))
        self.assertEqual(self.check()["winner_origins"]["reference_pair"], 1)
        self.edit("database", "UPDATE proposals SET mode='default',rank=2 WHERE mode='B' AND engine_id=1")
        self.edit("database", "DELETE FROM proposals WHERE engine_id=1 AND mode='A'")
        result = self.check()
        self.assertTrue(result["complete"])
        self.assertEqual(result["winner_origins"]["no_heuristic"], 1)

    def test_missing_key_cannot_be_masked_by_extra_cartesian_attempt_or_other_target(self):
        self.edit("state", "UPDATE timings SET graph=22 WHERE engine_id=2")
        result = self.check()
        self.assertFalse(result["complete"])
        self.assertEqual(result["distinct_proposals"], 3)
        self.assertEqual(result["attempted"], 2)
        missing, = result["missing_attempts"]
        self.assertEqual(missing["builds"], [self.extra, self.ref])
        self.assertEqual(missing["engine_id"], 2)

    def test_missing_build_and_partial_graph_fail_cli_with_diagnostic_file(self):
        args = [v for k, p in self.paths.items() for v in ("--" + k, str(p))]
        dest = self.root / "result.json"
        args += ["--output", str(dest)]
        with redirect_stdout(StringIO()):
            self.assertEqual(coverage.main(args), 0)
            self.edit("database", "DELETE FROM sources WHERE build=?", (self.extra,))
            self.edit("database", "UPDATE coverage SET status='partial' WHERE build=?", (self.ref,))
            self.assertEqual(coverage.main(args), 1)
        result = json.loads(dest.read_text())
        self.assertEqual(result["covered_builds"], 1)
        self.assertEqual(result["missing_builds"], [self.extra])
        self.assertEqual(result["coverage_gaps"], [dict(signature=self.sig, build=self.ref, status="partial")])

    def test_export_must_match_timing_recipe_and_stack(self):
        self.export["results"][0]["recipe"]["workspace_bytes"] = 9
        self.save("winners", self.export)
        self.assertFalse(self.check()["complete"])
        self.export["repeats"] = 12
        self.save("winners", self.export)
        with self.assertRaisesRegex(ValueError, "target"):
            self.check()
        self.save("baseline", dict(stack=dict(gpu="other"), plans=[self.plan]))
        with self.assertRaisesRegex(ValueError, "stack"):
            self.check()

    def test_timing_alone_does_not_prove_replay_verification(self):
        self.edit("state", "UPDATE timings SET recipe=NULL WHERE engine_id=1")
        report = self.check()
        self.assertFalse(report["complete"])
        self.assertEqual(report["attempted"], 3)
        self.assertFalse(report["winners"][0]["verified"])
