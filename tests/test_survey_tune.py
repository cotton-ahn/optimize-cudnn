import argparse
from contextlib import closing, redirect_stderr, redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from optimize_cudnn import survey_tune as survey
from optimize_cudnn.engine_suite import _digest
from optimize_cudnn.replay import _entries


def _baseline(size):
    op = dict(X="x", W="w", Y="y", alpha=1, beta=0, mathPrec="CUDNN_DATA_FLOAT",
              mode="CUDNN_CROSS_CORRELATION", pad=[0, 0], stride=[1, 1], dilation=[1, 1])
    tensors = [dict(name=name, dataType="CUDNN_DATA_HALF", dim=[n, 1, 1, 1], stride=[1] * 4)
               for name, n in (("x", size), ("w", 1), ("y", size))]
    graph = dict(finalizeMode="CONV_FORWARD", nodes=[op], tensors=tensors)
    return dict(signature=_digest(graph), graph=graph, engine={"engineId": 0})


class SurveyTuneTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.base, self.source, self.state, self.out = (root / n for n in ("b.json", "survey.db", "state.db", "o.json"))
        self.stack = dict(driver="580", cudnn_build="9.29", gpu={"name": "one"})
        self.x, self.y = _baseline(3), _baseline(5)
        self.sig, self.other = self.x["signature"], self.y["signature"]
        self.base.write_text(json.dumps(dict(stack=self.stack, plans=[self.x, self.y])))
        with closing(sqlite3.connect(self.source)) as db:
            db.executescript("""
                CREATE TABLE proposals(signature,engine_id,knobs);
                CREATE TABLE domains(signature,build,engine_id,domains,size);
            """)
        self.parser = argparse.ArgumentParser()
        survey.register(self.parser.add_subparsers())
        self.calls = []

    def test_requires_entire_manifest_even_if_overlay_disappeared(self):
        manifest = self.out.with_name("runtimes.json")
        manifest.write_text(json.dumps({"9.20.0.48": {}, "9.29.0.40": {"overlay": "gone"}}))
        with closing(sqlite3.connect(self.source)) as db:
            db.executescript("CREATE TABLE sources(build,kind,status); CREATE TABLE coverage(build,signature,status);")
        self.insert("sources", [("9.20.0.48", "capture", "ok"), ("9.29.0.40", "default", "ok")])
        args = ("--require-runtimes", str(manifest))
        with self.assertRaisesRegex(ValueError, "incomplete cuDNN builds"):
            self.run_local(*args)
        self.insert("sources", [("9.29.0.40", "capture", "ok")])
        self.insert("coverage", [(b, s, "ok") for b in ["9.20.0.48", "9.29.0.40"]
                                 for s in [self.sig, self.other] if (b, s) != ("9.29.0.40", self.other)])
        with self.assertRaisesRegex(ValueError, "missing 1 target"):
            self.run_local(*args)
        self.assertFalse(self.out.exists())
        self.insert("coverage", [("9.29.0.40", self.other, "ok")])
        self.assertEqual(self.run_local(*args)["summary"]["coverage"]["verified_build_graph_pairs"], 4)

    def insert(self, table, values):
        with closing(sqlite3.connect(self.source)) as db, db:
            if table == "domains":
                # Match the survey-index inventory, including unsupported global IDs.
                db.execute("CREATE TABLE IF NOT EXISTS coverage("
                           "build,signature,status,errors,engine_count, PRIMARY KEY(build,signature))")
                for sig, build, engine, domains in values:
                    size = math.prod(1 + (hi - lo) // step for _, lo, hi, step in json.loads(domains))
                    db.execute("INSERT INTO domains VALUES(?,?,?,?,?)", (sig, build, engine, domains, str(size)))
                    available = {e for e, in db.execute("SELECT engine_id FROM domains WHERE build=? AND signature=?",
                                                       (build, sig))}
                    count = max(available) + 1
                    errors = {f"engine_{i}": "CUDNN_STATUS_NOT_SUPPORTED" for i in range(count) if i not in available}
                    db.execute("INSERT OR REPLACE INTO coverage VALUES(?,?,?,?,?)",
                               (build, sig, "ok", json.dumps(errors), count))
                return
            marks = ",".join("?" for _ in values[0])
            db.executemany(f"INSERT INTO {table} VALUES({marks})", values)

    def simulate(self, row, proposals, device, **options):
        self.assertTrue(options["explicit_only"])
        self.assertEqual(options["max_candidates"], len(proposals) + 1)
        self.assertEqual(options["repeats"], 24)
        trials = []
        for engine in [row["engine"], *proposals]:
            index, knobs = survey._config(engine)
            if index:
                self.calls.append((row["signature"], index, knobs))
            trials.append(dict(source="explicit", engine_id=index, knobs=knobs, workspace_bytes=4,
                               median_ms=1 / (1 + index), status="ok"))
        if not proposals:
            return dict(candidates=trials, recipe=None, baseline_ms=1, status="baseline_fastest")
        recipe = dict(max(trials, key=lambda c: c["engine_id"]), signature=row["signature"],
                      stack=self.stack, schema_version=1)
        return dict(candidates=trials, recipe=recipe, baseline_ms=1, status="selected")

    def run_local(self, *options, tune=None):
        args = self.parser.parse_args(["survey-tune", "--database", str(self.source), "--state", str(self.state),
                                       "--baseline", str(self.base), "--output", str(self.out), *options])
        with (redirect_stdout(StringIO()), redirect_stderr(StringIO()),
              patch.object(survey, "tune_graph", side_effect=tune or self.simulate)):
            survey._run_survey(args, self.stack, "1.35")
        return json.loads(self.out.read_text())

    def test_all_history_deduplicated_incremental_and_replay_compatible(self):
        self.insert("proposals", [(self.sig, i, '{"TILE_SIZE":1}') for i in range(1, 132)]
                    + [(self.sig, 1, '{"CUDNN_KNOB_TYPE_TILE_SIZE":1}'), ("unrelated", 2, "{}")])
        result = self.run_local("--chunk-size", "19")
        self.assertEqual(len(self.calls), 131)
        self.assertEqual(result["summary"]["statuses"]["ok"], 133)  # 131 + two baselines
        replay = _entries([self.out], self.stack, 1, 64)
        self.assertEqual(replay[self.sig]["recipe"]["engine_id"], 131)
        self.assertEqual(self.run_local("--min-speedup", "200", tune=AssertionError("retimed"))["results"], [])
        self.insert("proposals", [(self.sig, 132, "{}")])
        result = self.run_local()
        self.assertEqual(len(self.calls), 132)
        self.assertEqual(result["results"][0]["speedup"], 133)

    def test_rank_uses_only_verified_chunk_winners_and_preserves_first_report(self):
        self.insert("proposals", [(self.sig, i, "{}") for i in range(1, 5)] + [(self.other, 5, "{}")])
        # Engines 2 and 4 win their respective chunks. Engine 3 has a faster
        # raw time than engine 2, but was never rebuilt on a second input.
        primary = self.run_local("--chunk-size", "2")
        self.assertEqual(primary["summary"]["verified_recipe_rank"], 1)
        self.assertEqual(_entries([self.out], self.stack, 1, 64)[self.sig]["recipe"]["engine_id"], 4)
        # Treat existing reports from before --rank as rank 1.
        del primary["summary"]["verified_recipe_rank"]
        self.out.write_text(json.dumps(primary))
        with self.assertRaisesRegex(ValueError, "separate --output"):
            self.run_local("--rank", "2")
        self.assertEqual(json.loads(self.out.read_text()), primary)
        self.out = self.out.with_name("second.json")
        second = self.run_local("--rank", "2", tune=AssertionError("retimed"))
        self.assertEqual(second["summary"]["verified_recipe_rank"], 2)
        self.assertEqual(second["summary"]["selected"], 1)
        records = _entries([self.out], self.stack, 1, 64)
        self.assertEqual(set(records), {self.sig})
        self.assertEqual(records[self.sig]["recipe"]["engine_id"], 2)
        with self.assertRaisesRegex(ValueError, "separate --output"):
            self.run_local()
        filtered = self.run_local("--rank", "2", "--min-speedup", "4", tune=AssertionError("retimed"))
        self.assertEqual(filtered["results"], [])

    def test_verified_rank_ties_use_canonical_knobs(self):
        self.insert("proposals", [(self.sig, 1, '{"K":2}'), (self.sig, 1, '{"K":1}')])
        second = self.run_local("--chunk-size", "1", "--rank", "2")
        self.assertEqual(second["results"][0]["recipe"]["knobs"], {"K": 2})
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            self.run_local("--rank", "0")

    def test_cartesian_global_order_resume_dedup_and_target_filter(self):
        self.base.write_text(json.dumps([self.x, self.y]))  # raw native capture
        self.insert("proposals", [(self.sig, 1, '{"K": 2}')])
        self.insert("domains", [(self.sig, "9.29", 1, '[["K",0,6,2]]'),
                                (self.other, "9.29", 2, '[]'), (self.sig, "9.10", 3, '[]')])
        partial = self.run_local("--exhaustive", "--max-chunks", "1", "--chunk-size", "2")
        self.assertEqual(self.calls, [(self.sig, 1, {"K": 2}), (self.other, 2, {})])
        self.assertEqual(partial["summary"]["cartesian"]["visited"], 1)
        self.assertFalse(partial["summary"]["cartesian"]["complete"])
        final = self.run_local("--exhaustive", "--chunk-size", "3")
        self.assertEqual([knobs.get("K") for _, _, knobs in self.calls], [2, None, 0, 4, 6])
        self.assertEqual(final["summary"]["cartesian"]["visited"], 5)
        self.assertTrue(final["summary"]["cartesian"]["complete"])
        self.run_local("--exhaustive", tune=AssertionError("retimed"))

    def test_probe_covers_unlisted_engines_and_reuses_history(self):
        self.base.write_text(json.dumps([self.x]))
        self.insert("proposals", [(self.sig, 1, "{}")])
        self.insert("domains", [(self.sig, "9.29", 1, "[]"), (self.sig, "9.29", 2, '[["K",3,5,1]]')])
        result = self.run_local("--probe-engines")
        self.assertEqual(result["summary"]["probe"], dict(graphs=1, domains=2, new=1))
        self.assertEqual(self.calls, [(self.sig, 1, {}), (self.sig, 2, {"K": 3})])
        self.run_local("--probe-engines", tune=AssertionError("retimed"))
        full = self.run_local("--exhaustive")
        self.assertEqual(full["summary"]["cartesian"]["new"], 2)

    def test_pack_small_groups_whole_domains_by_graph_before_lazy_large_domains(self):
        self.insert("domains", [(self.sig, "9.29", 1, "[]"), (self.sig, "9.29", 2, '[["K",1,2,1]]'),
                                (self.sig, "9.29", 3, '[["K",1,3,1]]'),
                                (self.other, "9.29", 4, "[]"), (self.other, "9.29", 5, "[]"),
                                (self.sig, "9.29", 6, '[["K",1,9,1]]')])
        batches = []

        def record(row, proposals, device, **kw):
            if proposals:
                batches.append((row["signature"], [p["engineId"] for p in proposals]))
            return self.simulate(row, proposals, device, **kw)

        opts = ("--exhaustive", "--pack-small", "--chunk-size", "4")
        result = self.run_local(*opts, "--max-chunks", "4", tune=record)["summary"]["cartesian"]
        self.assertCountEqual(batches[:3], [(self.sig, [1, 2, 2]), (self.sig, [3, 3, 3]), (self.other, [4, 5])])
        self.assertEqual(batches[-1], (self.sig, [6] * 4))
        self.assertEqual((result["chunks"], result["new"], result["visited"], result["total"]), (4, 12, 12, 17))
        self.assertFalse(result["complete"])
        final = self.run_local(*opts)["summary"]["cartesian"]
        self.assertEqual((final["chunks"], final["new"], final["visited"]), (2, 5, 17))
        self.assertTrue(final["complete"])
        self.assertEqual(len(self.calls), 17)

    def test_switch_to_packing_keeps_partial_positions_and_cached_trials(self):
        self.base.write_text(json.dumps([self.x]))
        self.insert("domains", [(self.sig, "9.29", 1, '[["K",1,4,1]]'),
                                (self.sig, "9.29", 2, '[["K",1,5,1]]')])
        self.run_local("--exhaustive", "--chunk-size", "2", "--max-chunks", "1")
        # A new small domain and a history record overlap with the resumed work.
        self.insert("domains", [(self.sig, "9.29", 3, '[]')])
        self.insert("proposals", [(self.sig, 1, '{"K":3}')])
        second = self.run_local("--exhaustive", "--pack-small", "--chunk-size", "4", "--max-chunks", "1")
        cart = second["summary"]["cartesian"]
        self.assertEqual((cart["chunks"], cart["visited"], cart["total"], cart["new"]), (1, 5, 10, 2))
        self.assertEqual([(e, k.get("K")) for _, e, k in self.calls], [(1, 1), (1, 2), (1, 3), (3, None), (1, 4)])
        with closing(sqlite3.connect(self.state)) as db:
            saved = dict(db.execute("SELECT engine_id,position FROM progress"))
        self.assertEqual(saved, {1: "4", 3: "1"})
        final = self.run_local("--exhaustive", "--chunk-size", "2")["summary"]["cartesian"]
        self.assertEqual((final["chunks"], final["new"], final["visited"]), (3, 5, 10))
        self.assertTrue(final["complete"])
        self.run_local("--exhaustive", "--pack-small", tune=AssertionError("retimed"))

    def test_multi_domain_checkpoint_is_atomic_on_insert_failure(self):
        self.base.write_text(json.dumps([self.x]))
        self.insert("domains", [(self.sig, "9.29", 1, "[]"), (self.sig, "9.29", 2, "[]")])
        self.run_local()  # initialize state
        with closing(sqlite3.connect(self.state)) as db, db:
            db.execute("""CREATE TRIGGER fail_second BEFORE INSERT ON progress
                          WHEN NEW.engine_id = 2 BEGIN SELECT RAISE(ABORT, 'failed commit'); END""")
        with self.assertRaisesRegex(sqlite3.IntegrityError, "failed commit"):
            self.run_local("--exhaustive", "--pack-small")
        with closing(sqlite3.connect(self.state)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM progress").fetchone(), (0,))
            self.assertEqual(db.execute("SELECT count(*) FROM timings WHERE source='cartesian'").fetchone(), (0,))

    def test_crash_does_not_advance_position_or_lose_prior_chunks(self):
        self.base.write_text(json.dumps([self.x]))
        self.insert("domains", [(self.sig, "9.29", 1, '[["K",1,4,1]]')])
        opts = ("--exhaustive", "--chunk-size", "2")
        self.run_local(*opts, "--max-chunks", "1")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.run_local(*opts, tune=RuntimeError("interrupted"))
        final = self.run_local(*opts)
        self.assertEqual([k["K"] for _, _, k in self.calls], [1, 2, 3, 4])
        self.assertTrue(final["summary"]["cartesian"]["complete"])

    def test_history_export_precedes_unlimited_cartesian_work(self):
        self.base.write_text(json.dumps([self.x]))
        self.insert("proposals", [(self.sig, 1, "{}")])
        self.insert("domains", [(self.sig, "9.29", 2, "[]")])

        def interrupt(row, proposals, device, **kw):
            if any(p["engineId"] == 2 for p in proposals):
                raise KeyboardInterrupt
            return self.simulate(row, proposals, device, **kw)

        with self.assertRaises(KeyboardInterrupt):
            self.run_local("--exhaustive", tune=interrupt)
        result = json.loads(self.out.read_text())
        self.assertFalse(result["summary"]["cartesian"]["complete"])
        self.assertEqual(result["summary"]["cartesian"]["graphs_with_domains"], 1)
        self.assertEqual(result["results"][0]["recipe"]["engine_id"], 1)

    def test_domain_limit_counts_full_inventory_keeps_history_and_resumes_without_retiming(self):
        self.insert("domains", [(self.sig, "9.29", 1, '[]'), (self.sig, "9.29", 2, '[["K",1,3,1]]'),
                                (self.other, "9.29", 3, '[["K",1,5,1]]')])
        self.insert("proposals", [(self.other, 3, '{"K":4}')])
        opts = ("--exhaustive", "--pack-small", "--chunk-size", "2")
        c = self.run_local(*opts, "--max-domain-size", "3")["summary"]["cartesian"]
        self.assertEqual((c["total"], c["visited"], c["domains"], c["complete_domains"]), (9, 4, 3, 2))
        self.assertEqual((c["scope_total"], c["scope_visited"], c["scope_domains"]), (4, 4, 2))
        self.assertFalse(c["complete"])
        self.assertTrue(c["scope_complete"])
        self.assertEqual(self.calls[0], (self.other, 3, {"K": 4}))
        self.assertEqual(len(self.calls), 5)
        c = self.run_local(*opts, "--max-domain-size", "5", "--max-chunks", "1")["summary"]["cartesian"]
        self.assertEqual((c["visited"], c["scope_visited"], c["new"]), (6, 6, 2))
        self.assertFalse(c["scope_complete"])
        c = self.run_local(*opts, "--max-domain-size", "1", tune=AssertionError("retimed"))["summary"]["cartesian"]
        self.assertEqual((c["visited"], c["scope_visited"]), (6, 1))
        self.assertTrue(c["scope_complete"])
        self.assertFalse(c["complete"])
        c = self.run_local(*opts)["summary"]["cartesian"]
        self.assertEqual((c["total"], c["visited"], c["new"]), (9, 9, 2))
        self.assertTrue(c["complete"])
        self.assertEqual(len(self.calls), 9)

    def test_missing_or_corrupt_domain_inventory_blocks_even_small_sweep(self):
        self.insert("domains", [(self.sig, "9.29", 1, '[]')])
        with self.assertRaisesRegex(ValueError, "Missing or incomplete"):
            self.run_local("--exhaustive")
        self.insert("domains", [(self.other, "9.29", 5, '[["K",1,5,1]]')])
        with closing(sqlite3.connect(self.source)) as db, db:
            db.execute("UPDATE domains SET size='1' WHERE engine_id=5")
        with self.assertRaisesRegex(ValueError, "Invalid knob domain"):
            self.run_local("--exhaustive", "--max-domain-size", "1")
        with closing(sqlite3.connect(self.source)) as db, db:
            db.execute("DELETE FROM domains WHERE engine_id=5")
        with self.assertRaisesRegex(ValueError, "Incomplete engine domains"):
            self.run_local("--exhaustive", "--max-domain-size", "1")
        self.assertFalse(self.calls)

    def test_domain_limit_is_explicit_and_positive(self):
        opts = ["survey-tune", "--database", "a", "--baseline", "b", "--output", "c", "--max-domain-size"]
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            self.parser.parse_args([*opts, "0"])
        with self.assertRaisesRegex(ValueError, "requires --exhaustive"):
            survey._run(self.parser.parse_args([*opts, "50"]))

    def test_failed_replay_never_exported_or_retimed(self):
        self.insert("proposals", [(self.sig, 1, "{}")])

        def invalid(row, proposals, device, **kw):
            result = self.simulate(row, proposals, device, **kw)
            result.update(status="replay_failed", detail="second verification failed", recipe=None)
            return result

        result = self.run_local("--signature", self.sig[:12], tune=invalid)
        self.assertEqual(result["summary"]["statuses"]["replay_failed"], 1)
        self.assertEqual(result["results"], [])
        self.run_local("--signature", self.sig[:12], tune=AssertionError("retimed"))

    def test_huge_domain_and_prefix(self):
        self.insert("domains", [(self.sig, "9.29", 10, '[["X",1,10000000000,1],["Y",1,10000000000,1]]')])
        result = self.run_local("--exhaustive", "--max-chunks", "1", "--chunk-size", "2",
                                "--signature", self.sig[:12])
        self.assertEqual(result["summary"]["graphs"], 1)
        self.assertEqual(result["summary"]["cartesian"]["total"], 10**20)
        with closing(sqlite3.connect(self.state)) as db, db:
            db.execute("UPDATE progress SET position=?", (str(10**20 - 1),))
        self.run_local("--exhaustive", "--signature", self.sig[:12])
        self.assertEqual(self.calls[-1][2], {"X": 10**10, "Y": 10**10})

    def test_capture_integrity_and_mismatched_baseline(self):
        self.base.write_text(json.dumps(dict(stack={}, plans=[self.x])))
        with self.assertRaisesRegex(ValueError, "baseline stack"):
            self.run_local()
        self.base.write_text(json.dumps([dict(self.x, signature="bad")]))
        with self.assertRaisesRegex(ValueError, "signature"):
            self.run_local()
        self.base.write_text(json.dumps([self.x]))
        self.run_local()
        self.base.write_text(json.dumps([dict(self.x, engine={"engineId": 5})]))
        with self.assertRaisesRegex(ValueError, "Baseline"):
            self.run_local()
