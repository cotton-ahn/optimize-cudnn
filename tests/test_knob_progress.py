from contextlib import closing, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from examples import knob_progress
from optimize_cudnn.engine_suite import _digest
from optimize_cudnn.survey_db import _SCHEMA
from optimize_cudnn.survey_tune import _axes, _initialize, _json, _point


class KnobProgressTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.index, self.base = root / "survey.db", root / "base.json"
        self.state, self.other = root / "first.db", root / "other.db"
        self.build = "9.29.0.40"
        stack = dict(cudnn_build=self.build)
        self.identity = dict(stack=stack, repeats=24)
        graph = {"nodes": [{"X": "tensor"}]}
        self.sig = _digest(graph)
        plan = dict(signature=self.sig, graph=graph, engine={"engineId": 0})
        self.base.write_text(json.dumps(dict(stack=stack, plans=[plan])))
        knobs = [["A", 1, 3, 2], ["B", 3, 5, 1]]
        self.axes = _axes(knobs)
        with closing(sqlite3.connect(self.index)) as db, db:
            db.executescript(_SCHEMA)
            db.execute("INSERT INTO operations VALUES (?,?)", (self.sig, _json(graph)))
            db.execute("INSERT INTO coverage VALUES (?,?,'ok','{}',2)", (self.build, self.sig))
            db.executemany("INSERT INTO domains VALUES (?,?,?,?,?)",
                           [(self.build, self.sig, 0, "[]", "1"), (self.build, self.sig, 1, _json(knobs), "6")])
        with closing(sqlite3.connect(self.state)) as db, db:
            _initialize(db, _json(self.identity), {self.sig: plan})
            db.executemany("INSERT INTO progress VALUES (1,?,?,?,?)",
                           [(0, "[]", "1", "1"), (1, _json(self.axes), "6", "2")])
            db.executemany("INSERT INTO timings(graph,engine_id,knobs,status,median_ms) VALUES (1,?,?,?,?)",
                           [(0, "{}", "ok", 1.), (1, _json(_point(self.axes, 0)), "unsupported", None),
                            (1, _json(_point(self.axes, 1)), "ok", 1.), (1, '{"A":2,"B":3}', "ok", .75),
                            (1, _json(_point(self.axes, 5)), "ok", .5), (2, "{}", "ok", .25)])
        shutil.copyfile(self.state, self.other)

    def test_deduplicate_independent_states_and_verify_coverage(self):
        with closing(sqlite3.connect(self.other)) as db, db:
            db.execute("UPDATE timings SET status='ok',median_ms=1 WHERE status='unsupported'")
            db.execute("UPDATE progress SET position='1' WHERE engine_id=1")
        r = knob_progress.check(self.index, self.build, [self.state, self.other, self.state],
                                [self.base, self.base], max_domain_size=1)
        self.assertEqual((r["total"], r["visited"], r["domains"], r["complete_domains"]), (7, 3, 2, 1))
        self.assertEqual((r["timing_rows"], r["rows_outside_domains"], r["duplicate_rows"]), (12, 4, 4))
        self.assertEqual((r["attempted"], r["measured"], r["states"]), (4, 4, 2))
        self.assertEqual(r["statuses"], {"ok": 3, "ok|unsupported": 1})
        self.assertTrue(r["scope_complete"])
        self.assertFalse(r["complete"])
        self.assertEqual(r["scope_visited"], 1)
        self.assertEqual(r["by_domain_size"][1]["visited"], 2)

    def test_missing_trial_in_one_prefix_cannot_be_hidden_by_later_or_duplicate_trials(self):
        with closing(sqlite3.connect(self.state)) as db, db:
            db.execute("DELETE FROM timings WHERE status='unsupported'")
        with self.assertRaisesRegex(ValueError, "missing trial"):
            knob_progress.check(self.index, self.build, [self.other, self.state])

    def test_pending_trial_and_nonpositive_time_are_not_attempts(self):
        for status, ms, error in [("pending", None, "outcome"), ("ok", 0., "measured time")]:
            with closing(sqlite3.connect(self.state)) as db, db:
                db.execute("UPDATE timings SET status=?,median_ms=? WHERE engine_id=0", (status, ms))
            with self.assertRaisesRegex(ValueError, error):
                knob_progress.check(self.index, self.build, [self.state])

    def test_refuse_different_target_or_changed_baseline(self):
        with closing(sqlite3.connect(self.other)) as db, db:
            db.execute("UPDATE targets SET identity=?", (_json(dict(self.identity, repeats=48)),))
        with self.assertRaisesRegex(ValueError, "different runtime or timing"):
            knob_progress.check(self.index, self.build, [self.state, self.other])
        with closing(sqlite3.connect(self.state)) as db, db:
            db.execute("UPDATE graphs SET baseline='[5,{}]'")
        with self.assertRaisesRegex(ValueError, "Conflicting baseline"):
            knob_progress.check(self.index, self.build, [self.state], [self.base])

    def test_unstarted_large_domains_keep_exact_integer_totals(self):
        huge = [["X", 1, 10**10, 1], ["Y", 1, 10**10, 1]]
        with closing(sqlite3.connect(self.index)) as db, db:
            db.execute("UPDATE domains SET domains=?,size=? WHERE engine_id=1", (_json(huge), str(10**20)))
        r = knob_progress.check(self.index, self.build, max_domain_size=1)
        self.assertEqual((r["total"], r["scope_total"], r["visited"]), (1 + 10**20, 1, 0))
        self.assertFalse(r["scope_complete"])
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            knob_progress.check(self.index, self.build, [self.state])

    def test_cli_explicit_scope_exit_code_and_durable_record(self):
        output = self.base.with_name("audit.json")
        args = ["--database", str(self.index), "--build", self.build, "--state", str(self.state),
                "--require-scope-complete", "--output", str(output)]
        with redirect_stdout(StringIO()):
            self.assertEqual(knob_progress.main(args), 1)
            self.assertEqual(knob_progress.main([*args, "--max-domain-size", "1"]), 0)
        result = json.loads(output.read_text())
        self.assertTrue(result["scope_complete"])
        self.assertFalse(result["complete"])
