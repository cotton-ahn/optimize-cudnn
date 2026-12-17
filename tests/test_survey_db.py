import argparse
from contextlib import closing, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from optimize_cudnn import survey_db, survey_report
from optimize_cudnn.engine_suite import _digest


def metadata(build="9.10.2.21", policy=None):
    release = list(map(int, build.split(".")[:3]))
    api = release[0] * 10000 + release[1] * 100 + release[2]
    stack = dict(cudnn_build=build, cudnn_runtime=release, cudnn=api, driver="580", cuda="12.6",
                 torch="2.14.1", gpu={"name": "GPU"}, settings={"cudnn_benchmark": policy == "search"})
    evidence = dict(wheel_build=build, cudnn_library_paths=["/env/nvidia/cudnn/lib/libcudnn.so.9"],
                    frontend_backend_version=api if policy is None else None)
    return dict(schema_version=1, stack=stack, before=evidence.copy(), after=evidence.copy())


def operation(batch):
    graph = dict(finalizeMode="CONV_FORWARD", nodes=[{"X": "x", "W": "w", "Y": "y"}],
                 tensors=[{"name": "x", "dim": [batch, 3, 32, 32]}])
    return dict(signature=_digest(graph), graph=graph)


def capture(*batches, build="9.10.2.21"):
    rows = []
    for batch in batches:
        modes = {"A": [[1, {"TILE_SIZE": 2}], [0, {}], [1, {"TILE_SIZE": 1}]],
                 "B": [[0, {}]], "FALLBACK": [[0, {}]]}
        engines = [dict(engine=0, domains=[], size=1),
                   dict(engine=1, domains=[["TILE_SIZE", 1, 3, 1]], size=3),
                   dict(engine=2, error="Unavailable")]
        rows.append(dict(operation(batch), status="ok", mode_errors={}, heuristics=modes,
                         engines=engines, num=3, cartesian=4))
    return dict(metadata(build), frontend="1.35", status="ok", graphs=rows,
                signatures=[row["signature"] for row in rows])


def native(policy, batch=4):
    engine = dict(engineId=1, knobChoices={"CUDNN_KNOB_TYPE_TILE_SIZE": 2 if policy == "default" else 3})
    row = dict(operation(batch), engine=engine)
    return dict(metadata(policy=policy), policy=policy, plans=[row, row])


class SurveyIndexTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = self.root / "survey.sqlite3"
        self.parser = argparse.ArgumentParser()
        survey_db.register(self.parser.add_subparsers())

    def index(self, *docs):
        argv = ["survey-index", "--database", str(self.db)]
        for i, doc in enumerate(docs):
            path = self.root / f"input-{i}.json"
            path.write_text(json.dumps(doc))
            argv += ["--inputs", str(path)]
        command = self.parser.parse_args(argv)
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(command.handler(command), 0)
        return json.loads(out.getvalue())

    def query(self, sql):
        with closing(sqlite3.connect(self.db)) as db:
            return db.execute(sql).fetchall()

    def test_report_distinguishes_order_and_membership_and_traces_winners(self):
        old = capture(4, build="9.9.0.52")
        new = capture(4)
        new["graphs"][0]["heuristics"]["A"].reverse()
        old["graphs"][0]["heuristics"]["B"].append([1, {"TILE_SIZE": 3}])
        self.index(new, old)
        row = operation(4)
        row["speedup"] = 1.2
        row["recipe"] = dict(engine_id=1, knobs={"TILE_SIZE": 3},
                             signature=row["signature"], stack=new["stack"])
        with closing(sqlite3.connect(self.db)) as db:
            report = survey_report._report(db, row["signature"][:8], dict(stack=new["stack"], results=[row]))
            with self.assertRaisesRegex(ValueError, "unique prefix"):
                survey_report._report(db, "missing")
        self.assertEqual(report["summary"]["builds"], ["9.9.0.52", "9.10.2.21"])
        self.assertEqual(report["summary"]["first_changed"], {"A": 1})
        self.assertEqual(report["summary"]["membership_changed"], {"B": 1})
        self.assertEqual(report["summary"]["winners_outside_target_lists"], 1)
        self.assertEqual(report["operations"][0]["winner"]["origins"],
                         [dict(build="9.9.0.52", mode="B", rank=2)])

    def test_report_ignores_transitions_through_failed_captures(self):
        partial = capture(4)
        partial["graphs"][0].update(status="partial", mode_errors={"A": "failed"})
        new = capture(4, build="9.29.0.40")
        new["graphs"][0]["heuristics"]["A"].reverse()
        self.index(capture(4, build="9.9.0.52"), partial, new)
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(survey_report._report(db)["summary"]["first_changed"], {})

    def test_idempotent_import_preserves_rank_and_cross_build_provenance(self):
        old = capture(4)
        new = capture(4, build="9.29.0.40")
        report = self.index(old, old, new)
        self.assertEqual(report["added"], 2)
        self.assertEqual(report["operations"], 1)
        self.assertEqual(report["surveyed"], 2)
        self.assertEqual(report["domains"], 4)
        self.assertEqual(report["proposals"], 10)
        self.assertEqual(report["unique_candidates"], 3)
        ranks = self.query("SELECT rank,engine_id,knobs FROM proposals "
                           "WHERE build='9.10.2.21' AND mode='A' ORDER BY rank")
        self.assertEqual(ranks, [(1, 1, '{"TILE_SIZE":2}'), (2, 0, '{}'), (3, 1, '{"TILE_SIZE":1}')])
        self.assertEqual(self.index(new, old), dict(report, added=0))
        self.assertEqual(self.index(), dict(report, added=0))

    def test_failed_file_rolls_back_all_of_its_rows_and_keeps_prior_input(self):
        broken = capture(6, 7, build="9.29.0.40")
        broken["graphs"][1]["graph"]["tensors"][0]["dim"][0] += 1
        with self.assertRaisesRegex(ValueError, "digest"):
            self.index(capture(4), broken)
        self.assertEqual(self.index()["sources"], {"capture": 1})
        for table in ("coverage", "domains", "proposals", "operations"):
            self.assertEqual(self.query(f"SELECT DISTINCT signature FROM {table}"), [(operation(4)["signature"],)])
        self.assertEqual(self.index(capture(6, 7, build="9.29.0.40"))["operations"], 3)

    def test_conflicting_source_or_runtime_is_not_mixed_into_an_existing_build(self):
        original = self.index(capture(4))
        with self.assertRaisesRegex(ValueError, "different contents"):
            self.index(capture(8))
        other = native("search")
        other["stack"]["torch"] = "2.7.1"
        with self.assertRaisesRegex(ValueError, "different stack"):
            self.index(other)
        self.assertEqual(self.index(), dict(original, added=0))

    def test_native_default_and_search_are_independent_sources_and_share_normalized_candidates(self):
        rows = self.index(capture(4), native("default"), native("search"))
        self.assertEqual(rows["sources"], {"capture": 1, "default": 1, "search": 1})
        self.assertEqual(rows["proposals"], 7)
        self.assertEqual(rows["unique_candidates"], 4)
        self.assertEqual(self.query("SELECT mode,knobs FROM proposals WHERE mode IN ('default','search') ORDER BY mode"),
                         [("default", '{"TILE_SIZE":2}'), ("search", '{"TILE_SIZE":3}')])

    def test_rejects_wrong_policy_digest_version_evidence_and_domain_counts(self):
        wrong_flag = native("search")
        wrong_flag["stack"]["settings"]["cudnn_benchmark"] = False
        digest = native("default")
        digest["plans"][0]["signature"] = "invalid"
        evidence = capture(4)
        evidence["after"]["wheel_build"] = "9.10.2.22"
        domain = capture(4)
        domain["graphs"][0]["engines"][1]["size"] = 77
        for name, doc in (("policy", wrong_flag), ("digest", digest), ("build", evidence), ("domain", domain)):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.index(doc)
            self.assertEqual(self.index()["operations"], 0)
            self.assertEqual(self.index()["sources"], {})

    def test_partial_coverage_keeps_mode_errors_and_exact_large_domain_size(self):
        data = capture(4)
        row = data["graphs"][0]
        data["status"] = row["status"] = "partial"
        row["mode_errors"]["B"] = "Unsupported"
        row["heuristics"]["B"] = []
        row["engines"][1].update(domains=[["X", 1, 10**10, 1], ["Y", 1, 10**10, 1]], size=10**20)
        row["cartesian"] = 10**20 + 1
        report = self.index(data)
        self.assertEqual(report["partial_or_unsupported"], 1)
        self.assertEqual(self.query("SELECT size FROM domains WHERE engine_id=1"), [(str(10**20),)])
        errors = json.loads(self.query("SELECT errors FROM coverage")[0][0])
        self.assertEqual(errors["B"], "Unsupported")
        self.assertEqual(errors["engine_2"], "Unavailable")
