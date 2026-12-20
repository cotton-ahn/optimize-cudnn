from contextlib import closing, redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from examples import check_survey_coverage as coverage
from optimize_cudnn import survey_db


class SurveyCoverageTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.captures = self.root / "captures"
        self.captures.mkdir()
        self.builds = ["9.2.0.82", "9.10.2.21"]
        self.manifest = self.root / "runtimes.json"
        self.manifest.write_text(json.dumps({b: {"python": str(self.root / "missing")} for b in self.builds}))
        self.graphs = []
        for i in range(3):
            graph = {"example": i}
            signature = hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest()
            self.graphs.append(dict(signature=signature, graph=graph, engine={"engineId": 0}))
        inputs = [self.root / f"{i}.json" for i in range(2)]
        for i, path in enumerate(inputs):
            path.write_text(json.dumps(dict(plans=self.graphs[i:i + 2], config=dict(model=f"model{i}",
                                            batch_size=8, shape=[32, 32]))))
        self.output = self.root / "summary.json"
        self.db = self.root / "index.sqlite3"
        self.args = ["--inputs", *map(str, inputs), "--captures", str(self.captures),
                     "--runtimes", str(self.manifest), "--output", str(self.output)]
        for idx, build in enumerate(self.builds):
            release = list(map(int, build.split(".")))[:3]
            api = 90000 + release[1] * 100 + release[2]
            evidence = dict(wheel_build=build, frontend_backend_version=api,
                            cudnn_library_paths=[str(self.root / "private/libcudnn.so.9")])
            rows = []
            for g in self.graphs:
                modes = dict(A=[[0, {"K": idx}]], B=[[0, {"K": 0}]], FALLBACK=[[0, {"K": 1}]])
                engines = [dict(engine=0, domains=[["K", 0, 1, 1]], size=2),
                           dict(engine=1, error="CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH")]
                rows.append(dict(g, heuristics=modes, engines=engines, status="ok", mode_errors={},
                                 cartesian=2, num=2))
            stack = dict(cudnn_build=build, cudnn_runtime=release, cudnn=api, gpu="A",
                         settings={"cudnn_benchmark": False})
            doc = dict(schema_version=1, graphs=rows, signatures=[r["signature"] for r in rows], status="ok",
                       before=evidence, after=evidence, stack=stack, frontend="1.35")
            self.capture(build).write_text(json.dumps(doc))

    def capture(self, build):
        return self.captures / f"{build}.json"

    def report(self, ok=False, database=False):
        args = self.args + (["--database", str(self.db)] if database else [])
        with redirect_stdout(StringIO()):
            self.assertEqual(coverage.main(args), 0 if ok else 1)
        raw = self.output.read_text()
        self.assertNotIn(str(self.root), raw)
        data = json.loads(raw)
        self.assertEqual(data["complete"], ok)
        return data

    def test_union_counts_and_ordered_versions(self):
        result = self.report(ok=True)
        self.assertEqual(result["graphs"], 3)
        self.assertEqual(result["verified_cells"], 6)
        self.assertEqual(result["expected_cells"], 6)
        self.assertEqual([i["verified_cells"] for i in result["inputs"]], [4, 4])
        self.assertEqual(result["verified_builds"], self.builds)
        last = result["builds"][self.builds[-1]]
        self.assertEqual(last["unsupported_engine_domains"], 3)
        self.assertEqual(last["first_choice_changes"], {"A": 3, "B": 0, "FALLBACK": 0})

    def test_missing_partial_and_unexpected_builds_are_reported(self):
        build = self.builds[-1]
        path = self.capture(build)
        path.rename(path.with_suffix(".json.partial"))
        self.capture("9.99.1.0").write_text("{}")
        result = self.report()
        self.assertEqual(result["missing_builds"], [build])
        self.assertEqual(result["partial_builds"], [build])
        self.assertEqual(result["unexpected_builds"], ["9.99.1.0"])
        self.assertEqual(result["verified_cells"], 3)

    def test_wrong_wheel_api_duplicate_missing_and_tampered_graphs(self):
        build = self.builds[0]
        path = self.capture(build)
        saved = path.read_text()
        for change in (
            lambda d: d["after"].update(wheel_build=self.builds[1]),
            lambda d: d["before"].update(frontend_backend_version=91002),
            lambda d: d["graphs"][0].update(graph={"bad": True}),
            lambda d: d["graphs"][0]["heuristics"].pop("FALLBACK"),
            lambda d: d["graphs"][0].update(mode_errors={"B": "incomplete"}),
            lambda d: d["graphs"][0]["engines"][1].update(error="unknown failure"),
            lambda d: d["graphs"][0].update(status="partial"),
            lambda d: d["graphs"].pop(),
            lambda d: d["graphs"].append(d["graphs"][0]),
        ):
            data = json.loads(saved)
            change(data)
            data["signatures"] = [g["signature"] for g in data["graphs"]]
            path.write_text(json.dumps(data))
            result = self.report()
            self.assertIn(build, result["partial_builds"] + result["invalid_builds"])
            self.assertEqual(result["verified_builds"], self.builds[1:])

    def test_bad_manifest_or_database_fails_with_diagnostic(self):
        self.assertFalse(self.report(database=True)["database"]["complete"])
        self.assertFalse(self.db.exists())
        self.manifest.write_text('{"9.2.0.82": {}, "9.2.0.82": {}}')
        self.assertIn("error", self.report())

    def test_read_only_index_checks_capture_digest_coverage_domains_and_recommendations(self):
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            db.executescript(survey_db._SCHEMA)
            for build in self.builds:
                survey_db._import(db, self.capture(build))
            self.assertEqual(self.report(ok=True, database=True)["database"]["verified_builds"], self.builds)
            for sql in ("DELETE FROM proposals WHERE mode='B'", "DELETE FROM domains",
                        "UPDATE sources SET digest='x'", "UPDATE coverage SET status='partial'"):
                with self.subTest(sql=sql):
                    snapshot = self.root / "snapshot.sqlite3"
                    with closing(sqlite3.connect(snapshot)) as copy:
                        db.backup(copy)
                        copy.execute(sql)
                        copy.commit()
                    original, self.db = self.db, snapshot
                    self.assertFalse(self.report(database=True)["database"]["complete"])
                    self.db = original
