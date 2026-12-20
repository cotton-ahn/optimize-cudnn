"""CPU-only coverage checks on complete, interrupted and edited forest logs."""
from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from examples.check_forest import check, main
from optimize_cudnn.engine_search import screen_tree
from optimize_cudnn.replay import _signature


def _record(stack, size, direction="CONV_FORWARD"):
    op = dict(mode="CUDNN_CROSS_CORRELATION", mathPrec="CUDNN_DATA_FLOAT", alpha=1, beta=0,
              pad=[0, 0], stride=[1, 1], dilation=[1, 1], X="x", W="w", Y="y")
    if direction != "CONV_FORWARD":
        key = "W" if direction == "CONV_BWD_FILTER" else "X"
        op["d" + key] = op.pop(key)
        op["dY"] = op.pop("Y")
    graph = dict(finalizeMode=direction, nodes=[op], tensors=[
        dict(name=name, dim=[1, 1, 1, n], stride=[n, n, n, 1], dataType="CUDNN_DATA_HALF")
        for name, n in (("x", size), ("y", size), ("w", 1))])
    signature = _signature(graph)
    recipe = dict(signature=signature, engine_id=7, knobs={"STAGES": 2}, workspace_bytes=16, schema_version=1,
                  median_ms=1, stack=stack)
    return dict(signature=signature, graph=graph, recipe=recipe, status="selected", baseline={"engineId": 5},
                calls=2, baseline_ms=2 + size)


class ForestAudit(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        stack = dict(gpu={"name": "GPU"}, driver="580", cudnn_build="9.29.0.40")
        rows = [_record(stack, i + 1) for i in range(5)]
        self.database = dict(schema_version=1, stack=stack, results=rows)
        self.write("candidates.json", self.database)
        prior = dict(stack=stack, results=[rows[1], rows[3]], summary={"status": "accepted"}, stage="training")
        self.write("prior.json", prior)
        settings = dict(width=2, passes=2, warmup=1, steps=3, pairs=1, recheck=2,
                        forest=dict(names=["default", "all", "prior", "random50"],
                                    prior_path=str(self.path / "prior.json"), seed=22, max_swaps=2, group_size=3))
        self.request = dict(strategy="forest", search=settings, candidates=str(self.path / "candidates.json"),
                            workspace_mib=8)
        self.write("request.json", self.request)
        records = {row["signature"]: row for row in rows}
        session = SimpleNamespace(records=records, matches=records, stack=stack)
        rng = Random(16)
        with patch("optimize_cudnn.search_timer.make_timer", return_value=lambda state: 50 + rng.random()), \
                redirect_stdout(StringIO()):
            screen_tree(session, SimpleNamespace(seed=1), self.path, **settings)
        self.events = [json.loads(line) for line in (self.path / "tree.jsonl").read_text().splitlines()]
        self.manifest = json.loads((self.path / "operations.json").read_text())

    def write(self, name, data):
        (self.path / name).write_text(json.dumps(data), encoding="utf-8")

    def trace(self, events, extra=""):
        (self.path / "tree.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events) + extra)

    def test_independent_audit_of_real_writer_and_legacy_manifest(self):
        report = check(self.path)
        self.assertTrue(report["complete"], report)
        self.assertEqual(report["subsets"], {1: dict(done=5, total=5), 2: dict(done=10, total=10)})
        self.assertEqual(report["branches"], 40)
        self.assertEqual(report["races"], 47)
        self.assertGreater(report["disputed_forks"], 0)
        self.assertEqual(report["roots"]["prior"], {"done": 10, "total": 10})
        self.assertEqual(report["blocks"], sum(len(n["blocks_ms"]) for e in self.events for n in e["nodes"]))
        for op in self.manifest["operations"]:
            del op["calls"], op["layout"]
        self.write("operations.json", self.manifest)
        self.assertTrue(check(self.path, self.path / "candidates.json")["complete"])

    def test_two_sweeps_width_three_with_rechecks_and_small_vit_pool(self):
        # On ViT the only eligible substitutions are the patch projection and
        # its filter gradient. Some preset starts have identical active sets.
        directions = ("CONV_FORWARD", "CONV_BWD_FILTER", "CONV_BWD_DATA")
        settings = dict(width=3, passes=2, pairs=2, recheck=2, steps=2, warmup=1,
                        forest=dict(names=None, prior_path=None, seed=1729, max_swaps=2, group_size=8))
        stack = self.database["stack"]
        for n in (2, 19):
            with self.subTest(n=n):
                folder = self.path / str(n)
                folder.mkdir()
                candidates = folder / "pool.json"
                records = [_record(stack, n - i, directions[i % 3]) for i in range(n)]
                self.write(candidates, dict(self.database, results=records))
                self.write(folder / "request.json", dict(self.request, search=settings, candidates=str(candidates)))
                pool = {r["signature"]: r for r in records}
                session = SimpleNamespace(records=pool, matches=pool, stack=stack)
                rng = Random(100)
                with patch("optimize_cudnn.search_timer.make_timer", return_value=lambda state: rng.uniform(1, 2)), \
                        redirect_stdout(StringIO()):
                    screen_tree(session, SimpleNamespace(seed=1729), folder, **settings)
                report = check(folder)
                self.assertTrue(report["complete"], report)
                self.assertEqual(report["branches"], 2 * n * len(report["roots"]))
                self.assertEqual(report["subsets"][2]["done"], n * (n - 1) // 2)
                self.assertGreater(report["disputed_forks"], 0)
                if n == 2:
                    self.assertEqual(report["distinct_starts"], 4)
                    self.assertEqual(len(report["roots"]), 5)
                    self.assertEqual(report["finalists"], 4)
                else:
                    self.assertEqual(len(report["roots"]), 9)

    def test_campaign_restores_verified_final_before_restarting(self):
        from examples.campaign import recover_forest

        screened = self.path / "screened.json"
        original = json.loads(screened.read_text())
        screened.unlink()
        recover_forest(self.path, self.path / "candidates.json")
        self.assertEqual(json.loads(screened.read_text()), original)
        self.assertTrue(check(self.path)["complete"])

    def test_campaign_backs_up_incomplete_last_line(self):
        from examples.campaign import recover_forest

        folder = self.path / "interrupted"
        folder.mkdir()
        for name in ("operations.json", "request.json"):
            (folder / name).write_bytes((self.path / name).read_bytes())
        prefix = "".join(json.dumps(row) + "\n" for row in self.events[:3])
        trace = folder / "tree.jsonl"
        trace.write_text(prefix + '{"stage":')
        recover_forest(folder, self.path / "candidates.json")
        self.assertEqual(trace.read_text(), prefix)
        archive, = self.path.glob("incomplete-*/tree.jsonl")
        self.assertEqual(archive.read_text(), prefix + '{"stage":')

    def test_interrupted_writes_count_verified_prefix_only(self):
        (self.path / "screened.json").unlink()
        self.trace(self.events[:3], '{"stage":"sparse"')
        report = check(self.path)
        self.assertEqual(report["status"], "incomplete")
        self.assertTrue(report["partial_line"])
        self.assertEqual(report["subsets"][2], {"done": 3, "total": 10})
        self.assertEqual(report["waiting_for"], dict(stage="sparse", swaps=2, offset=3))
        self.trace(self.events[:19])
        report = check(self.path)
        self.assertEqual(report["branches"], 13)
        self.assertEqual(report["roots"]["all"]["done"], 3)
        self.assertEqual(report["waiting_for"]["root"], "all")
        self.trace(self.events)
        self.assertEqual(check(self.path)["waiting_for"], "screened.json")

    def test_missing_and_duplicate_subsets_forks_and_finalists(self):
        for events in [self.events[1:], self.events[:-1], self.events[:9] + self.events[10:],
                       self.events + [self.events[-1]]]:
            self.trace(events)
            self.assertEqual(check(self.path)["status"], "invalid")
        events = deepcopy(self.events)
        events[2]["nodes"][2]["active"] = events[2]["nodes"][1]["active"]
        self.trace(events)
        self.assertIn("combinations", check(self.path)["error"])
        events = deepcopy(self.events)
        events[-1]["nodes"].pop()
        self.trace(events)
        self.assertIn("combinations", check(self.path)["error"])

    def test_incorrect_orders_scores_or_pruning_cannot_pass(self):
        for i, key, value in [(0, "orders", [[]]), (6, "kept", [[]]), (7, "parents", []),
                              (6, "disputed", not self.events[6]["disputed"]), (-1, "ranked", [])]:
            with self.subTest(key=key):
                events = deepcopy(self.events)
                events[i][key] = value
                self.trace(events)
                self.assertEqual(check(self.path)["status"], "invalid")
        for k, v in [("blocks_ms", [1, 2, 3]), ("blocks_ms", [float("nan"), 1]), ("step_ms", 0)]:
            events = deepcopy(self.events)
            events[1]["nodes"][0][k] = v
            self.trace(events)
            self.assertEqual(check(self.path)["status"], "invalid")

    def test_reject_shrunk_schedule_or_changed_engine_export(self):
        for key, value in [("roots", self.manifest["roots"][:-1]), ("unmatched", ["missing"]),
                           ("operations", self.manifest["operations"][:-1])]:
            self.write("operations.json", dict(self.manifest, **{key: value}))
            self.assertEqual(check(self.path)["status"], "invalid")
        self.write("operations.json", self.manifest)
        self.database["results"][2]["recipe"]["engine_id"] = 9
        self.write("new.json", self.database)
        self.assertIn("external", check(self.path, self.path / "new.json")["error"])
        self.request["search"]["forest"]["max_swaps"] = 1
        self.write("request.json", self.request)
        self.assertEqual(check(self.path)["status"], "invalid")

    def test_candidate_pool_cannot_silently_lose_settings(self):
        self.database["results"].append(_record(self.database["stack"], 6))
        self.database["results"][-1]["recipe"]["workspace_bytes"] = 9 * 2**20
        self.write("new.json", self.database)
        self.assertIn("workspace limit", check(self.path, self.path / "new.json")["error"])

    def test_cli_exit_codes_and_combined_output(self):
        output = self.path / "checked.json"
        with redirect_stdout(StringIO()):
            self.assertEqual(main([str(self.path), "--output", str(output)]), 0)
            self.assertTrue(json.loads(output.read_text())["complete"])
            screened = json.loads((self.path / "screened.json").read_text())
            screened["results"] = []
            self.write("screened.json", screened)
            self.assertEqual(main([str(self.path)]), 2)
            (self.path / "screened.json").unlink()
            self.assertEqual(main([str(self.path)]), 1)
