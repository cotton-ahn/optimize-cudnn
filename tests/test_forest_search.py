import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from optimize_cudnn.engine_search import _prior_indices, decisions, screen_tree, search_tree
from optimize_cudnn.search_roots import make_roots, ROOT_NAMES
from examples.search_status import status


def pool(n):
    return [dict(direction=("CONV_FORWARD", "CONV_BWD_DATA", "CONV_BWD_FILTER")[i % 3],
                 baseline_ms=10, candidate_ms=n-i) for i in range(n)]


class StartingPoints(unittest.TestCase):
    def test_direction_relative_speed_and_reproducible_random_starts(self):
        ops = pool(35)
        ops[0]["baseline_ms"] = 500
        roots = make_roots(ops, seed=88, prior=[29, 22])
        self.assertEqual([r["name"] for r in roots], list(ROOT_NAMES))
        by_name = {r["name"]: r for r in roots}
        self.assertEqual(by_name["prior"]["active"], [22, 29])
        self.assertEqual(by_name["top10"]["active"], [0, 32, 33, 34])
        for i, name in enumerate(("forward", "dgrad", "wgrad")):
            self.assertEqual(by_name[name]["active"], list(range(i, 35, 3)))
        for name, size in [("random20", 7), ("random50", 18), ("random80", 28)]:
            self.assertEqual(len(by_name[name]["active"]), size)
            self.assertEqual([by_name[name]], make_roots(ops, seed=88, names=[name]))
            self.assertNotEqual([by_name[name]], make_roots(ops, seed=89, names=[name]))
        for root in roots:
            self.assertEqual(sorted(root["order"]), list(range(35)))

    def test_deduplicates_only_identical_start_and_order(self):
        self.assertEqual(len(make_roots(pool(1), seed=42)), 2)
        for kwargs in (dict(names=["prior"]), dict(names=["invalid"]), dict(prior=[1, 1]), dict(prior=[8])):
            with self.assertRaises(ValueError):
                make_roots(pool(5), seed=42, **kwargs)
        ops = pool(5)
        ops[1]["candidate_ms"] = float("nan")
        with self.assertRaises(ValueError):
            make_roots(ops, seed=42)

    def test_prior_identity_includes_engine_knobs_workspace_and_runtime(self):
        recipe = dict(engine_id=1, knobs={"x": 2}, workspace_bytes=3)
        op = dict(signature="a", baseline={"engineId": 2}, **recipe)
        rows = [dict(signature=s, baseline=op["baseline"], recipe=recipe) for s in "ab"]
        data = dict(stack={"gpu": "A"}, summary=dict(status="accepted"), stage="training", results=rows)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "prior.json"
            path.write_text(json.dumps(data))
            self.assertEqual(_prior_indices(path, data["stack"], [dict(op, signature="c"), op]), [1])
            for change in (dict(engine_id=2), dict(knobs={}), dict(workspace_bytes=99), dict(baseline={})):
                with self.assertRaises(ValueError):
                    _prior_indices(path, data["stack"], [dict(op, **change)])
            with self.assertRaises(ValueError):
                _prior_indices(path, {}, [op])
            data["summary"]["status"] = "keep_default"
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                _prior_indices(path, data["stack"], [op])


class ForestSearch(unittest.TestCase):
    def test_concurrent_resume_refuses_to_write_or_time(self):
        import fcntl
        with TemporaryDirectory() as tmp, patch("optimize_cudnn.search_timer.make_timer") as timer:
            folder = Path(tmp)
            with (folder / ".search.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(ValueError, "already searching"):
                    screen_tree(None, None, folder)
            timer.assert_not_called()
            self.assertFalse((folder / "tree.jsonl").exists())

    def test_every_pair_is_measured_even_with_width_one_and_no_single_win(self):
        events = []
        def time(active):
            return 4 if active == {22, 29} else 10 + len(active)

        result = search_tree(list(range(35)), time, width=1, passes=1, pairs=1, seed=88, log=events.append,
                             roots=[], max_swaps=2, group_size=8)
        self.assertEqual(result["selected"], [22, 29])
        self.assertIsNone(result["all_ms"])
        self.assertEqual([r["measured"] for r in result["sparse"]], [35, 595])
        measured = []
        for event in events[:-1]:
            self.assertEqual(event["stage"], "sparse")
            self.assertEqual(event["nodes"][0]["active"], [])
            self.assertLessEqual(len(event["nodes"]), 9)
            measured.extend(tuple(n["active"]) for n in event["nodes"][1:])
        self.assertEqual(measured, [s for k in (1, 2) for s in combinations(range(35), k)])
        self.assertEqual({r["comparisons"] for r in decisions(pool(35), events, result["selected"])}, {1})
        self.assertEqual(events[-1]["stage"], "final")

    def test_width_is_per_root_and_the_first_fork_cannot_eliminate_another_root(self):
        roots = make_roots(pool(4), seed=123, names=["default", "all"])
        events = []
        result = search_tree(list("abcd"), lambda s: 1 if s == set("abc") else 5 + len(s),
                             width=1, passes=2, pairs=1, seed=88, log=events.append, roots=roots)
        self.assertEqual(result["selected"], [0, 1, 2])
        self.assertEqual([r["root"] for r in events[:-1]], ["default"]*8 + ["all"]*8)
        self.assertEqual(events[8]["parents"], [[0, 1, 2, 3]])
        self.assertEqual([r["operation"] for r in events[8:-1]], [3, 2, 1, 0, 0, 1, 2, 3])
        self.assertEqual(result["roots"][0]["kept"], [[]])
        self.assertEqual(result["roots"][1]["kept"], [[0, 1, 2]])

    def test_resume_during_subsets_and_in_second_root(self):
        def run(previous):
            events, calls = [], []
            def measure(s):
                calls.append(s)
                return 3 + len(s)

            result = search_tree(list("abcd"), measure, width=2, passes=1, pairs=2, seed=88,
                                 log=events.append, roots=make_roots(pool(4), seed=2, names=["all", "default"]),
                                 max_swaps=3, group_size=3, previous=previous)
            return result, events, calls
        expected, events, calls = run([])
        for i in (1, 4, len(events)-3, len(events)-1):
            result, tail, new_calls = run(events[:i])
            self.assertEqual(result, expected)
            self.assertEqual(events[i:], tail)
            self.assertEqual(new_calls, calls[-len(new_calls):])
            self.assertLess(len(new_calls), len(calls))
        for change in (dict(offset=1), dict(orders=[]), dict(nodes=[])):
            with self.assertRaisesRegex(ValueError, "Recorded"):
                run([dict(events[0], **change)])

    def test_forest_manifest_and_only_search_export(self):
        rows = {s: dict(signature=s, recipe=dict(median_ms=1, engine_id=1, knobs={}, workspace_bytes=42),
                        baseline_ms=2, baseline={"engineId": 2}, graph={"finalizeMode": "CONV_FORWARD",
                        "tensors": [], "nodes": [{}]}) for s in "abc"}
        session = SimpleNamespace(records=rows, matches=rows, stack={"gpu": 1})
        options = dict(names=["all", "default"], prior_path=None, seed=55, group_size=2, max_swaps=2)
        with TemporaryDirectory() as tmp, patch("optimize_cudnn.search_timer.make_timer") as timer:
            timer.return_value = lambda state: 1 if state == {"b", "c"} else 2 + len(state)
            folder = Path(tmp)
            screen_tree(session, SimpleNamespace(seed=42), folder, width=2, passes=1, pairs=1,
                        warmup=1, steps=1, forest=options)
            summary = json.loads((folder / "screened.json").read_text())["summary"]
            self.assertEqual(summary["selected"], [1, 2])
            self.assertEqual(summary["forks"], 6)
            self.assertEqual(len(json.loads((folder / "operations.json").read_text())["roots"]), 2)
            self.assertFalse((folder / "validated.json").exists())
            (folder / "request.json").write_text(json.dumps(dict(search_only=True, search=dict(
                passes=1, forest=options))))
            self.assertIn("k=1 3/3 | k=2 3/3 | branches 6/6 | selected 2 | search complete", status(folder))
            original = (folder / "tree.jsonl").read_text()
            partial = original.splitlines(keepends=True)
            (folder / "tree.jsonl").write_text("".join(partial[:3]))
            self.assertIn("k=1 3/3 | k=2 2/3 | branches 0/6", status(folder))
            screen_tree(session, SimpleNamespace(seed=42), folder, width=2, passes=1, pairs=1,
                        warmup=1, steps=1, forest=options)
            self.assertEqual((folder / "tree.jsonl").read_text(), original)
