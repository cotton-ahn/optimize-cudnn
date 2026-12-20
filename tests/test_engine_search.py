import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from optimize_cudnn.engine_search import _race, audit_swaps, confirmed_operations, decisions, screen_tree, search_tree


class SearchTests(unittest.TestCase):
    def run_search(self, cost, *, width=3, passes=2, count=4):
        self.events = []
        return search_tree(list("abcdef"[:count]), cost, width=width, passes=passes, pairs=1, seed=99,
                           log=self.events.append)

    def test_keeps_temporarily_slower_path_and_discovers_interaction(self):
        # Neither A nor B helps alone. C and D make the all-on endpoint slow.
        def cost(s):
            return 10 + len(s) + 3 * len(s - {"a", "b"}) - (6 if {"a", "b"} <= s else 0)

        result = self.run_search(cost, width=2, passes=1)
        self.assertEqual(result["selected"], [0, 1])
        self.assertEqual(result["candidate_ms"], 6)
        self.assertEqual(result["all_ms"], 14)
        self.assertEqual(result["step_speedup"], 10 / 6)
        self.assertIn([0], self.events[0]["kept"])
        self.assertNotIn([0], self.events[0]["kept"][:1])

    def test_reverse_sweep_can_revoke_an_early_win(self):
        def cost(s):
            return (10 - 2 * ("a" in s)) if "b" not in s else (4 + 3 * ("a" in s)) + len(s - {"a", "b"})

        report = self.run_search(cost, width=1, count=3)
        self.assertEqual(report["selected"], [1])
        self.assertEqual([r["operation"] for r in self.events[:-1]], [0, 1, 2, 2, 1, 0])
        self.assertEqual(self.events[0]["kept"], [[0]])
        self.assertEqual(self.events[-2]["kept"], [[1]])

    def test_expands_each_toggle_exactly_once_and_reraces_finalists(self):
        report = self.run_search(lambda s: 10 + len(s), width=6, count=3)
        for event in self.events[:-1]:
            parents = {frozenset(p) for p in event["parents"]}
            children = {p ^ {event["operation"]} for p in parents}
            nodes = [frozenset(n["active"]) for n in event["nodes"]]
            self.assertCountEqual(nodes, parents | children)
            self.assertEqual(len(event["kept"]), min(6, len(nodes)))
        self.assertEqual(self.events[-1]["stage"], "final")
        self.assertTrue(all(len(n["blocks_ms"]) == 8 for n in self.events[-1]["nodes"]))
        self.assertTrue(report["default_won"])
        # The non-empty trial is speculative. No automatic activation.
        self.assertLess(report["step_speedup"], 1)

    def test_shuffled_mirror_cancels_linear_drift_ties_prefer_fewer_changes(self):
        calls = []
        def measure(s):
            calls.append(s)
            return len(calls)

        ranked, race = _race([frozenset(), frozenset({1}), frozenset({2})], measure, Random(99), 2)
        self.assertEqual(ranked[0], frozenset())
        self.assertEqual(len(set(n["step_ms"] for n in race["nodes"])), 1)
        self.assertEqual(calls[:3], calls[3:6][::-1])
        self.assertEqual(calls[6:9], calls[9:12][::-1])

    def test_disagreement_rechecks_all_branches_before_pruning(self):
        a, b = frozenset(), frozenset({1})
        samples = {a: iter([10, 7, 9, 9, 9, 9]), b: iter([8, 10, 8, 8, 8, 8])}
        ranked, race = _race([a, b], lambda s: next(samples[s]), Random(88), 1, width=1, recheck=2)
        self.assertTrue(race["disputed"])
        self.assertEqual(len(race["orders"]), 3)
        self.assertEqual(ranked, [b, a])
        _, stable = _race([a, b], lambda s: 10 - len(s), Random(88), 1, width=1, recheck=2)
        self.assertFalse(stable["disputed"])
        self.assertEqual(len(stable["orders"]), 1)

    def test_resume_replays_only_complete_forks_and_checks_log(self):
        def run(previous):
            events, calls = [], []

            def cost(state):
                calls.append(state)
                return 17 - len(state)

            result = search_tree(list("abc"), cost, width=3, passes=2, pairs=2, seed=109,
                                 log=events.append, recheck=2, previous=previous)
            return result, events, calls

        expected, history, calls = run([])
        recovered, tail, resumed_calls = run(history[:3])
        self.assertEqual(expected, recovered)
        self.assertEqual(history[3:], tail)
        self.assertLess(len(resumed_calls), len(calls))
        self.assertEqual(calls[-len(resumed_calls):], resumed_calls)
        history[0]["orders"] = []
        with self.assertRaisesRegex(ValueError, "Recorded"):
            run(history[:3])

    def test_invalid_search_and_bad_timer(self):
        for options in (dict(width=0), dict(passes=-1), dict(count=0)):
            with self.assertRaises(ValueError):
                self.run_search(lambda s: 1, **options)
        for bad in (0., -1., float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                self.run_search(lambda s: bad)
        with self.assertRaisesRegex(ValueError, "distinct"):
            search_tree(["a", "a"], lambda s: 1, width=1, passes=1, pairs=1, seed=1, log=print)

    def test_decisions_compare_only_identical_contexts(self):
        report = self.run_search(lambda s: (100 - 80 * ("a" in s)) * (1 + .1 * ("b" in s)), count=2)
        a, b = decisions([{}, {}], self.events, report["selected"])
        self.assertTrue(a["in_challenger"])
        self.assertFalse(b["in_challenger"])
        self.assertEqual(a["comparisons"], 4)
        self.assertEqual(a["faster"], 4)
        self.assertAlmostEqual(a["median_time_change_pct"], -80)
        self.assertAlmostEqual(b["median_time_change_pct"], 10)

    def test_audit_turns_one_switch_on_or_off_against_the_same_challenger(self):
        selected = frozenset("ac")
        def measure(s):
            self.assertLessEqual(len(selected ^ s), 1)
            return 100 - 20 * ("a" in s) + 16 * ("b" in s)

        audit = audit_swaps(list("abcdef"), selected, measure, seed=4, pairs=3)
        self.assertEqual([r["signature"] for r in audit], list("abcdef"))
        self.assertEqual(audit[0]["faster"], 3)
        self.assertEqual(audit[1]["faster"], 0)
        self.assertTrue(audit[0]["in_challenger"])
        self.assertFalse(audit[1]["in_challenger"])
        self.assertAlmostEqual(audit[0]["median_time_change_pct"], -20)
        self.assertAlmostEqual(audit[1]["median_time_change_pct"], 20)
        with self.assertRaises(ValueError):
            audit_swaps(["a"], selected, measure, seed=5, pairs=1)

    def test_audit_intersection_requires_matching_context_and_separate_seeds(self):
        operations = [dict(signature=s) for s in "abc"]
        def report(seed, wins):
            return dict(stage="ablation", challenger=["a"], seed=seed, pairs=5,
                        results=[dict(signature="abc"[i], operation=i, in_challenger=i == 0,
                                      time_changes_pct=[-1] * n + [1] * (5 - n)) for i, n in enumerate(wins)])

        first, second = report(1, [5, 4, 5]), report(2, [3, 5])
        self.assertEqual(confirmed_operations(operations, {"a"}, [first, second], .8), [1])
        for invalid in (first, report(3, [0, 1]), dict(second, challenger=["b"])):
            with self.assertRaises(ValueError):
                confirmed_operations(operations, {"a"}, [first, invalid], .8)

    def test_search_exports_only_matching_signatures_in_priority_order(self):
        rows = {sig: dict(signature=sig, recipe=dict(median_ms=1., engine_id=1, knobs={}),
                          baseline_ms=base, baseline={"engineId": 2}, graph={"finalizeMode": "CONV_FORWARD",
                          "tensors": [{"name": "1", "dim": [4, 5, 6, 7]}], "nodes": [{"X": "1"}]})
                for sig, base in [("a", 2.), ("b", 3.), ("missing", 5.)]}
        session = SimpleNamespace(records=rows, matches={"a": {}, "b": {}}, stack={"gpu": 1})
        with TemporaryDirectory() as tmp, patch("optimize_cudnn.search_timer.make_timer") as timer:
            timer.return_value = lambda state: 10 - 2 * ("b" in state) + ("a" in state)
            folder = Path(tmp)
            screen_tree(session, SimpleNamespace(seed=42), folder, width=2, passes=1, pairs=1, warmup=2, steps=3)
            report = json.loads((folder / "screened.json").read_text())
            self.assertEqual(report["results"], [rows["b"]])
            self.assertEqual(report["summary"]["selected"], [0])
            self.assertEqual(report["stage"], "tree")
            self.assertEqual(json.loads((folder / "decisions.json").read_text())[0]["tensors"]["X"], [4, 5, 6, 7])
            self.assertEqual(json.loads((folder / "operations.json").read_text())["unmatched"], ["missing"])
            self.assertEqual(len((folder / "tree.jsonl").read_text().splitlines()), 3)
            self.assertFalse((folder / "validated.json").exists())
            first = (folder / "tree.jsonl").read_text().splitlines(keepends=True)[0]
            (folder / "tree.jsonl").write_text(first)
            screen_tree(session, SimpleNamespace(seed=42), folder, width=2, passes=1, pairs=1, warmup=2, steps=3)
            self.assertEqual(report, json.loads((folder / "screened.json").read_text()))
            self.assertEqual(len((folder / "tree.jsonl").read_text().splitlines()), 3)
            session.stack = {"gpu": 2}
            with self.assertRaisesRegex(ValueError, "changed"):
                screen_tree(session, SimpleNamespace(seed=42), folder, width=2, passes=1, pairs=1, warmup=2, steps=3)
