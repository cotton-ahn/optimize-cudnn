from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from optimize_cudnn.explore import enumerate_configs


def axis(name, low, high, step=1):
    return SimpleNamespace(type=SimpleNamespace(name=name), min_value=low, max_value=high, stride=step)


def graph_with(*domains):
    return SimpleNamespace(get_engine_count=lambda: len(domains), get_knobs_for_engine=domains.__getitem__)


class DirectEngineTests(TestCase):
    def test_no_heuristics_and_exact_cartesian_product(self):
        graph = graph_with([], [axis("A", -2, 3, 2), axis("B", 5, 6)])
        pairs = enumerate_configs(graph, 30)
        self.assertCountEqual(pairs, [(0, {})] + [(1, {"A": a, "B": b})
                                                   for a in (-2, 0, 2) for b in (5, 6)])

    def test_bounded_deterministic_engine_first_sampling(self):
        graph = graph_with(*[[axis("A", 0, 2**62), axis("B", 0, 2**62)]] * 4)
        pairs = enumerate_configs(graph, 9)
        self.assertEqual(pairs, enumerate_configs(graph, 9))
        self.assertEqual({engine for engine, _ in pairs[:4]}, set(range(4)))
        self.assertEqual(len(set((engine, tuple(knobs.items())) for engine, knobs in pairs)), 9)

    def test_bad_domains_and_unsupported_engines_are_skipped(self):
        graph = graph_with([axis("X", 0, 2, 0)], [axis("Y", 2, 1)], [],
                           [axis("NOT_SET", 0, 1)], [axis("A", 1, 3)] * 2)
        self.assertEqual(enumerate_configs(graph, 20), [(2, {})])
        graph.get_knobs_for_engine = Mock(side_effect=RuntimeError("Unsupported engine"))
        graph.get_engine_count = lambda: 10**9
        self.assertEqual(enumerate_configs(graph, 1), [])
        self.assertLessEqual(graph.get_knobs_for_engine.call_count, 256)

    def test_missing_query_api_disabled_or_invalid_budget(self):
        self.assertEqual(enumerate_configs(object(), 1), [])
        graph = Mock()
        self.assertEqual(enumerate_configs(graph, 0), [])
        for bad in (-1, 0.5, True):
            with self.assertRaises(ValueError):
                enumerate_configs(graph, bad)
        graph.get_engine_count.assert_not_called()
