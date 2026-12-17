import copy
import json
from contextlib import contextmanager
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from optimize_cudnn.profiles import adaptive, analyze_records, choose_policy, load_records, read_profile, write_json


WORKLOAD = {
    "model": "resnet18",
    "shape": (96, 96),
    "batch_size": 32,
    "precision": "fp32",
    "plugin": None,
}
STACK = {
    "platform": "linux",
    "arch": "x86_64",
    "device_type": "cuda",
    "gpu": {"name": "Example Turing", "capability": [7, 5], "memory_bytes": 11 * 2**30},
    "driver": "590.00",
    "driver_api": 13010,
    "torch": "2.14.1+cu126",
    "cuda": "12.6",
    "cudnn": 91600,
    "cudnn_runtime": [9, 16, 0],
    "cudnn_compile": [9, 16, 0],
    "cudnn_package": "9.16.0.1",
    "cudnn_overlay": None,
    "cudnn_library_paths": ["/original/location/libcudnn.so.9"],
    "settings": {"cudnn_enabled": True, "cudnn_benchmark": False},
}


def make_record(
    policy="default", *, seconds=4.0, qualities=(0.72, 0.73), stack=None,
    status="ok", seed=100, train_limit=None, task="classification",
):
    metric = "perplexity" if task == "language" else "accuracy"
    trials = [
        {
            "seed": seed + offset,
            "dataset": "dataset:train-hash/test-hash",
            "ignore_index": -100,
            "epochs": [
                {"epoch": number, "epoch_seconds": seconds, "samples": 128, "batches": 4}
                for number in range(1, 4)
            ],
            "metrics": {metric: quality, "loss": 1.5, "samples": 64, "labeled_elements": 64},
            "peak_reserved_bytes": 256 * 2**20,
        }
        for offset, quality in enumerate(qualities)
    ]
    return {
        "schema_version": 1,
        "status": status,
        "config": {
            **WORKLOAD,
            "shape": list(WORKLOAD["shape"]),
            "policy": policy,
            "epochs": 3,
            "trials": len(trials),
            "seed": seed,
            "train_limit": train_limit,
            "eval_limit": None,
            "max_vram_fraction": 0.85,
            "workers": 0,
            "cuda_step_timing": False,
        },
        "stack": copy.deepcopy(STACK if stack is None else stack),
        "task": task,
        "num_classes": 100,
        "dataset": "dataset:train-hash/test-hash",
        "optimizer": {"name": "AdamW", "learning_rate": 1e-3, "weight_decay": 0.01},
        "median_epoch_seconds": seconds,
        "metrics": {metric: sum(qualities) / len(qualities), "loss": 1.5, "samples": 64},
        "trial_results": trials,
        "profile": {"status": "ok", "top_kernels": [{"name": "example_cuda_kernel", "calls": 4}]},
    }


class AnalyzeTests(unittest.TestCase):
    def test_fast_quality_preserving_policy_is_promoted(self):
        _, profile = analyze_records([make_record(), make_record("cudnn-benchmark", seconds=2.5)])
        self.assertEqual(len(profile["entries"]), 1)
        entry, = profile["entries"]
        self.assertEqual(entry["policy"], "cudnn-benchmark")
        self.assertAlmostEqual(entry["speedup"], 1.6)
        self.assertNotIn("cudnn_library_paths", entry["stack"])

    def test_quality_checks_each_trial_seed(self):
        baseline = make_record(qualities=(0.73, 0.73))
        candidate = make_record("cudnn-benchmark", seconds=2, qualities=(0.95, 0.65))
        report, profile = analyze_records([baseline, candidate])
        self.assertGreater(candidate["metrics"]["accuracy"], baseline["metrics"]["accuracy"])
        self.assertEqual(profile["entries"], [])
        policies = report["comparisons"][0]["stacks"][0]["policies"]
        ranked_candidate = next(item for item in policies if item["policy"] == "cudnn-benchmark")
        self.assertFalse(ranked_candidate["quality_pass"])

    def test_failed_insufficient_or_unpaired_trials_do_not_promote(self):
        alternatives = (
            make_record("cudnn-benchmark", seconds=2, status="oom"),
            make_record("cudnn-benchmark", seconds=2, qualities=(0.74,)),
            make_record("cudnn-benchmark", seconds=2, seed=101),
        )
        for candidate in alternatives:
            with self.subTest(candidate=candidate["config"], status=candidate["status"]):
                _, profile = analyze_records([make_record(), candidate])
                self.assertEqual(profile["entries"], [])

    def test_cross_stack_results_are_reported_without_promoting(self):
        other_stack = {**STACK, "cudnn": 91700, "cudnn_runtime": [9, 17, 0], "cudnn_package": "9.17.0.1"}
        candidate = make_record("cudnn-benchmark", seconds=2, stack=other_stack)
        report, profile = analyze_records([make_record(), candidate])
        self.assertEqual(profile["entries"], [])
        stacks = report["comparisons"][0]["stacks"]
        cross_stack = next(
            policy["comparisons_to_other_stacks"]
            for entry in stacks for policy in entry["policies"] if policy["policy"] == "cudnn-benchmark"
        )
        self.assertEqual(cross_stack[0]["speedup_vs_other_default"], 2.0)

    def test_perplexity_quality_gate_uses_relative_increase(self):
        baseline = make_record(task="language", qualities=(50.0, 60.0))
        passing = make_record("sdpa-math", task="language", seconds=2, qualities=(50.4, 60.4))
        failing = make_record("sdpa-math", task="language", seconds=2, qualities=(48.0, 61.0))
        _, profile = analyze_records([baseline, passing], quality_tolerance=0.01)
        self.assertEqual(profile["entries"][0]["policy"], "sdpa-math")
        _, profile = analyze_records([baseline, failing], quality_tolerance=0.01)
        self.assertEqual(profile["entries"], [])

    def test_subset_requires_explicit_opt_in(self):
        records = [
            make_record(train_limit=128),
            make_record("cudnn-benchmark", seconds=2, train_limit=128),
        ]
        self.assertEqual(analyze_records(records)[1]["entries"], [])
        self.assertEqual(analyze_records(records, allow_subsets=True)[1]["entries"][0]["policy"], "cudnn-benchmark")


class PromotionGateTests(unittest.TestCase):
    def candidate(self, baseline, candidate, *others):
        report, profile = analyze_records([baseline, candidate, *others])
        results = [
            item for group in report["comparisons"] for row in group["stacks"]
            for item in row["policies"] if item["policy"] == candidate["config"]["policy"]
        ]
        return results[0], profile["entries"]

    def test_legacy_gpu_annotations_do_not_appear_in_observed_kernels(self):
        candidate = make_record("cudnn-benchmark", seconds=2)
        candidate["profile"]["top_kernels"].insert(0, {"name": "optimize_cudnn.profile_step"})
        summary, _ = self.candidate(make_record(), candidate)
        self.assertEqual([kernel["name"] for kernel in summary["observed_kernels"]], ["example_cuda_kernel"])

    def test_per_epoch_medians_and_paired_totals(self):
        candidate = make_record("cudnn-benchmark", seconds=2)
        candidate["trial_results"][0]["epochs"][0]["epoch_seconds"] = 4
        candidate["trial_results"][1]["epochs"][2]["epoch_seconds"] = 1
        result, entries = self.candidate(make_record(), candidate)
        self.assertEqual(result["epoch_medians_seconds"], [3, 2, 1.5])
        self.assertEqual(result["training_seconds_per_seed"], {100: 8, 101: 5})
        self.assertEqual(result["ineligibility_reasons"], [])
        self.assertEqual(len(entries), 1)

    def test_repeating_a_seed_cannot_create_independent_evidence(self):
        baseline = make_record(qualities=(0.75,))
        candidate = make_record("cudnn-benchmark", seconds=2, qualities=(0.75,))
        result, entries = self.candidate(baseline, candidate, baseline, candidate)
        self.assertEqual(entries, [])
        self.assertIn("duplicate_seed", result["ineligibility_reasons"])
        self.assertIn("insufficient_unique_seeds", result["ineligibility_reasons"])

    def test_bad_trial_disqualifies_the_whole_policy(self):
        for field, value in (
            ("seed", True), ("seed", 100), ("epochs", None),
            ("metrics", {"accuracy": 1.1}), ("dataset", "different-split"),
            ("peak_reserved_bytes", -1),
        ):
            with self.subTest(field=field):
                candidate = make_record("cudnn-benchmark", seconds=2)
                candidate["trial_results"][1][field] = value
                result, entries = self.candidate(make_record(), candidate)
                self.assertFalse(entries)
                self.assertIn("malformed_trial", result["ineligibility_reasons"])
        candidate = make_record("cudnn-benchmark", seconds=2)
        candidate["trial_results"][0] = None
        self.assertFalse(self.candidate(make_record(), candidate)[1])

    def test_quality_and_count_inconsistency_is_reported(self):
        candidate = make_record("cudnn-benchmark", seconds=2)
        candidate["trial_results"][0]["metrics"]["samples"] = 32
        candidate["metrics"]["accuracy"] = 0.95
        result, entries = self.candidate(make_record(), candidate)
        self.assertFalse(entries)
        self.assertIn("unpaired_data", result["ineligibility_reasons"])
        self.assertIn("inconsistent_aggregate", result["ineligibility_reasons"])

    def test_short_runs_are_diagnostic_only(self):
        records = [make_record(), make_record("cudnn-benchmark", seconds=2)]
        for record in records:
            record["config"]["epochs"] = 2
            for trial in record["trial_results"]:
                trial["epochs"].pop()
        result, entries = self.candidate(*records)
        self.assertFalse(entries)
        self.assertIn("requires_three_epochs", result["ineligibility_reasons"])
        self.assertEqual(result["speedup_vs_default"], 2.0)

    def test_fingerprint_conflict_even_with_the_same_winner(self):
        records = [make_record(), make_record("cudnn-benchmark", seconds=2)]
        report, profile = analyze_records([
            {**record, "model_fingerprint": fingerprint}
            for fingerprint in ("model-a", "model-b") for record in records
        ])
        self.assertEqual(len(report["comparisons"]), 2)
        self.assertEqual(profile["entries"], [])
        for group in report["comparisons"]:
            self.assertEqual(group["stacks"][0]["selected_policy"], "default")
            self.assertIn("mixed_protocols", group["stacks"][0]["policies"][0]["ineligibility_reasons"])

    def test_legacy_partial_splits_and_explicit_incompleteness(self):
        for dataset in ("wikitext2-test", "oxford-pet-trainval", "cifar100-test"):
            records = [make_record(), make_record("cudnn-benchmark", seconds=2)]
            for record in records:
                record["dataset"] = dataset
                for trial in record["trial_results"]:
                    trial["dataset"] = dataset
                if dataset == "cifar100-test":
                    record["complete_dataset"] = False
            result, entries = self.candidate(*records)
            self.assertFalse(entries)
            self.assertIn("incomplete_dataset", result["ineligibility_reasons"])
            for record in records:
                record["complete_dataset"] = True
            self.assertTrue(self.candidate(*records)[1])

    def test_allocator_limit_and_gpu_fraction_bound_each_trial(self):
        for cap, budget in ((float("nan"), {}), (0.01, {}), (0.85, {"allocator_limit_bytes": 1024})):
            baseline, candidate = make_record(), make_record("cudnn-benchmark", seconds=2)
            baseline["config"]["max_vram_fraction"] = candidate["config"]["max_vram_fraction"] = cap
            candidate["memory_budget"] = budget
            result, entries = self.candidate(baseline, candidate)
            self.assertFalse(entries)
            self.assertIn("vram_budget", result["ineligibility_reasons"])
            json.dumps(analyze_records([baseline, candidate]), allow_nan=False)

    def test_every_native_record_requires_a_real_override(self):
        for policy in ("heuristic-a", "heuristic-b", "heuristic-fallback"):
            first = make_record(policy, seed=100, seconds=2, qualities=(0.72,))
            second = make_record(policy, seed=101, seconds=2, qualities=(0.73,))
            first["native"] = {"overrides": 1}
            default = make_record()
            for row, engine in ((default, 1), (first, 2), (second, 2)):
                for trial in row["trial_results"]:
                    trial["profile"] = {"status": "ok", "execution_plans": [
                        {"signature": "graph", "engine": {"engineId": engine}}]}
            for overrides in (0, True, None, 3):
                second["native"] = {"overrides": overrides}
                result, entries = self.candidate(default, first, second)
                self.assertEqual(bool(entries), overrides == 3)
                if not entries:
                    self.assertIn("no_native_overrides", result["ineligibility_reasons"])

            first["trial_results"][0]["profile"]["execution_plans"][0]["engine"]["engineId"] = 1
            result, entries = self.candidate(default, first, second)
            self.assertFalse(entries)
            self.assertIn("unchanged_execution_plans", result["ineligibility_reasons"])
            first["trial_results"][0].pop("profile")
            result, entries = self.candidate(default, first, second)
            self.assertFalse(entries)
            self.assertIn("missing_engine_evidence", result["ineligibility_reasons"])

    def test_diagnostic_stack_speedup_does_not_bypass_gates(self):
        other = {**STACK, "cudnn_package": "9.17.0.2"}
        for seconds, qualities, count in (
            (3.99, (0.72, 0.73), 0),
            (2, (0.72, 0.31), 0),
            (2, (0.72,), 0),
            (2, (0.72, 0.73), 1),
        ):
            baseline = make_record(qualities=(0.72, 0.73)[:len(qualities)])
            candidate = make_record(seconds=seconds, qualities=qualities, stack=other)
            report, _ = analyze_records([baseline, candidate])
            group, = report["comparisons"]
            self.assertEqual(len(group["runtime_recommendations"]), count)
            variants = group["kernel_analysis"]["variants"]
            self.assertEqual({item["cudnn_build"] for item in variants}, {"9.16.0.1", "9.17.0.2"})

    def test_one_slower_seed_blocks_cross_stack_recommendation(self):
        candidate = make_record(seconds=2, stack={**STACK, "cudnn_package": "9.17.0.2"})
        candidate["trial_results"][1]["epochs"][0]["epoch_seconds"] = 9
        report, _ = analyze_records([make_record(), candidate])
        group, = report["comparisons"]
        self.assertEqual(group["runtime_recommendations"], [])
        errors = [
            c["ineligibility_reasons"] for row in group["stacks"] for item in row["policies"]
            for c in item["comparisons_to_other_stacks"] if c["speedup_vs_other_default"] > 1
        ]
        self.assertIn("slower_on_paired_seed", errors[0])


class LoadTests(unittest.TestCase):
    def test_nearest_manifest_filters_stale_attempts_and_resolves_moved_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("1/current/a", "1/stale/b", "2/benchmark", "3/stale", "3/sub/test"):
                write_json(root / (name + ".json"), {"status": "ok", "config": {"name": name}})
            write_json(root / "manifest.json", [
                {"cell": 1, "manifest": "/old/manifest.json", "result": "/old/1/current"},
                {"cell": 2, "result": "2/benchmark.json"},
                {"cell": 3, "status": "setup_failed"},
            ])
            write_json(root / "3/sub/manifest.json", [{"cell": 1, "result": "test.json"}])
            records = load_records([root])
            self.assertEqual([r["config"]["name"] for r in records], ["1/current/a", "2/benchmark", "3/sub/test"])
            self.assertEqual(load_records([root / "1/stale"]), [])
            self.assertEqual(len(load_records([root / "1/stale/b.json"])), 1)

    def test_trace_headers_are_skipped_before_parsing_the_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # A trace can still be in the process of being exported.
            (root / "trace.json").write_text(' {"schemaVersion": 1, "traceEvents": [')
            (root / "chrome.json").write_text(' {"traceEvents": [')
            (root / "record.json").write_text(json.dumps(make_record()))
            self.assertEqual(len(load_records([root])), 1)


class ApplyTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name, "profile.json")
        _, self.profile = analyze_records([make_record(), make_record("cudnn-benchmark", seconds=2)])

    def test_missing_profile_defaults_without_torch(self):
        with patch("optimize_cudnn.profiles.get_stack") as inspect:
            self.assertEqual(choose_policy(**WORKLOAD, profile=self.path), "default")
            inspect.assert_not_called()

    def test_matches_full_identity_and_ignores_library_paths(self):
        write_json(self.path, self.profile)
        self.assertEqual(read_profile(self.path), self.profile)
        available = {**STACK, "cudnn_library_paths": ["/separate/installation/libcudnn.so.9"]}
        with patch("optimize_cudnn.profiles.get_stack", return_value=available):
            self.assertEqual(choose_policy(**WORKLOAD, profile=self.path), "cudnn-benchmark")
            self.assertEqual(choose_policy(**{**WORKLOAD, "batch_size": 8}, profile=self.path), "default")
        for changed in (
            {**STACK, "cudnn_package": "9.16.0.2"},
            {**STACK, "settings": {**STACK["settings"], "cudnn_enabled": False}},
            {**STACK, "gpu": {**STACK["gpu"], "capability": [8, 0]}},
        ):
            with self.subTest(changed=changed), patch("optimize_cudnn.profiles.get_stack", return_value=changed):
                self.assertEqual(choose_policy(**WORKLOAD, profile=self.path), "default")

    def test_conflicting_matching_entries_fall_back(self):
        first, = self.profile["entries"]
        self.profile["entries"].append({**first, "policy": "cudnn-off"})
        write_json(self.path, self.profile)
        with patch("optimize_cudnn.profiles.get_stack", return_value=STACK):
            self.assertEqual(choose_policy(**WORKLOAD, profile=self.path), "default")

    def test_adaptive_enters_and_restores_policy_scope(self):
        write_json(self.path, self.profile)
        events = []

        @contextmanager
        def use_policy(policy):
            events.append(("enter", policy))
            try:
                yield
            finally:
                events.append(("exit", policy))

        with (
            patch("optimize_cudnn.profiles.get_stack", return_value=STACK),
            patch("optimize_cudnn.profiles.use_policy", side_effect=use_policy),
        ):
            with self.assertRaisesRegex(RuntimeError, "training failed"):
                with adaptive(**WORKLOAD, profile=self.path) as selected:
                    self.assertEqual(selected, "cudnn-benchmark")
                    raise RuntimeError("training failed")
        self.assertEqual(events, [("enter", "cudnn-benchmark"), ("exit", "cudnn-benchmark")])
