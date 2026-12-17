import argparse
import json
from pathlib import Path
import tempfile
import unittest

from optimize_cudnn import engine_report


def record(role, seed, times=(7., 2., 2.), score=.5):
    search = role == "search"
    settings = dict(cudnn_benchmark=False, cudnn_deterministic=False)
    stack = dict(gpu={"name": "GPU"}, cuda="12.6", cudnn_build="9.10.2.21",
                 driver="580", torch="2.14", settings=settings)
    config = dict(model="model", shape=[32, 32], precision="fp16", batch_size=128, device="cuda:0",
                  max_vram_fraction=.85, seed=seed, trials=1, epochs=3, plugin=None, workers=2,
                  cuda_step_timing=False, policy="cudnn-benchmark" if search else "default")
    epochs = [dict(epoch=i, epoch_seconds=t, samples=256, batches=2) for i, t in enumerate(times, 1)]
    metrics = dict(accuracy=score, samples=20)
    result = dict(schema_version=1, complete_dataset=True, status="ok", dataset="dataset", config=config,
                  task="classification", num_classes=5, optimizer={"name": "AdamW"}, model_fingerprint="model-key",
                  stack=stack, effective_settings=dict(settings, cudnn_benchmark=search), metrics=metrics,
                  timing=dict(includes_loader_and_transfer=True, includes_evaluation_or_profiling=False),
                  trial_results=[dict(seed=seed, epochs=epochs, dataset="dataset", metrics=metrics)])
    if role == "replay":
        matched = {"hash": {"engine": 28, "knobs": {"TILE_SIZE": 8}}}
        result["replay"] = dict(prepared=1, executions=40, failures=0, errors=[], matches=matched)
        result["profile"] = dict(status="ok", execution_plans=[
            dict(signature="hash", calls=4, engine=dict(engineId=28, knobChoices={"CUDNN_KNOB_TYPE_TILE_SIZE": 8})),
            dict(signature="hash", calls=3, engine=dict(engineId=28, knobChoices={"CUDNN_KNOB_TYPE_TILE_SIZE": 7})),
        ])
    return result


class EngineReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.parser = argparse.ArgumentParser()
        engine_report.register(self.parser.add_subparsers())

    def write(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data))
        return path

    def test_report_pairs_shuffled_seeds_and_preserves_timing_scope(self):
        baseline, search, replay = [], [], []
        for seed, timing in enumerate(((10, 1, 1), (1, 10, 1), (1, 1, 10))):
            baseline.append(str(self.write(f"b{seed}", record("baseline", seed, timing))))
            search.append(str(self.write(f"s{seed}", record("search", seed))))
            row = record("replay", seed, (4, 1, 1), .48 + seed / 100)
            row["setup_seconds"] = 100
            if seed:
                row["config"]["policy"] = "engine-replay"
            replay.append(str(self.write(f"r{seed}", row)))
        out, md = self.root / "report.json", self.root / "report.md"
        args = self.parser.parse_args(["engine-report", "--baseline", *baseline, "--search", *search,
                                       "--replay", *reversed(replay), "--output", str(out), "--markdown", str(md)])
        self.assertEqual(args.handler(args), 0)
        summary = json.loads(out.read_text())
        self.assertEqual(summary["seeds"], [0, 1, 2])
        self.assertEqual(summary["methods"]["baseline"]["median_total_seconds"], 12)
        self.assertEqual(summary["methods"]["baseline"]["median_epoch_seconds"], [1, 1, 1])
        self.assertEqual(summary["methods"]["replay"]["median_later_epoch_mean_seconds"], 1)
        self.assertEqual(summary["methods"]["replay"]["speedup"], 2)
        replayed = summary["methods"]["replay"]["records"][0]
        self.assertAlmostEqual(replayed["test_delta"], -2)
        self.assertEqual(replayed["replay"]["profiler_calls_by_signature"], {"hash": 4})
        self.assertIn("startup", md.read_text())

    def test_optional_search_and_language_deltas(self):
        groups = {}
        for role, value in (("baseline", 20), ("replay", 21)):
            row = record(role, 42)
            row["task"] = "language"
            row["metrics"]["perplexity"] = value
            groups[role] = [self.write(role, row)]
        report = engine_report.compare(groups)
        self.assertEqual(report["test_delta_unit"], "relative %")
        self.assertEqual(report["methods"]["replay"]["median_test_delta"], 5)

    def test_rejects_corrupt_incomplete_or_unpaired_records(self):
        baseline = self.write("baseline", record("baseline", 1))
        for change in (
            lambda r: r.update(status="error"), lambda r: r.update(complete_dataset=False),
            lambda r: r["trial_results"][0]["epochs"].pop(), lambda r: r["replay"].update(executions=0),
            lambda r: r["config"].update(batch_size=64), lambda r: r["config"].update(device="cuda:1"),
            lambda r: r["stack"].update(cudnn_build="9.29.0.40"), lambda r: r.update(model_fingerprint="other"),
            lambda r: r["trial_results"][0]["epochs"][0].update(epoch_seconds=float("inf")),
            lambda r: r["effective_settings"].update(cudnn_benchmark=True),
        ):
            row = record("replay", 1)
            change(row)
            with self.subTest(change=change), self.assertRaises(ValueError):
                engine_report.compare(dict(baseline=[baseline], replay=[self.write("replay", row)]))
        other = self.write("r2", record("replay", 2))
        with self.assertRaisesRegex(ValueError, "same seeds"):
            engine_report.compare(dict(baseline=[baseline], replay=[other]))
        with self.assertRaisesRegex(ValueError, "duplicate seed"):
            engine_report.compare(dict(baseline=[baseline, baseline], replay=[other]))
