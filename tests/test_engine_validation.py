from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from optimize_cudnn import engine_validation as validation
from optimize_cudnn.cli import main
from optimize_cudnn.frontend import TIMING_METHOD


STACK = {"gpu": {"name": "GPU"}, "cudnn_build": "9.29.0.40"}


def record(seed, replay=False):
    config = dict(model="test", shape=[16, 16], batch_size=8, precision="fp16", plugin=None,
                  seed=seed, epochs=3, trials=1, policy="engine-replay" if replay else "default")
    trial = dict(seed=seed, epochs=[{"epoch_seconds": t} for t in ((4, 2, 2) if replay else (4, 3, 3))])
    rec = dict(config=config, trial_results=[trial], status="ok", stack=STACK.copy(), complete_dataset=True,
               model_fingerprint="same", dataset="dataset", optimizer="AdamW", task="classification",
               metrics={"accuracy": .79 if replay else .8})
    if replay:
        rec["replay"] = dict(executions=42, failures=0, errors=[],
                             matches={"sig": {"engine": 7, "knobs": {"TILE_SIZE": 2}}})
        plan = dict(signature="sig", calls=1, engine=dict(engineId=7, knobChoices={"CUDNN_KNOB_TYPE_TILE_SIZE": 2}))
        rec["profile"] = dict(status="ok", execution_plans=[plan])
    return rec


class PairTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = record(9), record(9, True)

    def pair(self, speed=1.25):
        return validation._pair(self.a, self.b, STACK, ["sig"], self.a["config"], speed, .01)

    def test_matching_requires_positive_calls_full_signature_set_and_exact_knobs(self):
        match = validation._plans_match
        self.assertTrue(match(self.b, ["sig"]))
        self.assertFalse(match(self.b, []))
        self.assertFalse(match(self.b, ["sig", "absent"]))
        for change in (dict(calls=0), dict(signature="other"), dict(engine={"engineId": 7}),
                       dict(engine={"engineId": 8, "knobChoices": {"TILE_SIZE": 2}})):
            row = record(9, True)
            row["profile"]["execution_plans"][0].update(change)
            with self.subTest(change=change):
                self.assertFalse(match(row, ["sig"]))
        del self.b["profile"]
        self.assertIn("incomplete_replay", self.pair()["reasons"])

    def test_per_seed_quality_and_speed_thresholds(self):
        self.assertEqual(self.pair()["reasons"], [])
        self.assertEqual(self.pair()["speedup"], 1.25)
        self.assertEqual(self.pair(1.26)["reasons"], ["training_speed"])
        for rec, score in ((self.a, .75), (self.b, .72)):
            rec.update(task="segmentation", metrics={"mean_iou": score})
        self.assertEqual(self.pair()["reasons"], ["test_quality"])
        self.b["trial_results"][0]["epochs"][0]["epoch_seconds"] = 6
        self.assertCountEqual(self.pair(1.)["reasons"], ["training_speed", "test_quality"])

    def test_mismatched_seed_or_incomplete_run_fails(self):
        for mutate in (lambda r: r["config"].update(seed=10),
                       lambda r: r["trial_results"][0].update(seed=10),
                       lambda r: r.update(dataset="other"), lambda r: r.update(complete_dataset=False),
                       lambda r: r["stack"].update(cudnn_build="9.10.2.21"),
                       lambda r: r["trial_results"][0]["epochs"].pop(),
                       lambda r: r["metrics"].update(accuracy=float("nan"))):
            self.b = record(9, True)
            mutate(self.b)
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                self.pair()

    def test_replay_evidence_must_be_clean(self):
        for change in (dict(executions=0), dict(failures=1), dict(errors=["callback"])):
            self.b = record(9, True)
            self.b["replay"].update(change)
            self.assertEqual(self.pair()["reasons"], ["incomplete_replay"])


class ValidationCLITests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "source.json"
        self.out = self.root / "validation"
        self.source.write_text(json.dumps(dict(timing_method=TIMING_METHOD)))
        self.args = ["engine-validate", "--model", "test", "--shape", "16x16", "--batch-size", "8",
                     "--candidates", str(self.source), "--output-dir", str(self.out), "--seed", "11",
                     "--trials", "2", "--min-training-speedup", "1.1"]
        self.calls = []
        self.selected = [{"signature": "sig"}]

    def run_validation(self, reject=None):
        def child(cmd):
            if "optimize_cudnn.engine_validation" in cmd:
                req = json.loads(Path(cmd[-1]).read_text())
                self.assertEqual(req["workload"]["seed"], 11)
                dest = self.out / "screened.json"
                data = dict(results=self.selected, summary={}, stage="layer", stack=STACK)
            else:
                self.assertIn("--engine-trace", cmd)
                seed = int(cmd[cmd.index("--seed") + 1])
                replay = "--engine-db" in cmd
                self.calls.append((seed, replay))
                data = record(seed, replay)
                if replay and seed == 12 and reject:
                    reject(data)
                dest = Path(cmd[cmd.index("--output") + 1])
            dest.write_text(json.dumps(data))
            return SimpleNamespace(returncode=0)

        with patch.object(validation.subprocess, "run", side_effect=child), redirect_stdout(StringIO()):
            self.assertEqual(main(self.args), 0)
        return json.loads((self.out / "validated.json").read_text())

    def test_alternating_order_and_export(self):
        result = self.run_validation()
        self.assertEqual(self.calls, [(11, False), (11, True), (12, True), (12, False)])
        self.assertEqual(result["stage"], "training")
        self.assertEqual(result["results"], self.selected)
        self.assertEqual(result["summary"]["status"], "accepted")

    def test_default_four_seed_order(self):
        i = self.args.index("--trials")
        del self.args[i:i + 2]
        result = self.run_validation()
        self.assertEqual(self.calls[::2], [(11, False), (12, True), (13, True), (14, False)])
        self.assertEqual([p["first_arm"] for p in result["summary"]["training"]],
                         ["baseline", "candidate", "candidate", "baseline"])

    def test_a_single_failing_seed_prevents_export(self):
        for reason, mutate in (
            ("test_quality", lambda r: r["metrics"].update(accuracy=.75)),
            ("training_speed", lambda r: r["trial_results"][0]["epochs"][0].update(epoch_seconds=5.5)),
            ("incomplete_replay", lambda r: r["replay"].update(executions=0)),
        ):
            with self.subTest(reason=reason):
                self.out = self.root / reason
                self.args[self.args.index("--output-dir") + 1] = str(self.out)
                result = self.run_validation(mutate)
                self.assertEqual(result["results"], [])
                self.assertEqual(result["summary"]["status"], "keep_default")
                self.assertEqual(result["summary"]["training"][1]["reasons"], [reason])

    def test_no_screened_candidates_skips_training(self):
        self.selected = []
        result = self.run_validation()
        self.assertEqual(self.calls, [])
        self.assertEqual(result["summary"]["status"], "keep_default")
        self.assertEqual(result["results"], [])

    def test_legacy_timing_inputs_rejected_before_starting_children(self):
        with patch.object(validation.subprocess, "run") as run, redirect_stderr(StringIO()):
            for source in ({}, {"timing_method": "legacy"}):
                self.source.write_text(json.dumps(source))
                with self.assertRaises(SystemExit) as err:
                    main(self.args)
                self.assertEqual(err.exception.code, 2)
            run.assert_not_called()
