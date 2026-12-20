from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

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
        self.assertAlmostEqual(result["summary"]["all_epochs"]["time_change_pct"], -20)
        self.assertAlmostEqual(result["summary"]["after_first_epoch"]["time_change_pct"], -100 / 3)

    def test_tree_still_requires_independent_training(self):
        self.args.extend(["--strategy", "tree", "--beam-width", "5", "--step-count", "42",
                          "--passes", "3", "--step-warmup", "4", "--step-pairs", "1", "--recheck-pairs", "0"])
        result = self.run_validation(lambda r: r["metrics"].update(accuracy=.65))
        request = json.loads((self.out / "request.json").read_text())
        self.assertEqual(request["strategy"], "tree")
        self.assertEqual(request["search"], dict(width=5, steps=42, passes=3, warmup=4, pairs=1, recheck=0))
        self.assertEqual(result["summary"]["status"], "keep_default")
        self.assertEqual(result["results"], [])

    def test_tree_search_only_does_not_publish_a_training_profile(self):
        def screen(cmd):
            self.assertIn("optimize_cudnn.engine_validation", cmd)
            (self.out / "screened.json").write_text(json.dumps(dict(results=self.selected, summary={})))
            return SimpleNamespace(returncode=0)

        with patch.object(validation.subprocess, "run", side_effect=screen) as child, redirect_stdout(StringIO()):
            self.assertEqual(main(self.args + ["--strategy", "tree", "--search-only"]), 0)
            child.assert_called_once()
        self.assertFalse((self.out / "validated.json").exists())

    def test_forest_preserves_separate_training_and_search_seeds(self):
        self.args.extend(["--strategy", "forest", "--search-seed", "987", "--roots", "default", "prior",
                          "--prior", str(self.source), "--sparse-group", "9", "--max-swaps", "3"])
        result = self.run_validation()
        request = json.loads((self.out / "request.json").read_text())
        self.assertEqual(request["search"]["forest"], dict(max_swaps=3, group_size=9, seed=987,
                         names=["default", "prior"], prior_path=str(self.source)))
        self.assertEqual(request["workload"]["seed"], 11)
        self.assertEqual(result["summary"]["status"], "accepted")

    def test_sparse_has_no_beams_and_defaults_to_two(self):
        self.args.extend(["--strategy", "sparse"])
        self.run_validation()
        request = json.loads((self.out / "request.json").read_text())
        self.assertEqual(request["search"]["forest"], dict(max_swaps=2, group_size=8, seed=11,
                         names=[], prior_path=None))

    def test_invalid_combinations_fail_before_launch(self):
        for strategy, extra in (("tree", ["--max-swaps", "2"]), ("screen", ["--search-only"]),
                                ("forest", ["--roots", "prior"]), ("forest", ["--search-seed", "-1"]),
                                ("sparse", ["--max-swaps", "0"]), ("sparse", ["--roots", "all"])):
            with self.subTest(strategy=strategy, extra=extra), redirect_stderr(StringIO()), patch.object(
                    validation.subprocess, "run") as child:
                with self.assertRaises(SystemExit) as error:
                    main(self.args + ["--strategy", strategy, *extra])
                self.assertEqual(error.exception.code, 2)
                child.assert_not_called()

    def test_ablation_checks_identity_and_uses_a_new_seed(self):
        folder = self.out
        folder.mkdir()
        req = dict(workload=dict(model="test", shape=[16, 16], batch_size=8, data_dir="data", seed=11, trials=4),
                   candidates=str(self.source), strategy="tree", workspace_mib=64)
        row = dict(signature="sig", baseline={"engineId": 9}, recipe={"engine_id": 10, "knobs": {}})
        op = dict(signature="sig", baseline=row["baseline"], **row["recipe"])
        (folder / "request.json").write_text(json.dumps(req))
        (folder / "screened.json").write_text(json.dumps(dict(stage="tree", stack=STACK, results=[row])))
        (folder / "operations.json").write_text(json.dumps(dict(operations=[op])))
        output = self.root / "swaps.json"
        args = ["engine-ablate", "--validation-dir", str(folder), "--output", str(output)]
        session = MagicMock(stack=STACK, records={"sig": row})
        with (patch("optimize_cudnn.replay.enable", return_value=session),
              patch("optimize_cudnn.search_timer.make_timer", return_value=lambda s: 10 - len(s)),
              patch.object(validation, "_cuda_budget", return_value=nullcontext()), redirect_stdout(StringIO())):
            self.assertEqual(main(args), 0)
            self.assertEqual(json.loads(output.read_text())["seed"], 15)
            session.close.assert_called_once()
            race = dict(stage="final", ranked=[[], [0]], nodes=[dict(active=[]), dict(active=[0])])
            (folder / "tree.jsonl").write_text(json.dumps(race) + "\n")
            args[0] = "engine-rerank"
            args[-1] = str(self.root / "rerank.json")
            self.assertEqual(main(args + ["--seed", "33", "--step-pairs", "3"]), 0)
            rerank = json.loads(Path(args[-1]).read_text())
            self.assertEqual(rerank["previous_ranked"], [[], [0]])
            self.assertEqual(rerank["ranked"], [[0], []])
            self.assertEqual(rerank["seed"], 33)
            self.assertEqual(len(rerank["nodes"][0]["blocks_ms"]), 6)
            self.assertEqual(json.loads((folder / "tree.jsonl").read_text()), race)
            session.records["sig"]["recipe"]["engine_id"] = 123
            args[-1] = str(self.root / "new.json")
            with self.assertRaisesRegex(ValueError, "has changed"):
                validation._ablate(SimpleNamespace(validation_dir=folder, output=Path(args[-1]), seed=5))
            self.assertFalse(Path(args[-1]).exists())

    def test_finalist_excludes_default_and_preserves_the_initial_result(self):
        folder = self.out
        folder.mkdir()
        req = dict(candidates=str(self.source), strategy="tree", workspace_mib=64)
        ops = [dict(signature=k, baseline={"engineId": 9}, engine_id=10, knobs={}) for k in "ab"]
        records = {op["signature"]: dict(signature=op["signature"], baseline=op["baseline"],
                                         recipe=dict(engine_id=10, knobs={})) for op in ops}
        original = dict(stage="tree", results=list(records.values()), stack=STACK, summary=dict(default_ms=9))
        for name, obj in (("request", req), ("screened", original), ("operations", {"operations": ops})):
            (folder / f"{name}.json").write_text(json.dumps(obj))
        races = [dict(stage="branch", operation=i, nodes=[dict(active=[], step_ms=9),
                                                         dict(active=[i], step_ms=10)]) for i in range(2)]
        races.append(dict(stage="final", ranked=[[], [0, 1], [1]], nodes=[
            dict(active=[], step_ms=9), dict(active=[0, 1], step_ms=10), dict(active=[1], step_ms=11)]))
        (folder / "tree.jsonl").write_text("".join(json.dumps(r) + "\n" for r in races))
        output = self.root / "second"
        args = ["engine-finalist", "--validation-dir", str(folder), "--output-dir", str(output)]
        with (patch("optimize_cudnn.replay._entries", return_value=records),
              patch.object(validation, "_train", return_value=0) as train):
            self.assertEqual(main(args), 0)
            request, profile = train.call_args.args
            self.assertEqual(request["finalist_rank"], 2)
            self.assertEqual(profile["results"], [records["b"]])
            self.assertEqual(profile["summary"]["selected"], [1])
            self.assertEqual(profile["summary"]["step_speedup"], 9 / 11)
            self.assertEqual(json.loads((folder / "screened.json").read_text()), original)
            with self.assertRaisesRegex(ValueError, "Available"):
                validation._finalist(SimpleNamespace(validation_dir=folder, output_dir=self.root / "none",
                                                     rank=3, operations=None, from_ablation=None))
            req["workload"] = dict(model="test", shape=[16, 16], batch_size=8, data_dir="data", seed=11, trials=4)
            (folder / "request.json").write_text(json.dumps(req))
            args[-1] = str(self.root / "manual")
            self.assertEqual(main(args + ["--operations", "0", "--seed", "15"]), 0)
            request, profile = train.call_args.args
            self.assertEqual(request["workload"]["seed"], 15)
            self.assertEqual(profile["results"], [records["a"]])
            self.assertNotIn("step_speedup", profile["summary"])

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
