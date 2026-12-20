import contextlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from examples import campaign as runner
from examples.campaign_inputs import Case, builds, cases, describe, require_builds
from optimize_cudnn.engine_search import rerank_finalists
from optimize_cudnn.profiles import write_json


class CampaignTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_offline_plan_never_queries_devices_or_runs_a_subprocess(self):
        for command, count in [(["scale", "--saved"], 10), (["large", "--exhaustive"], 15),
                               (["large", "--max-domain-size", "256"], 15), (["sequence"], 8)]:
            with self.subTest(command=command), patch.object(runner, "execute") as execute, \
                    patch("subprocess.run") as run, contextlib.redirect_stdout(StringIO()) as stream:
                runner.main(command)
                data = json.loads(stream.getvalue())
                self.assertFalse(data["execute"])
                self.assertEqual(len(data["cases"]), count)
                self.assertFalse(execute.called or run.called)
        self.assertEqual(describe("scale", cases("scale"))["saved_pool"], dict(singles=329, pairs=7521))

    def test_explicit_scope_and_gpu_are_required(self):
        for command in (["large"], ["large", "--saved"], ["large", "--max-domain-size", "0"],
                        ["scale", "--saved", "--execute"], ["sequence", "--exhaustive"],
                        ["sequence", "--execute", "--output-dir", str(self.root)]):
            with self.subTest(command=command), self.assertRaises(ValueError):
                runner.plan(runner.parser().parse_args(command))

    def test_table_keeps_larger_inputs_and_stable_batch(self):
        images = cases("large")
        self.assertEqual({c.shape for c in images if c.model == "unet"}, {"160x160", "256x256", "512x512"})
        for model in ("resnet18", "resnet50", "unet", "mobilenet_v3_small", "vit_tiny"):
            self.assertEqual(len({c.batch for c in images if c.model == model}), 1)
        self.assertTrue(all(c.shape == "512" for c in cases("sequence", labels=["lstm-512-b8", "gpt-512-b8"])))

    def test_invalid_case_or_partial_manifest_is_not_accepted(self):
        p = self.root / "inputs.json"
        write_json(p, {"large": [["../output", "resnet18", "96x96", 8]]})
        with self.assertRaises(ValueError):
            cases("large", p)
        with self.assertRaises(ValueError):
            cases("large", labels=["no-such-workload"])
        write_json(p, dict.fromkeys(builds()[:2]))
        with self.assertRaises(ValueError):
            require_builds(p)
        write_json(p, dict.fromkeys(builds()))
        require_builds(p)
        with self.assertRaises(ValueError):
            runner.freeze(p, {"cases": []})

    def test_busy_and_ambiguous_devices_are_rejected(self):
        with patch.dict("os.environ", CUDA_VISIBLE_DEVICES="2,4"):
            with patch.object(runner, "_query", side_effect=[["GPU-abc"], ["123"]]) as query:
                with self.assertRaisesRegex(RuntimeError, "already in use"):
                    runner.idle([1])
                self.assertEqual(query.call_args_list[0].args[1], "4")
            with patch.object(runner, "_query", return_value=["GPU-abc"]):
                with self.assertRaises(ValueError):
                    runner.idle([0, 1])

    def test_new_device_user_prevents_launch_at_stage_boundary(self):
        run = runner.Run(None, {}, [], Path("python"), None, self.root)
        with patch.object(runner, "_query", return_value=["456"]), patch("subprocess.run") as child:
            with self.assertRaisesRegex(RuntimeError, "already in use"):
                run.call("example", [], self.root / "run.log", ["GPU-id"])
            child.assert_not_called()

    def test_independent_rerank_rank_is_mapped_back_to_original_forest(self):
        ops = [dict(signature="a"), dict(signature="b")]
        previous = dict(stage="final", ranked=[[0], [], [1]],
                        nodes=[dict(active=a) for a in ([0], [], [1])])
        write_json(self.root / "operations.json", dict(operations=ops, stack={"example": True}))
        (self.root / "tree.jsonl").write_text(json.dumps(previous) + "\n")
        timed = rerank_finalists(ops, previous, lambda active: 1 if not active else 2 if "b" in active else 3,
                                 seed=7, pairs=2)
        result = dict(stage="rerank", ops=ops, operations=ops, stack={"example": True}, seed=7, pairs=2, **timed)
        self.assertEqual(runner.select_finalist(self.root, result), dict(rank=2, default_won=True, challenger=[1]))
        result["ranked"][1:] = result["ranked"][1:][::-1]
        with self.assertRaises(ValueError):
            runner.select_finalist(self.root, result)

    def test_incomplete_cartesian_sweep_cannot_start_forest(self):
        args = runner.parser().parse_args(["scale", "--exhaustive"])
        items, spec = runner.plan(args)
        run = runner.Run(args, spec, [], Path("python"), None, self.root)
        item = items[0]
        write_json(run.target(item) / "final.json", {"summary": {"cartesian": {
            "complete": False, "scope_complete": False, "max_domain_size": None}}})
        with patch.object(Case, "verify_capture"), patch.object(run, "call") as call, patch.object(
                runner.check_timing_coverage, "check", return_value={"complete": True, "covered_builds": 46}):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                run.tune(item, "mock", self.root / "fake.db")
            self.assertIn("--exhaustive", call.call_args.args[1])
            self.assertFalse((run.target(item) / "tuned.json").exists())

    def test_failed_case_does_not_hide_remaining_work(self):
        processed = []

        def run(case, gpu):
            processed.append(case.label)
            if len(processed) == 1:
                raise ValueError("broken")

        with self.assertRaisesRegex(RuntimeError, "broken"):
            runner.distribute(cases("scale"), ["mock"], run)
        self.assertEqual(len(set(processed)), 10)
