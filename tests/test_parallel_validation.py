from contextlib import redirect_stdout
import fcntl
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from examples import parallel_validation as parallel


class ParallelValidationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.jobs = self.root / "jobs.json"
        self.output = self.root / "train"
        self.source = self.root / "race"
        self.source.mkdir()
        self.stack = dict(gpu={"name": "test"}, cudnn_build="9.29.0.40")
        self.records = {s: dict(signature=s, baseline=dict(engineId=1), recipe=dict(engine_id=i, knobs={}))
                        for i, s in enumerate("ab", 2)}
        self.request = dict(strategy="transfer", candidates="db.json", workspace_mib=1024,
                            min_training_speedup=1., quality_tolerance=.01,
                            workload=dict(model="test", shape=[16, 16], precision="fp16", batch_size=8,
                                          device="cuda:7", seed=12, data_dir="data", epochs=3, trials=2))
        self.save("request.json", self.request)
        self.save("screened.json", dict(stage="tree", stack=self.stack, results=[self.records["a"]],
                                        summary=dict(selected=[0], default_ms=3.)))
        ops = [dict(signature=k, baseline=r["baseline"], **r["recipe"]) for k, r in self.records.items()]
        self.save("operations.json", dict(operations=ops, combinations={"default": [], "predicted/25pct": [1]}))
        self.save("tree.jsonl", dict(stage="final", ranked=[[0], [], [1]],
                                     nodes=[dict(active=s, step_ms=t) for s, t in [([0], 2), ([], 3), ([1], 4)]]))
        self.spec = dict(source=str(self.source), output=str(self.output))
        self.jobs.write_text(json.dumps([self.spec]))
        self.calls = []
        self.failure = self.barrier = None

    def save(self, name, value):
        (self.source / name).write_text(json.dumps(value) + "\n")

    def child(self, cmd, *, env, stdout, stderr, pass_fds):
        out = Path(cmd[cmd.index("--output") + 1])
        lock = out.parent.parent / f".{out.parent.name}.validation.lock"
        self.assertEqual(os.fstat(pass_fds[0]).st_ino, lock.stat().st_ino)
        seed = int(cmd[cmd.index("--seed") + 1])
        candidate = "--engine-db" in cmd
        self.assertEqual(cmd[cmd.index("--device") + 1], "cuda:0")
        gpu = env["CUDA_VISIBLE_DEVICES"]
        self.assertEqual(env["OPTIMIZE_CUDNN_RUNTIME_BUILD"], "9.29.0.40")
        self.assertEqual(stdout.name, str(out.with_suffix(".log")))
        self.calls.append((out.parent, seed, candidate, gpu, cmd[:3]))
        if self.barrier:
            self.barrier.wait(timeout=10)
        if self.failure == (seed, candidate):
            return SimpleNamespace(returncode=7)
        config = dict(self.request["workload"], seed=seed, device="cuda:0")
        trial = dict(seed=seed, epochs=[dict(epoch_seconds=1 if candidate else 2)] * 3)
        data = dict(config=config, status="ok", stack=self.stack, complete_dataset=True,
                    model_fingerprint="same", optimizer="AdamW", dataset="same", task="classification",
                    metrics={"accuracy": .82}, trial_results=[trial])
        if candidate:
            row, = json.loads((out.parent / "screened.json").read_text())["results"]
            sig, engine = row["signature"], row["recipe"]["engine_id"]
            data["replay"] = dict(executions=25, errors=[], failures=0, matches={sig: dict(engine=engine, knobs={})})
            data["profile"] = dict(execution_plans=[dict(calls=1, signature=sig, engine=dict(engineId=engine))])
        out.write_text(json.dumps(data))
        return SimpleNamespace(returncode=0)

    def run_cli(self, *options, devices=("0",)):
        argv = ["--jobs", str(self.jobs), "--devices", *devices, *options]
        with (patch.dict(os.environ, CUDA_VISIBLE_DEVICES="4,6", OPTIMIZE_CUDNN_RUNTIME_BUILD="9.29.0.40"),
              patch("optimize_cudnn.replay._entries", return_value=self.records),
              patch.object(parallel.subprocess, "run", side_effect=self.child), redirect_stdout(StringIO())):
            return parallel.main(argv)

    def test_gpu_per_pair_alternates_order_taskset_and_no_duplicate_training_on_resume(self):
        self.barrier = Barrier(2)
        self.assertEqual(self.run_cli("--cores-per-device", "6", "--core-stride", "8", devices=("0", "1")), 0)
        self.assertEqual(len(self.calls), 4)
        for seed, order in [(1755, [False, True]), (1756, [True, False])]:
            calls = [c for c in self.calls if c[1] == seed]
            self.assertEqual([c[2] for c in calls], order)
            receipt = json.loads((self.output / f"{seed}-pair.json").read_text())
            self.assertEqual({c[3] for c in calls}, {receipt["gpu"]})
        self.assertEqual({c[3] for c in self.calls}, {"4", "6"})
        self.assertEqual({c[4][-1] for c in self.calls}, {"0-5", "8-13"})
        pairs = json.loads((self.output / "pairs.json").read_text())
        self.assertEqual([p["seed"] for p in pairs], [1755, 1756])
        result = json.loads((self.output / "validated.json").read_text())
        self.assertEqual(result["summary"]["status"], "accepted")
        self.assertEqual(result["summary"]["training"], pairs)
        self.assertEqual(result["results"], [self.records["a"]])
        self.calls.clear()
        self.assertEqual(self.run_cli("--resume"), 0)
        self.assertFalse(self.calls)

    def test_failed_arm_prevents_approval_and_retries_only_incomplete_pair(self):
        self.failure = (1755, True)
        with self.assertRaisesRegex(RuntimeError, "1755-candidate.log"):
            self.run_cli()
        self.assertFalse((self.output / "validated.json").exists())
        self.assertFalse((self.output / "1755-pair.json").exists())
        self.assertTrue((self.output / "1756-pair.json").exists())
        self.calls.clear()
        self.failure = None
        self.run_cli("--resume", devices=("1",))
        self.assertEqual([(c[1], c[3]) for c in self.calls], [(1755, "6"), (1755, "6")])
        self.assertTrue((self.output / "validated.json").is_file())

    def test_longest_first_and_named_selection(self):
        bigger = self.root / "large"
        self.jobs.write_text(json.dumps([self.spec, dict(self.spec, name="predicted/25pct",
                                                        output=str(bigger), priority=1.e8)]))
        self.run_cli()
        self.assertEqual([c[0] for c in self.calls], [bigger] * 4 + [self.output] * 4)
        result = json.loads((bigger / "validated.json").read_text())
        self.assertEqual(result["results"], [self.records["b"]])
        self.assertEqual(json.loads((bigger / "request.json").read_text())["finalist_name"], "predicted/25pct")

    def test_resume_rejects_changed_inputs_and_tampered_pair(self):
        self.run_cli()
        self.calls.clear()
        with self.assertRaisesRegex(ValueError, "changed"):
            self.run_cli("--resume", "--seed", "99")
        receipt = self.output / "1756-pair.json"
        receipt.write_text(json.dumps(dict(json.loads(receipt.read_text()), speedup=4)))
        with self.assertRaisesRegex(ValueError, "raw measurements"):
            self.run_cli("--resume")
        self.assertFalse(self.calls)

    def test_invalid_devices_selectors_and_concurrent_writers_fail_before_launch(self):
        with self.assertRaises(ValueError):
            self.run_cli(devices=("0", "0"))
        with (self.root / ".train.validation.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(ValueError, "Another writer"):
                self.run_cli()
        for jobs in [[self.spec, self.spec], [dict(self.spec, name="default")],
                     [dict(self.spec, name="predicted/25pct", rank=1)]]:
            self.jobs.write_text(json.dumps(jobs))
            with self.assertRaises(ValueError):
                self.run_cli()
        self.assertFalse(self.calls)
