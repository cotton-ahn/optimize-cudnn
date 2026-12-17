from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from examples import survey_matrix as matrix


class SurveyMatrixTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.python = self.root / "venv/bin/python"
        self.python.parent.mkdir(parents=True)
        self.python.symlink_to(sys.executable)
        self.lib = self.root / "overlay/nvidia/cudnn/lib"
        self.lib.mkdir(parents=True)
        (self.lib / "libcudnn.so.9").touch()
        self.config = self.root / "runtimes.json"
        self.config.write_text(json.dumps({
            "9.10.2.21": {"python": "venv/bin/python"},
            "9.29.0.40": {"python": "venv/bin/python", "overlay": "overlay"},
        }))
        self.inputs = self.root / "capture.json"
        self.inputs.touch()
        self.out = self.root / "reports"
        self.commands = []

    def child(self, command, env, **kwargs):
        self.commands.append((command, env))
        if command[1] == "-c":  # native resume runtime probe
            return SimpleNamespace(returncode=0)
        build, dest = command[-1], Path(command[-3])
        evidence = {"wheel_build": build}
        data = dict(schema_version=1, before=evidence, after=evidence, stack=dict(cudnn_build=build))
        sig = hashlib.sha256(b"{}").hexdigest()
        row = dict(status="ok", graph={}, signature=sig)
        if "survey-capture" in command:
            data.update(graphs=[row], signatures=[sig], status="ok")
        else:
            policy = command[command.index("--policy") + 1]
            info = [
                dict(model="mobilenet_v3_small", shape=[32, 32], batch_size=128, num_classes=100, plan_count=1),
                dict(model="unet", shape=[96, 96], batch_size=32, num_classes=2, plan_count=1),
            ]
            data["stack"]["settings"] = dict(cudnn_benchmark=policy == "search")
            data.update(plans=[row, row], policy=policy,
                        config=dict(synthetic=True, precision="fp16", seed=1729, workloads=info))
        dest.write_text(json.dumps(data))
        return SimpleNamespace(returncode=0)

    def run_matrix(self, *options, child=None):
        args = ["--runtimes", str(self.config), "--output-dir", str(self.out), "--inputs", str(self.inputs),
                "--devices", "0", "1", *options]
        with (patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "4,6", "OPTIMIZE_CUDNN_RUNTIME_ROOT": "/old",
                                      "LD_LIBRARY_PATH": "/old:/other"}),
              patch.object(matrix.subprocess, "run", side_effect=child or self.child),
              redirect_stdout(StringIO()), redirect_stderr(StringIO())):
            return matrix.main(args)

    def test_separate_interpreters_and_overlay_for_every_policy(self):
        self.assertEqual(self.run_matrix("--stages", "captures", "default", "search"), 0)
        self.assertEqual(len(self.commands), 6)
        for command, env in self.commands:
            self.assertEqual(command[0], str(self.python))
            self.assertEqual(env["OMP_NUM_THREADS"], "1")
            self.assertNotIn("/old", env["LD_LIBRARY_PATH"])
            if command[-1] == "9.29.0.40":
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "6")
                self.assertEqual(env["OPTIMIZE_CUDNN_RUNTIME_ROOT"], str(self.lib))
                self.assertEqual(env["LD_LIBRARY_PATH"].split(os.pathsep)[0], str(self.lib))
            else:
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "4")
                self.assertNotIn("OPTIMIZE_CUDNN_RUNTIME_ROOT", env)
        self.assertEqual(self.run_matrix(), 1)  # preserve captures without --resume
        self.assertEqual(len(self.commands), 6)

    def test_resume_revalidates_native_and_delegates_capture_identity_checks(self):
        self.assertEqual(self.run_matrix("--stages", "default"), 0)
        self.commands.clear()
        stale = self.out / "default/9.10.2.21.json"
        stale.write_text(json.dumps(dict(json.loads(stale.read_text()), policy="search")))
        self.assertEqual(self.run_matrix("--resume", "--stages", "default", "captures"), 1)
        self.assertEqual(sum(cmd[1] == "-c" for cmd, _ in self.commands), 1)
        self.assertEqual(sum("--resume" in cmd for cmd, _ in self.commands), 2)

    def test_invalid_manifest_or_devices_never_spawn_processes(self):
        for flags in (["--devices", "1", "1"], ["--devices", "2"]):
            with self.assertRaises(SystemExit):
                self.run_matrix(*flags)
        for text in ('{"../bad":{"python":"venv/bin/python"}}',
                     '{"9.10.2.21":{"python":"venv/bin/python","overlay":"missing"}}',
                     '{"9.29.0.40": {}, "9.29.0.40": {"python": "venv/bin/python"}}'):
            self.config.write_text(text)
            with self.assertRaises(SystemExit):
                self.run_matrix()
        self.assertEqual(self.commands, [])

    def test_failed_run_does_not_cancel_other_builds(self):
        def fail_one(command, **kwargs):
            if command[-1] == "9.10.2.21":
                return SimpleNamespace(returncode=12)
            return self.child(command, **kwargs)

        self.assertEqual(self.run_matrix(child=fail_one), 1)
        self.assertTrue((self.out / "captures/9.29.0.40.json").exists())
