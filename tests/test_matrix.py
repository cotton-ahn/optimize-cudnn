"""Network- and GPU-independent tests for wheel planning and runtime safety."""

import json
import os
import shutil
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from packaging.requirements import Requirement
from packaging.tags import Tag
from packaging.version import Version

from optimize_cudnn import matrix as m


class PlanningTests(unittest.TestCase):
    def test_new_cuda_channels_from_public_index(self):
        page = b'<a href="cu117/"></a><a href="cu137/"></a><a href="cu137-full/"></a>'
        with patch.object(m, "_fetch", return_value=page):
            found = m._discover_cuda()
        self.assertIn("13.7", found)
        self.assertNotIn("11.7", found)
        self.assertEqual(found, sorted(set(found), key=Version))

    def test_only_available_stable_matching_wheels(self):
        def wheel(v, extra=""):
            return f'<a href="torch-{v}-py3-none-any.whl" {extra}></a>'

        html = "".join([
            wheel("2.9.0+cu126"), wheel("2.10.0rc1+cu126"), wheel("2.10.1+cu124"),
            wheel("2.10.2+cu126", 'data-yanked="withdrawn"'),
            wheel("2.10.3+cu126", 'data-requires-python="&gt;=10"'),
        ])
        with patch.object(m, "_fetch", return_value=html.encode()):
            versions = m._torch_wheels("12.6", "torch", {Tag("py3", "none", "any")})
        self.assertEqual(list(versions), [Version("2.9.0")])

    def test_vision_requirement_and_missing_sidecar(self):
        torch = {Version("2.5.1"): "torch"}
        vision = {Version("0.20.1"): "vision"}
        with patch.object(m, "_torch_wheels", side_effect=[torch, vision] * 2), \
                patch.object(m, "_wheel_requirement", side_effect=[Requirement("torch==2.5.0"), None, None]):
            self.assertEqual(m._discover_torch_tracks("12.1", set()), [])
            self.assertEqual(m._discover_torch_tracks("12.1", set())[0]["torch"], "2.5.1")

    def test_newest_compatible_torch_per_runtime_and_bundled_dedup(self):
        tracks = [
            dict(cuda="12.8", torch="2.9.0", torchvision="0.24.0", bundled_cudnn="9.10.2.21"),
            dict(cuda="12.8", torch="2.11.0", torchvision="0.26.0", bundled_cudnn="9.19.0.56"),
            dict(cuda="12.8", torch="2.10.0", torchvision="0.25.0", bundled_cudnn="9.10.2.21"),
        ]
        wheels = dict.fromkeys(["9.19.0.56", "8.9.7.29", "9.12.0.46", "9.19.0.55"], "wheel")
        cells = m._discovered_cells("12.8", tracks, wheels, None)
        self.assertEqual([cell.cudnn for cell in cells], ["bundled", "8.9.7.29", "9.12.0.46", "9.19.0.55"])
        self.assertEqual(cells[1].status, "unavailable")
        self.assertEqual(cells[2].torch, "2.10.0")
        self.assertEqual(cells[3].torch, "2.11.0")
        self.assertEqual(cells[3].status, "candidate")
        self.assertEqual(m._discovered_cells("12.8", tracks, wheels, ["9.30.0.1"])[0].status, "unavailable")

    def test_missing_vision_preserves_requested_releases(self):
        requested = ["9.25.1.1", "9.29.0.40"]
        cells = m._discovered_cells("13.5", [], {}, requested)
        self.assertEqual([cell.cudnn for cell in cells], requested)
        self.assertTrue(all(cell.status == "unavailable" for cell in cells))

    def test_snapshot_also_selects_newest_compatible_older_build(self):
        cells = m.build_matrix(cuda=["12.9"], cudnn=["9.10.2.21", "bundled"])
        self.assertEqual([cell.torch for cell in cells], ["2.10.0", "2.13.0"])
        self.assertTrue(all(cell.status == "candidate" for cell in cells))
        pair = m.build_matrix(cuda=["13.2"], cudnn=["9.24.0.43", "9.26.1.1"])
        self.assertEqual([cell.torch for cell in pair], ["2.14.1", "2.15.0"])

    def test_invalid_releases_and_driver_floor(self):
        for bad in ["9", "9.2", "outside", "9.2.0.dev1"]:
            with self.assertRaises(ValueError):
                m.build_matrix(cuda=["12.6"], cudnn=[bad])
        cell = m.build_matrix(cuda=["13.2"], cudnn=["9.28.1.4"])[0]
        with TemporaryDirectory() as root, patch.object(m, "_active_driver", return_value="580.196.07"), \
                patch.object(m, "_prepare_track") as prepare:
            rows = m.run_matrix([cell], output_dir=Path(root), environment_dir=Path(root),
                                package="example", benchmark_args=[])
            self.assertEqual(rows[0]["status"], "unsupported_driver")
            prepare.assert_not_called()


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.cell = m.build_matrix(cuda=["12.6"], cudnn=["9.29.0.40"])[0]
        self.libraries = self.root / "nvidia/cudnn/lib"
        self.libraries.mkdir(parents=True)
        self.library = self.libraries / "libcudnn.so.9"
        self.library.touch()
        self.stack = dict(torch="2.14.1+cu126", cuda="12.6", cudnn_runtime=[9, 29, 0],
                          cudnn_overlay="9.29.0.40", cudnn_package="9.29.0.40",
                          cudnn_library_paths=[str(self.library)])

    def test_environment_removes_library_and_pip_overrides(self):
        with patch.dict(os.environ, {"LD_PRELOAD": "other.so", "PYTHONPATH": "/stale",
                                    "CUDA_VISIBLE_DEVICES": "2,3", "PIP_TARGET": "/host/site",
                                    "OPTIMIZE_CUDNN_RUNTIME_ROOT": "/host/lib",
                                    "PYTORCH_SKIP_CUDNN_COMPATIBILITY_CHECK": "1"}, clear=True):
            env = m._environment()
        self.assertEqual(env, {"CUDA_VISIBLE_DEVICES": "2,3", "PYTHONNOUSERSITE": "1",
                               "PYTHONDONTWRITEBYTECODE": "1"})

    def test_copied_venv_keeps_source_intact_and_metadata_with_bundled_libs(self):
        # Model the directory layout without installing a Python environment.
        source = self.root / "source"
        python = source / "bin/python"
        python.parent.mkdir(parents=True)
        python.touch(mode=0o700)
        site = source / "site-packages"
        (site / "nvidia/cudnn/lib").mkdir(parents=True)
        (site / "nvidia/cudnn/lib/libcudnn.so.9").touch()
        cell = replace(self.cell, source_python=str(python))
        info = "nvidia_cudnn_cu12-9.10.2.21.dist-info"
        (site / info).mkdir()
        (site / info / "METADATA").write_text("Name: nvidia-cudnn-cu12\nVersion: 9.10.2.21\n")

        def copy(command, env, log):
            self.assertEqual(command[0], "cp")
            shutil.copytree(command[-2], command[-1])

        def query(command, **kwargs):
            target = Path(command[0]).parents[1] / "site-packages"
            metadata = dict(path=str(target), metadata=str(target / info), version=cell.bundled_cudnn)
            return SimpleNamespace(returncode=0, stdout=json.dumps(metadata))

        with patch.object(m, "_run", side_effect=copy), patch.object(m, "_detach_external_site"), \
                patch.object(m.subprocess, "check_output", side_effect=[str(source), "freeze"]), \
                patch.object(m.subprocess, "run", side_effect=query):
            arguments = (cell, self.root / "cache", "optimize-cudnn", {}, self.root / "log", True, "test")
            track = m._prepare_track(*arguments)
            self.assertEqual(track, m._prepare_track(*arguments))
        self.assertTrue(m._has_cudnn(site))
        self.assertTrue((site / info / "METADATA").is_file())
        self.assertFalse(m._has_cudnn(Path(track["site"])))
        self.assertTrue(m._has_cudnn(Path(track["bundled"])))
        self.assertTrue((Path(track["bundled"]) / info / "METADATA").is_file())
        self.assertTrue((Path(track["tool"]) / "optimize_cudnn/matrix.py").is_file())

    def test_stale_or_external_cache_marker_never_reused(self):
        cache = self.root / "cache"
        cache.mkdir()
        with patch.object(m, "_key", return_value="test"):
            runtime_dir = cache / "cudnn-test"
            runtime_dir.mkdir()
            marker = runtime_dir / "ready.json"
            for value in ["{", json.dumps({"root": str(self.root)}),
                          json.dumps({"root": str(runtime_dir / "deleted")})]:
                marker.write_text(value)
                with self.assertRaisesRegex(RuntimeError, "Offline"):
                    m._prepare_runtime(self.cell, {}, cache, {}, self.root / "log", True)

    def test_runtime_observes_mapped_cuda_instead_of_compile_label(self):
        def version(pointer):
            pointer._obj.value = 12060
            return 0

        runtime = SimpleNamespace(cudaRuntimeGetVersion=version)
        with patch.object(m, "_mapped_paths", return_value={Path("libcudart.so.12")}), \
                patch.object(m.ctypes, "CDLL", return_value=runtime):
            self.assertEqual(m._cuda_runtime("12.6"), {"libcudart.so.12": "12.6"})
            with self.assertRaisesRegex(RuntimeError, "Expected CUDA"):
                m._cuda_runtime("12.8")

    def test_worker_checks_full_build_even_for_bundled_libraries(self):
        cell = m.build_matrix(cuda=["12.6"], cudnn=["bundled"])[0]
        request = self.root / "request.json"
        m._json_write(request, {"runtime": asdict(cell), "libraries": str(self.libraries)})
        torch = SimpleNamespace(__version__="2.14.1+cu126", version=SimpleNamespace(cuda="12.6"),
                                cuda=SimpleNamespace(is_available=lambda: True),
                                backends=SimpleNamespace(cudnn=SimpleNamespace(version=lambda: 91002)))
        vision = SimpleNamespace(__version__="0.29.1+cu126")
        wrong = SimpleNamespace(name="nvidia-cudnn-cu12", version="9.10.2.22")
        with patch.dict("sys.modules", {"torch": torch, "torchvision": vision}), \
                patch.object(m, "distributions", return_value=[wrong]), \
                self.assertRaisesRegex(RuntimeError, "wheel metadata"):
            m._worker(request)

    def test_verify_suite_rejects_mixed_library_paths_and_wrong_build(self):
        result = self.root / "result.json"
        m._json_write(result, dict(status="ok", stack=self.stack))
        self.assertEqual(m._verify_results([result], self.cell, self.libraries), {"ok": 1})
        for change in [{"cudnn_library_paths": [str(self.library), "/other/libcudnn_graph.so.9"]},
                       {"cudnn_package": "9.29.0.41"}, {"cudnn_runtime": [9, 28, 1]},
                       {"cudnn_overlay": None}, {"cuda": "12.8"}]:
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                m._json_write(result, dict(status="ok", stack={**self.stack, **change}))
                m._verify_results([result], self.cell, self.libraries)

    def test_malformed_output_is_quarantined_without_erasing_evidence(self):
        output = self.root / "result.json"
        output.write_text("{")
        m._invalidate_results([output], "invalid output")
        self.assertEqual(json.loads(output.read_text())["status"], "invalid_runtime")
        self.assertEqual(output.with_suffix(".json.invalid").read_text(), "{")


class ResumeTests(unittest.TestCase):
    """Simulate the isolated worker with actual checkpoint and result files."""

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.environment = self.root / "env"
        self.cells = m.build_matrix(cuda=["12.6"], cudnn=["bundled", "9.21.0.82", "9.29.0.40"])
        self.calls = []
        self.outcomes = {}
        self.arguments = dict(output_dir=self.root, environment_dir=self.environment,
                              package="example", benchmark_args=["--model", "vit_tiny"])
        for name, behavior in [
            ("_active_driver", {"return_value": "580.196.07"}),
            ("_prepare_track", {"side_effect": self._prepare}),
            ("_prepare_runtime", {"side_effect": self._runtime}),
            ("_run", {"side_effect": self._worker}),
        ]:
            patched = patch.object(m, name, **behavior)
            patched.start()
            self.addCleanup(patched.stop)

    def _prepare(self, cell, directory, *args, native_headers=False):
        site = directory / "site"
        site.mkdir(exist_ok=True)
        python = directory / "python"
        python.touch(mode=0o700)
        requirements = directory / "requirements.txt"
        requirements.write_text("torch==2.14.1+cu126\n")
        return {"python": str(python), "site": str(site), "requirements": str(requirements)}

    def _runtime(self, cell, track, directory, *args):
        root = directory / cell.expected_cudnn
        libraries = root / "nvidia/cudnn/lib"
        libraries.mkdir(parents=True, exist_ok=True)
        (libraries / "libcudnn.so.9").touch()
        return root

    def _worker(self, command, env, log):
        request = json.loads(Path(command[-1]).read_text())
        cell = m.MatrixCell(**request["runtime"])
        self.calls.append(cell.cudnn)
        status = self.outcomes.get(cell.cudnn, "ok")
        log.write_text(status)
        if status == "interrupt":
            raise KeyboardInterrupt
        build = cell.expected_cudnn
        mapped = [str(Path(request["libraries"]) / "libcudnn.so.9")]
        stack = dict(torch=cell.torch, cuda=cell.cuda, cudnn_runtime=list(m._release(build)[:3]),
                     cudnn_overlay=build, cudnn_library_paths=mapped)
        m._json_write(Path(request["record"]), dict(
            torch=cell.torch, torchvision=cell.torchvision, cuda=cell.cuda,
            cudnn=build, cudnn_paths=mapped, cuda_runtimes={}, verification="verified",
        ))
        target = Path(request["arguments"][-1])
        if request["arguments"][0] == "suite":
            target.mkdir()
            m._json_write(target / "first.json", {"status": "ok", "stack": stack})
            target = target / "second.json"
        m._json_write(target, {"status": status, "stack": stack})

    def test_resume_reuses_verified_cell_and_retries_failures_and_interruption(self):
        self.outcomes = {"9.21.0.82": "error", "9.29.0.40": "interrupt"}
        with self.assertRaises(KeyboardInterrupt):
            m.run_matrix(self.cells, **self.arguments)
        manifest, = self.root.glob("matrix-*/manifest.json")
        previous = manifest.read_bytes()
        rows = json.loads(previous)
        self.assertEqual([row["status"] for row in rows], ["complete", "benchmark_failed", "running"])
        self.outcomes.clear()
        self.calls.clear()
        resumed = m.run_matrix(self.cells, resume=manifest, **self.arguments)
        self.assertEqual(self.calls, ["9.21.0.82", "9.29.0.40"])
        self.assertEqual(rows[0], resumed[0])
        self.assertEqual([r["status"] for r in resumed], ["complete"] * 3)
        self.assertEqual((manifest.parent / "2/run.log").read_text(), "error")
        self.assertEqual((manifest.parent / "3/run.log").read_text(), "interrupt")
        self.assertEqual(Path(resumed[1]["result"]).parent.name, "2-attempt-2")
        self.assertEqual(Path(resumed[2]["result"]).parent.name, "3-attempt-2")
        backup, = manifest.parent.glob("manifest-*.previous")
        self.assertEqual(backup.read_bytes(), previous)
        self.calls.clear()
        self.assertEqual(m.run_matrix(self.cells, resume=manifest, **self.arguments), resumed)
        self.assertEqual(self.calls, [])

    def test_matching_prefix_resumes_and_preserves_unrecorded_attempts(self):
        rows = m.run_matrix(self.cells, **self.arguments)
        manifest = Path(rows[0]["manifest"])
        m._json_write(manifest, rows[:1])
        self.calls.clear()
        resumed = m.run_matrix(self.cells, resume=manifest, **self.arguments)
        self.assertEqual(self.calls, ["9.21.0.82", "9.29.0.40"])
        self.assertTrue(Path(rows[1]["result"]).is_file())
        self.assertNotEqual(resumed[1]["result"], rows[1]["result"])

    def test_resume_rejects_mismatches_before_touching_evidence(self):
        rows = m.run_matrix(self.cells, **self.arguments)
        manifest = Path(rows[0]["manifest"])
        self.calls.clear()
        for change in [
            {"cells": self.cells[::-1]}, {"cells": self.cells[:2]}, {"suite": True},
            {"benchmark_args": ["--epochs", "20"]}, {"package": "different"},
            {"output_dir": self.root / "other"},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                m.run_matrix(resume=manifest, **{"cells": self.cells, **self.arguments, **change})
        for key in ("tool_revision", "driver", "torch", "cell", "selection_sha256"):
            m._json_write(manifest, [rows[0], {**rows[1], key: "different"}])
            with self.subTest(key=key), self.assertRaises(ValueError):
                m.run_matrix(self.cells, resume=manifest, **self.arguments)
        self.assertEqual(self.calls, [])
        self.assertEqual(list(manifest.parent.glob("manifest-*.previous")), [])

    def test_partial_missing_and_modified_suite_results_are_retried(self):
        self.outcomes = {"bundled": "error"}
        rows = m.run_matrix(self.cells, suite=True, **self.arguments)
        self.assertEqual(rows[0]["status"], "partial")
        (Path(rows[1]["result"]) / "first.json").unlink()
        result = Path(rows[2]["result"]) / "second.json"
        result.write_text(result.read_text() + " ")
        self.calls.clear()
        self.outcomes.clear()
        resumed = m.run_matrix(self.cells, suite=True, resume=Path(rows[0]["manifest"]), **self.arguments)
        self.assertEqual(self.calls, [c.cudnn for c in self.cells])
        self.assertTrue(all(row["status"] == "complete" for row in resumed))

    def test_missing_launcher_retries_in_new_directory(self):
        row, = m.run_matrix(self.cells[:1], **self.arguments)
        Path(row["launch"]["python"]).unlink()
        resumed, = m.run_matrix(self.cells[:1], resume=Path(row["manifest"]), **self.arguments)
        self.assertEqual(self.calls, ["bundled", "bundled"])
        self.assertNotEqual(row["result"], resumed["result"])
        self.assertTrue(Path(row["result"]).is_file())

    def test_revision_includes_python_and_native_source(self):
        native = self.root / "native.py"
        cpp = self.root / "heuristics.cpp"
        with patch.object(m, "__file__", str(self.root / "matrix.py")):
            first = m._tool_revision()
            native.write_text("# example")
            second = m._tool_revision()
            cpp.write_text("// example")
            third = m._tool_revision()
            self.assertEqual(len({first, second, third}), 3)

    def test_user_script_profile_flag_does_not_select_worker_profile(self):
        request = self.root / "request.json"
        m._json_write(request, {"arguments": ["run", "--", "script.py", "--profile-file", "private.json"]})
        with patch("optimize_cudnn.profiles.read_profile", side_effect=ValueError("stop")) as read, \
                self.assertRaisesRegex(ValueError, "stop"):
            m._worker(request)
        read.assert_called_once_with(None)
