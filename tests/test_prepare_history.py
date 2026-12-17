"""Exercise history selection and publication with tiny in-memory wheels."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from examples import prepare_history as history
from examples import survey_matrix


def wheel(build, *, version=None):
    archive = BytesIO()
    with zipfile.ZipFile(archive, "w") as f:
        f.writestr(history.LIBRARY, b"test library")
        f.writestr("nvidia/cudnn/lib/libcudnn_engines_precompiled.so.9", b"engine")
        f.writestr("nvidia/cudnn/include/cudnn_graph.h", b"header")
        f.writestr(f"nvidia_cudnn_cu12-{build}.dist-info/METADATA",
                   f"Name: nvidia-cudnn-cu12\nVersion: {version or build}\n")
        f.writestr("nvidia/cudnn/../../../unexpected", b"ignored")
        f.writestr("nvidia/cudnn/__init__.py", b"raise RuntimeError")
        f.writestr("inject.pth", b"import unexpected")
    data = archive.getvalue()
    filename = f"nvidia_cudnn_cu12-{build}-py3-none-manylinux_2_27_x86_64.whl"
    metadata = dict(filename=filename, url=f"https://files.pythonhosted.org/packages/{filename}",
                    size=len(data), digests={"sha256": hashlib.sha256(data).hexdigest()})
    return metadata, data


class PrepareHistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "cache"
        self.output = self.root / "runtimes.json"
        self.python = self.root / "venv/bin/python"
        self.python.parent.mkdir(parents=True)
        self.python.symlink_to(sys.executable)
        self.options = ["--cache-dir", str(self.cache), "--output", str(self.output)]
        self.build = "9.29.0.40"
        self.one = [*self.options, "--download", "--build", self.build, "--python", f"2.14.1={self.python}"]
        self.releases, self.data = {}, {}
        mocked = patch.object(history, "urlopen", side_effect=self.urlopen)
        self.requests = mocked.start()
        self.addCleanup(mocked.stop)

    def urlopen(self, url, **kwargs):
        if url == history.INDEX:
            return BytesIO(json.dumps({"releases": self.releases}).encode())
        return BytesIO(self.data[url])

    def add_wheel(self, build, **kwargs):
        metadata, data = wheel(build, **kwargs)
        self.releases[build] = [metadata]
        self.data[metadata["url"]] = data
        return metadata

    def run_command(self, args, *, error=None):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            if error:
                with self.assertRaises(SystemExit) as result:
                    history.main(args)
                self.assertEqual(result.exception.code, 2)
                self.assertIn(error, err.getvalue())
            else:
                self.assertEqual(history.main(args), 0)
        return out.getvalue()

    def test_offline_catalog(self):
        rows = json.loads(self.run_command(self.options))
        self.assertEqual(len(rows), 46)
        self.assertEqual(Counter((r["cuda"], r["torch"]) for r in rows.values()),
                         {("12.4", "2.6.0"): 6, ("12.6", "2.7.1"): 7, ("12.6", "2.14.1"): 33})
        self.assertEqual(rows["9.1.0.70"]["torchvision"], "0.21.0")
        self.assertEqual(rows["9.5.1.17"]["torchvision"], "0.22.1")
        self.assertEqual(rows[self.build]["torchvision"], "0.29.1")
        self.assertFalse(self.output.exists() or self.cache.exists())
        self.requests.assert_not_called()

    def test_fail_before_network_for_unknown_build_missing_python_or_output_conflict(self):
        self.run_command([*self.one, "--build", "9.99.0.1"], error="Unknown cuDNN")
        self.run_command([*self.one, "--build", "9.1.0.70"], error="2.6.0")
        self.run_command([*self.one, "--output", str(self.python)], error="conflicts")
        self.requests.assert_not_called()

    def test_prepare_use_in_matrix_and_repeat(self):
        early = "9.1.0.70"
        second = self.root / "second"
        second.symlink_to(sys.executable)
        for version in (self.build, early):
            self.add_wheel(version)
        args = [*self.one, "--build", early, "--python", f"2.6.0={second}"]
        self.run_command(args)
        self.assertEqual(survey_matrix._runtimes(self.output), [
            (early, second, self.cache / early), (self.build, self.python, self.cache / self.build),
        ])
        overlay = self.cache / early
        self.assertTrue((overlay / "nvidia/cudnn/include/cudnn_graph.h").is_file())
        self.assertTrue((overlay / "nvidia/cudnn/lib/libcudnn_engines_precompiled.so.9").is_file())
        for name in ("unexpected", "__init__.py", "*.pth"):
            self.assertFalse(list(self.root.rglob(name)))
        self.data.clear()
        self.run_command(args)
        self.assertEqual(self.requests.call_count, 4)  # two indexes and two wheels
        (overlay / history.LIBRARY).write_bytes(b"damaged")
        self.run_command(args, error="failed verification")

    def test_failed_verification_has_no_partial_publication(self):
        self.output.write_text("previous manifest")
        metadata = self.add_wheel(self.build)
        metadata["digests"]["sha256"] = "0" * 64
        self.run_command(self.one, error="SHA-256 mismatch")
        self.assertEqual(list(self.cache.iterdir()), [])
        self.add_wheel(self.build, version="9.5.1.17")
        self.run_command(self.one, error="Mismatched cuDNN")
        self.assertEqual(list(self.cache.iterdir()), [])
        self.assertEqual(self.output.read_text(), "previous manifest")

    def test_reject_untrusted_or_yanked_wheel(self):
        metadata = self.add_wheel(self.build)
        metadata["url"] = "https://example.invalid/" + metadata["filename"]
        self.run_command(self.one, error="Invalid PyPI")
        metadata["yanked"] = True
        self.run_command(self.one, error="non-yanked")
        self.assertEqual(self.requests.call_count, 2)
