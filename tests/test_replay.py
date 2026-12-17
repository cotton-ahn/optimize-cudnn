"""CPU checks for database identity, the native lookup contract and CLI isolation."""
import ctypes
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from optimize_cudnn import cli, replay
from optimize_cudnn.profiles import write_json


class ReplayTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.db = self.folder / "db.json"
        self.stack = {"gpu": {"name": "gpu"}, "cudnn_build": "9.10.2.21", "driver": "580",
                      "settings": {"deterministic_algorithms": False, "cudnn_deterministic": False,
                                   "cudnn_allow_tf32": True}}
        op = dict(mode="CUDNN_CROSS_CORRELATION", mathPrec="CUDNN_DATA_FLOAT", alpha=1, beta=0,
                  pad=[0, 0], stride=[1, 1], dilation=[1, 1], X="x", dW="w", dY="y")
        descriptors = [dict(name=k, dim=[1]*4, stride=[1]*4, dataType="CUDNN_DATA_HALF") for k in "xyw"]
        self.graph = dict(finalizeMode="CONV_BWD_FILTER", nodes=[op], tensors=descriptors)
        self.sig = hashlib.sha256(json.dumps(self.graph, sort_keys=True).encode()).hexdigest()
        self.recipe = dict(engine_id=28, knobs={"STAGES": 1}, workspace_bytes=256, stack=self.stack,
                           signature=self.sig, schema_version=1, median_ms=1.)
        self.row = dict(recipe=self.recipe, signature=self.sig, status="selected", graph=self.graph,
                        baseline_ms=2., baseline={"engineId": 54}, candidates=[{"status": "ok"}])
        self.data = dict(schema_version=1, stack=self.stack, results=[self.row, {"status": "unsupported"}])
        write_json(self.db, self.data)

    def test_workspace_speed_and_duplicate_selection(self):
        self.assertFalse(replay._entries([self.db], self.stack, 1., 255))
        self.assertFalse(replay._entries([self.db], self.stack, 2.1, 256))
        second = self.folder / "other.json"
        self.recipe["median_ms"] = 0.8
        write_json(second, self.data)
        for paths in ([second, self.db], [self.db, second]):
            rows = replay._entries(paths, self.stack, 1., 256)
            self.assertEqual(rows, {self.sig: self.row})

    def test_reject_mismatch_or_invalid_rows(self):
        for key in ("driver", "gpu", "settings", "cudnn_build"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay._entries([self.db], {**self.stack, key: "changed"}, 1., 256)
        for changes in ({"knobs": {"TILE_SIZE": 0.5}}, {"workspace_bytes": -1},
                        {"stack": {}}, {"signature": "changed"}, {"median_ms": 3}, {"engine_id": -1}):
            self.row["recipe"] = {**self.recipe, **changes}
            write_json(self.db, self.data)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replay._entries([self.db], self.stack, 1., 256)

    def test_callback_requires_exact_default_and_verified_engine(self):
        obj = replay.Replay.__new__(replay.Replay)
        obj.records = {self.sig: self.row}
        obj.stack = self.stack
        obj.choices = {self.sig: [(14, 1)]}
        obj.torch = SimpleNamespace(cuda=SimpleNamespace(current_device=lambda: 0))
        obj.device = SimpleNamespace(index=0)
        obj.matches, obj.errors = {}, []
        ptr = ctypes.pointer(replay._Rule())

        def lookup(engine, verify=0):
            text = json.dumps({"operationGraph": self.graph, "engine": engine})
            return obj._lookup(text, ptr, verify)
        with patch.object(replay, "get_stack", return_value=self.stack):
            self.assertFalse(lookup({"engineId": 1}))
            self.assertTrue(lookup({"engineId": 54}))
            self.assertEqual((ptr.contents.keys[0], ptr.contents.engine, ptr.contents.workspace), (14, 28, 256))
            self.assertFalse(lookup({"engineId": 28}, 1))
            self.assertTrue(lookup({"engineId": 28, "knobChoices": {"CUDNN_KNOB_TYPE_STAGES": 1}}, 1))
            self.assertIn(self.sig, obj.matches)
            obj.device.index = 1
            self.assertFalse(lookup({"engineId": 54}))
            self.assertFalse(obj.errors)

    def test_empty_recipe_accepts_only_unset_backend_knobs_on_the_bound_graph(self):
        obj = replay.Replay.__new__(replay.Replay)
        self.recipe["knobs"] = {}
        obj.records, obj.choices = {self.sig: self.row}, {self.sig: []}
        obj.stack = self.stack
        obj.torch = SimpleNamespace(cuda=SimpleNamespace(current_device=lambda: 0))
        obj.device = SimpleNamespace(index=0)
        obj.matches, obj.errors = {}, []
        ptr = ctypes.pointer(replay._Rule())
        original = json.dumps(dict(operationGraph=self.graph, engine=self.row["baseline"]))
        with patch.object(replay, "get_stack", return_value=self.stack):
            self.assertTrue(obj._lookup(original, ptr, 0))

        def verify(knobs, engine=28, graph=None):
            actual = {"engineId": engine, "knobChoices": knobs}
            return obj._lookup(json.dumps(dict(operationGraph=graph or self.graph, engine=actual)), ptr, 1)

        unset = {"CUDNN_KNOB_TYPE_TILE_SIZE": -1, "CUDNN_KNOB_TYPE_USE_TEX": -1}
        self.assertTrue(verify({}))
        self.assertTrue(verify(unset))
        self.assertFalse(verify(dict(unset, CUDNN_KNOB_TYPE_TILE_SIZE=0)))
        self.assertFalse(verify(unset, engine=1))
        other = dict(self.graph, finalizeMode="CONV_FORWARD")
        # A second record with the same engine and workspace is still unrelated.
        obj.records[replay._signature(other)] = self.row
        self.assertFalse(verify(unset, graph=other))
        ptr.contents.count = 1
        self.assertFalse(verify(unset))
        ptr.contents.count = 0
        ptr.contents.workspace = 512
        self.assertFalse(verify(unset))
        self.assertFalse(obj.errors)

    def test_header_abi_not_frontend_enum(self):
        (self.folder / "cudnn_graph.h").write_text(
            "CUDNN_KNOB_TYPE_LDGA CUDNN_DEPRECATED_ENUM = 6, CUDNN_KNOB_TYPE_STAGES = 14,")
        with patch.object(replay.native, "_headers", return_value=[self.folder]):
            self.assertEqual(replay._knob_ids(), {"LDGA": 6, "STAGES": 14})

    def test_local_profile_is_compact_and_stack_scoped(self):
        with patch.dict("os.environ", XDG_CONFIG_HOME=str(self.folder)), patch.object(
            replay, "get_stack", return_value=self.stack
        ), patch.object(replay.native, "preload_overlay"):
            result = replay.install([self.db])
            path = Path(result["path"])
            self.assertEqual(path, replay.profile_path(self.stack))
            self.assertNotEqual(path, replay.profile_path({**self.stack, "driver": "changed"}))
            self.assertNotIn("candidates", replay._entries([path], self.stack, 1., 256)[self.sig])
            with self.assertRaises(ValueError):
                replay.install([self.db], min_speedup=3.)
            self.assertTrue(path.exists())

    def test_script_replays_without_model_arguments_and_reports_even_on_exception(self):
        path = self.folder / "train.py"
        stats = self.folder / "stats.json"
        path.write_text("raise SystemExit(17)")
        with patch.object(cli, "_enable") as start:
            start.return_value.stats.return_value = {"executions": 5, "failures": 0}
            with self.assertRaises(SystemExit) as raised:
                cli.main(["engine-run", "--engine-db", str(self.db), "--stats", str(stats), "--", str(path)])
            self.assertEqual(raised.exception.code, 17)
            self.assertEqual(json.loads(stats.read_text())["executions"], 5)
            start.return_value.close.assert_called_once()


class ReplaySelectionTests(TestCase):
    def setUp(self):
        self.a, self.b = "a" * 64, "b" * 64
        self.obj = replay.Replay.__new__(replay.Replay)
        self.obj.records = {self.a: {}, self.b: {}}
        self.selections = []

        def active(names, count):
            self.selections.append(None if count == -1 else {names[i].decode() for i in range(count)})
            return 0

        def counts(names, count, out):
            for index in range(count):
                out[index] = 3 if names[index].decode() == self.b else 0
            return 0

        self.obj.lib = SimpleNamespace(oc_replay_active=active, oc_replay_counts=counts,
                                       oc_replay=lambda callback: None)
        session = patch.object(replay, "_session", self.obj)
        session.start()
        self.addCleanup(session.stop)

    def test_empty_mask_subset_and_restore_are_distinct(self):
        subset = {self.b}
        self.obj.set_active(set())
        self.obj.set_active(subset)
        subset.clear()
        self.obj.set_active(None)
        self.assertEqual(self.selections, [set(), {self.b}, None])
        self.assertEqual(self.obj.execution_counts(), {self.a: 0, self.b: 3})

    def test_matching_is_exact_and_rejects_unknown_entries_atomically(self):
        self.obj.set_active({self.a})
        for unsupported in ({self.b, self.a[:8]}, {"c" * 64}):
            with self.assertRaisesRegex(ValueError, "ineligible"):
                self.obj.set_active(unsupported)
        with self.assertRaises(TypeError):
            self.obj.set_active(self.a)
        self.assertEqual(self.selections, [{self.a}])

    def test_closed_session_cannot_control_its_successor(self):
        self.obj.close()
        with patch.object(replay, "_session", object()):
            with self.assertRaisesRegex(RuntimeError, "closed"):
                self.obj.set_active(None)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                self.obj.execution_counts()
        self.assertEqual(self.selections, [])

    def test_native_errors_are_reported(self):
        self.obj.lib.oc_replay_active = lambda *args: -1
        self.obj.lib.oc_replay_counts = lambda *args: -1
        with self.assertRaisesRegex(RuntimeError, "selection"):
            self.obj.set_active({self.a})
        with self.assertRaisesRegex(RuntimeError, "counters"):
            self.obj.execution_counts()
