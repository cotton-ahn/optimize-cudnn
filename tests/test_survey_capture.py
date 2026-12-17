import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

from optimize_cudnn import survey_capture as survey


def capture(batch):
    op = dict(mode="CUDNN_CROSS_CORRELATION", mathPrec="CUDNN_DATA_FLOAT", alpha=1, beta=0,
              pad=[0, 0], stride=[1, 1], dilation=[1, 1], X="x", dW="w", dY="y")
    tensors = [
        dict(name="x", dim=[batch, 4, 3, 3], stride=[36, 9, 3, 1], dataType="CUDNN_DATA_HALF"),
        dict(name="w", dim=[6, 2, 1, 1], stride=[2, 1, 1, 1], dataType="CUDNN_DATA_HALF"),
        dict(name="y", dim=[batch, 6, 3, 3], stride=[54, 9, 3, 1], dataType="CUDNN_DATA_HALF"),
    ]
    graph = dict(finalizeMode="CONV_BWD_FILTER", tensors=tensors, nodes=[op])
    return dict(graph=graph, signature=survey._digest(graph), engine={"engineId": 3})


class SurveyTests(TestCase):
    def test_all_domains_and_modes_on_independent_graphs(self):
        cudnn = MagicMock()
        knob = SimpleNamespace(type=SimpleNamespace(name="TILE_SIZE"), min_value=2, max_value=7, stride=2)
        graphs = [MagicMock() for _ in range(3)]
        cudnn.pygraph.side_effect = graphs
        graphs[0].get_engine_count.return_value = 3
        graphs[0].get_knobs_for_engine.side_effect = [[], [knob], RuntimeError("not available")]
        for i, graph in enumerate(graphs):
            graph.get_execution_plan_count.return_value = 1
            graph.get_engine_and_knobs_at_index.return_value = (i, {})
        row = survey._survey(cudnn, capture(4))
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["cartesian"], 4)
        self.assertEqual(row["engines"][0], {"engine": 0, "domains": [], "size": 1})
        self.assertEqual(row["engines"][1], {"engine": 1, "domains": [["TILE_SIZE", 2, 7, 2]], "size": 3})
        self.assertIn("not available", row["engines"][2]["error"])
        for i, mode in enumerate(("A", "B", "FALLBACK")):
            graph = graphs[i]
            graph.create_execution_plans.assert_called_once_with([getattr(cudnn.heur_mode, mode)])
            self.assertEqual(row["heuristics"][mode], [[i, {}]])
            self.assertEqual([c.kwargs["dim"] for c in graph.tensor.call_args_list], [[4, 4, 3, 3], [4, 6, 3, 3]])
            graph.conv_wgrad.assert_called_once()
            graph.build_operation_graph.assert_called_once()
            graph.execute.assert_not_called()

    def test_mode_failure_does_not_discard_other_results(self):
        graph = MagicMock()
        graph.get_engine_count.return_value = 1
        graph.get_knobs_for_engine.return_value = []
        graph.create_execution_plans.side_effect = [None, RuntimeError("missing"), None]
        graph.get_execution_plan_count.return_value = 1
        graph.get_engine_and_knobs_at_index.return_value = (0, None)
        with patch.object(survey, "_graph", return_value=graph):
            result = survey._survey(MagicMock(), capture(3))
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["heuristics"], {"A": [[0, {}]], "B": [], "FALLBACK": [[0, {}]]})
        self.assertIn("missing", result["mode_errors"]["B"])

    def test_verify_torch_frontend_and_loaded_wheel(self):
        build = "9.10.2.21"
        loaded = dict(gpu={"name": "gpu"}, cuda="12.6", cudnn_runtime=[9, 10, 2], cudnn=91002,
                      cudnn_overlay=build, cudnn_library_paths=["/target/nvidia/cudnn/lib/libcudnn.so.9"])
        wheel = SimpleNamespace(name="nvidia-cudnn-cu12", version=build)
        cudnn = SimpleNamespace(backend_version=lambda: 91002)
        with (
            patch.object(survey, "get_stack", return_value=loaded),
            patch.object(survey, "distributions", return_value=[wheel]),
        ):
            stack, evidence = survey._evidence("cuda:0", build, cudnn)
            self.assertEqual(stack["cudnn_build"], build)
            self.assertEqual(evidence["cudnn_library_paths"], loaded["cudnn_library_paths"])
            wheel.version = "9.10.2.22"
            with self.assertRaisesRegex(RuntimeError, "Expected cuDNN"):
                survey._evidence("cuda:0", build, cudnn)
            wheel.version = build
            loaded["cudnn_library_paths"].append("/other/nvidia/cudnn/lib/libcudnn_ops.so.9")
            with self.assertRaisesRegex(RuntimeError, "one loaded"):
                survey._evidence("cuda:0", build, cudnn)


class CheckpointTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.a, self.b, self.out = [root / file for file in ("a.json", "b.json", "report.json")]
        self.a.write_text(json.dumps([capture(3)]))
        self.b.write_text(json.dumps(dict(stack={"gpu": "foreign"}, plans=[capture(3), capture(4)])))
        self.parser = argparse.ArgumentParser()
        survey.register(self.parser.add_subparsers())
        self.stack = {"gpu": "local"}
        self.evidence = {"cudnn_library_paths": ["target"]}

    def run_cli(self, *flags, verification=None):
        args = self.parser.parse_args(["survey-capture", "--inputs", str(self.a), str(self.b), "--expected-build",
                                       "9.10.2.21", "--output", str(self.out), *flags])
        with (
            patch.object(survey, "preload_overlay") as preload,
            patch.object(survey, "_modules", return_value=(MagicMock(), MagicMock())),
            patch.object(survey, "version", return_value="1.35.1"),
            patch.object(survey, "_evidence", return_value=(self.stack, self.evidence), side_effect=verification),
            redirect_stdout(StringIO()),
        ):
            code = args.handler(args)
            preload.assert_called_once_with()
            return code

    def test_resume_after_partial_line_deduplicates_exact_graphs(self):
        first, second = [dict(capture(n), status="ok", seconds=0.25) for n in (3, 4)]
        with patch.object(survey, "_survey", side_effect=[first, KeyboardInterrupt()]):
            with self.assertRaises(KeyboardInterrupt):
                self.run_cli()
        partial = self.out.with_name("report.json.partial")
        with partial.open("ab") as stream:
            stream.write(b'{"signature":')
        with patch.object(survey, "_survey", return_value=second) as worker:
            self.stack["gpu"] = "different"
            with self.assertRaisesRegex(ValueError, "checkpoint differs"):
                self.run_cli("--resume")
            self.stack["gpu"] = "local"
            self.assertEqual(self.run_cli("--resume"), 0)
            self.assertFalse(partial.exists())
            self.assertEqual(self.run_cli("--resume"), 0)
            self.assertEqual(worker.call_count, 1)
            self.assertEqual(worker.call_args.args[1], capture(4))
        report = json.loads(self.out.read_text())
        self.assertEqual(report["graphs"], [first, second])
        self.assertEqual(report["seconds"], .5)
        self.assertEqual(report["before"], self.evidence)
        self.assertEqual(report["after"], self.evidence)

    def test_mixed_runtime_disqualifies_previous_rows_on_resume(self):
        results = [dict(capture(n), status="ok", seconds=0.25) for n in (3, 4)]
        with patch.object(survey, "_survey", side_effect=results):
            with self.assertRaisesRegex(RuntimeError, "mixed"):
                self.run_cli(verification=[(self.stack, self.evidence), RuntimeError("mixed")])
            with self.assertRaisesRegex(ValueError, "failed runtime verification"):
                self.run_cli("--resume")
            self.assertFalse(self.out.exists())

    def test_invalid_input_rejected_before_importing_cuda(self):
        with patch.object(survey, "_modules") as modules:
            with self.assertRaisesRegex(ValueError, "separate output"):
                self.run_cli("--output", str(self.a))
            self.a.write_text(json.dumps([dict(capture(3), signature="bad")]))
            with self.assertRaisesRegex(ValueError, "signature"):
                self.run_cli()
            modules.assert_not_called()
