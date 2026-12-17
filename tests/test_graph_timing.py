from types import SimpleNamespace
import unittest

from optimize_cudnn.frontend import _graph_times


class GraphTimingTests(unittest.TestCase):
    def test_batch_capture_excludes_python_calls_between_timed_launches(self):
        log = []

        class Graph:
            def capture_begin(self):
                log.append("begin")

            def capture_end(self):
                log.append("end")

            def replay(self):
                log.append("replay")

        class Event:
            def record(self, stream):
                log.append(stream)

            def synchronize(self):
                log.append("sync")

            def elapsed_time(self, other):
                return .125

        torch = SimpleNamespace(cuda=SimpleNamespace(CUDAGraph=Graph))
        events = [(Event(), Event()) for _ in range(3)]
        for repeats, width in ((1, 8), (24, 8), (25, 9)):
            log.clear()
            samples, batch = _graph_times(torch, "time", lambda: log.append("call"), repeats, events)
            self.assertEqual(batch, width)
            self.assertEqual(samples, [.125 / width] * 3)
            self.assertEqual(log, ["begin"] + ["call"] * width + ["end", "replay"]
                             + ["time", "replay", "time"] * 3 + ["sync"])

    def test_capture_closes_on_failure(self):
        closed = []
        graph = SimpleNamespace(capture_begin=lambda: None, capture_end=lambda: closed.append(True))
        torch = SimpleNamespace(cuda=SimpleNamespace(CUDAGraph=lambda: graph))

        def fail():
            raise RuntimeError("invalid plan")

        with self.assertRaisesRegex(RuntimeError, "invalid plan"):
            _graph_times(torch, None, fail, 24, [(None, None)])
        self.assertEqual(closed, [True])
