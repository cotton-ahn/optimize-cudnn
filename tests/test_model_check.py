from collections import Counter
from contextlib import contextmanager, nullcontext
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from optimize_cudnn import model_check as check
from optimize_cudnn.benchmark import BenchmarkConfig


def row(sig):
    return dict(signature=sig, baseline={"engineId": 3}, recipe={"engine_id": 4, "knobs": {"TILE_SIZE": 1}})


def plan(sig, enabled, calls=1):
    engine = {"engineId": 3}
    if enabled:
        engine = {"engineId": 4, "knobChoices": {"CUDNN_KNOB_TYPE_TILE_SIZE": 1}}
    return dict(signature=sig, engine=engine, calls=calls)


def sample(active, sites, times):
    plans = [plan(sig, sig in active, sum(scope.values())) for sig, scope in sites.items()]
    rows = [dict(layer=layer, phase=phase, calls=1, device_us=time, operator="aten::conv", name="kernel")
            for (layer, phase), time in times.items()]
    profile = dict(cuda_kernel_visibility=True, cuda_kernel_calls=len(rows),
                   layers={name: {"calls": 1} for name, _ in times}, operation_kernels=rows)
    counts = {sig: sum(sites[sig].values()) for sig in active}
    return profile, plans, counts


class ModelCheckTests(unittest.TestCase):
    def test_alternating_pairs_and_conflicting_backward_candidates(self):
        fwd, bwd = ("block", "forward"), ("block", "backward")
        sites = {"a": Counter([bwd]), "b": Counter([bwd]), "c": Counter([fwd])}
        order = []

        def capture(active):
            order.append(active)
            return sample(active, sites, {fwd: 2 if "c" in active else 4,
                                          bwd: 5 if "a" in active else 9 if "b" in active else 10})

        report = check._paired([row(i) for i in "abcx"], sites, capture, 2, 1.2)
        a, b, c, x = report["results"]
        self.assertEqual(a["status"], "accepted")
        self.assertEqual(a["speedup"], 2.)
        self.assertEqual(b["status"], "insufficient_speedup")
        self.assertEqual(c["status"], "accepted")
        self.assertEqual(x["status"], "not_observed")
        self.assertEqual(order, [set(), {"a", "c"}, {"a", "c"}, set(), set(), {"b"}, {"b"}, set()])
        json.dumps(report, allow_nan=False)

    def test_all_same_signature_layers_are_accounted_for(self):
        first, second = ("a", "forward"), ("b", "forward")
        sites = {"x": Counter([first, second])}

        def capture(active):
            return sample(active, sites, {first: 1 if active else 10, second: 2 if active else 1})

        result, = check._paired([row("x")], sites, capture, 2, 1.05)["results"]
        self.assertEqual(result["status"], "layer_regression")
        self.assertEqual(result["baseline_us"], [11, 11])
        self.assertEqual(result["replay_us"], [3, 3])
        self.assertEqual(result["verified_executions"], 4)

    def test_plan_and_call_evidence_is_mandatory_in_every_pair(self):
        target = ("a", "backward")
        sites = {"x": Counter([target]), "other": Counter([target])}

        def run(mutator):
            def capture(active):
                profile, plans, counts = sample(active, sites, {target: 1 if active else 2})
                if active:
                    mutator(profile, plans, counts)
                return profile, plans, counts

            result, = check._paired([row("x")], sites, capture, 2, 1.05)["results"]
            return result["status"]

        self.assertEqual(run(lambda p, q, c: q[0].update(calls=2)), "replay_mismatch")
        self.assertEqual(run(lambda p, q, c: q[0]["engine"].update(knobChoices={})), "replay_mismatch")
        self.assertEqual(run(lambda p, q, c: q[1].update(engine={"engineId": 7})), "overlapping_plan_change")
        self.assertEqual(run(lambda p, q, c: c.clear()), "replay_count_mismatch")
        self.assertEqual(run(lambda p, q, c: p.update(cuda_kernel_calls=4)), "incomplete_profile")
        self.assertEqual(run(lambda p, q, c: p["layers"]["a"].update(calls=2)), "ambiguous_layer_calls")

    def test_outlier_alone_cannot_approve_a_candidate(self):
        scope = ("a", "forward")
        values = iter([1, 10, 10, 1])
        sites = {"x": Counter([scope])}

        def capture(active):
            return sample(active, sites, {scope: next(values) if active else 10})

        result, = check._paired([row("x")], sites, capture, 4, 1.05)["results"]
        self.assertEqual(result["status"], "inconsistent_pairs")

    def test_input_and_empty_session(self):
        config = BenchmarkConfig("test", (1,), 1, Path("."))
        session = Mock()
        self.assertEqual(check.check_model(session, [], config)["results"], [])
        session.set_active.assert_called_once_with(None)
        with self.assertRaises(ValueError):
            check.check_model(session, [row("x")] * 2, config)
        with self.assertRaises(ValueError):
            check.check_model(session, [], config, rounds=1)


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional CPU PyTorch test")
class TorchHookTests(unittest.TestCase):
    def test_exact_forward_and_backward_scopes_without_inplace_views(self):
        import torch
        model = torch.nn.Sequential(torch.nn.Conv2d(2, 2, 1), torch.nn.ReLU(inplace=True),
                                    torch.nn.ConvTranspose2d(2, 2, 1))
        ids = iter(("fprop", "deconv", "deconv-grad", "wgrad"))

        @contextmanager
        def capture():
            plans = []
            yield plans
            plans.append(dict(signature=next(ids), calls=1))

        with patch.object(check.native, "capture", capture), check._scoped_plans(torch, model) as locations:
            model(torch.randn(1, 2, 3, 3)).sum().backward()
        self.assertEqual(locations["fprop"], {("0", "forward"): 1})
        self.assertEqual(locations["deconv"], {("2", "forward"): 1})
        self.assertEqual(locations["deconv-grad"], {("2", "backward"): 1})
        self.assertEqual(locations["wgrad"], {("0", "backward"): 1})
        self.assertFalse(model[0]._forward_hooks or model[2]._forward_pre_hooks)

    def test_paired_steps_use_identical_state_and_input(self):
        import torch
        x = torch.randn(2, 2, 3, 3)
        batch = (x, torch.randint(0, 2, (2, 3, 3)))
        model = torch.nn.Sequential(torch.nn.Conv2d(2, 2, 1), torch.nn.BatchNorm2d(2), torch.nn.Dropout(0.2))
        workload = SimpleNamespace(model=model, task="segmentation", ignore_index=-100, train_loader=[batch],
                                   dataset="example", model_fingerprint="test")
        states, outputs = [], []
        model.register_forward_pre_hook(
            lambda mod, args: states.append([t.clone() for t in [*mod.state_dict().values(), args[0]]])
        )
        model.register_forward_hook(lambda mod, args, out: outputs.append(out.detach().clone()))
        config = BenchmarkConfig("test", (3, 3), 2, Path("."))
        session = SimpleNamespace(device=torch.device("cpu"), active=set(), count=0)
        session.set_active = lambda active: setattr(session, "active", active)
        session.execution_counts = lambda: {"x": session.count}

        @contextmanager
        def capture():
            plans = []
            yield plans
            # One forward and one backward capture in the mapping pass.
            sig = "grad" if len(states) == 3 and "x" in mapped else "x"
            mapped.add(sig)
            plans.append(plan(sig, bool(session.active)))

        def profile(_, step, data, *args):
            step(data)
            session.count += int(bool(session.active))
            return sample(session.active, {"x": Counter([("0", "forward")])},
                          {("0", "forward"): 1 if session.active else 2})[0]

        mapped = set()
        with patch.object(check, "build_workload", return_value=workload),                 patch.object(check.native, "capture", capture),                 patch.object(check.profiling, "capture_profile", profile),                 patch.object(torch.cuda, "synchronize"):
            result = check._measure(torch, session, [row("x")], config, 2, 1.05)
        self.assertEqual(result["results"][0]["status"], "accepted")
        self.assertEqual(len(states), 7)
        for state, output in zip(states, outputs):
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(state, states[0])))
            self.assertTrue(torch.equal(output, outputs[0]))

    def test_session_restored_on_failure(self):
        import torch
        config = BenchmarkConfig("test", (1,), 1, Path("."))
        session = Mock(device=torch.device("cuda:0"))
        with patch.object(torch.cuda, "device", return_value=nullcontext()), \
                patch.object(check.benchmark, "_cuda_budget", return_value=nullcontext()), \
                patch.object(check.benchmark, "_seeded", return_value=nullcontext()), \
                patch.object(check, "_measure", side_effect=RuntimeError("test")):
            with self.assertRaisesRegex(RuntimeError, "test"):
                check.check_model(session, [row("x")], config)
        session.set_active.assert_called_once_with(None)
