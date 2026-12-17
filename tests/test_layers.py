import json
from types import SimpleNamespace
import unittest

from optimize_cudnn.layers import compare_layers
from optimize_cudnn.profiling import _summarize_kernels


def event(name, parent=None, **kwargs):
    default = dict(
        name=name, cpu_parent=parent, device_type="cpu", scope=0, kernels=[],
        sequence_nr=-1, thread=1, fwd_thread=0, input_shapes=[],
    )
    return SimpleNamespace(**{**default, **kwargs})


def cuda_event(name, duration, **kwargs):
    return event(
        name, device_type="cuda", time_range=SimpleNamespace(elapsed_us=lambda: duration),
        **kwargs,
    )


def launch(name, duration):
    return SimpleNamespace(name=name, duration=duration)


class AttributionTests(unittest.TestCase):
    torch = SimpleNamespace(autograd=SimpleNamespace(DeviceType=SimpleNamespace(CPU="cpu", CUDA="cuda")))

    def test_backward_including_engine_and_forward_correlate_by_sequence_and_thread(self):
        layer = event("optimize_cudnn.layer/encoder.0")
        forward = event(
            "aten::cudnn_convolution", layer, sequence_nr=51, thread=7,
            input_shapes=[[2, 8]], input_dtypes=["float"], structured_input_strides=[[8, 1]],
            kernels=[launch("fprop", 10)],
        )
        unrelated = event("aten::mm", event("optimize_cudnn.layer/unrelated"), sequence_nr=51, thread=2)
        engine = event(
            "autograd::engine::evaluate_function: ConvolutionBackward0",
            sequence_nr=51, thread=9, fwd_thread=7,
        )
        backward = event("ConvolutionBackward0", engine, scope=1, thread=9, fwd_thread=7, sequence_nr=51)
        gradient = event("aten::convolution_backward", backward, kernels=[launch("cudnn::wgrad", 20)])
        accumulation = event("aten::add_", engine, kernels=[launch("add", 1)])
        profile = _summarize_kernels(self.torch, [forward, unrelated, engine, backward, gradient, accumulation])
        weight, output, add = profile["operation_kernels"]
        self.assertEqual([row["layer"] for row in (weight, output, add)], ["encoder.0"] * 3)
        self.assertEqual([row["phase"] for row in (weight, output, add)], ["backward", "forward", "backward"])
        self.assertEqual([item["name"] for item in profile["cudnn_kernels"]], ["cudnn::wgrad", "fprop"])
        self.assertEqual(output["input_shapes"], [[2, 8]])
        self.assertEqual(output["input_strides"], [[8, 1]])
        self.assertEqual(output["input_dtypes"], ["float"])

    def test_ambiguous_forward_sequence_is_not_guessed(self):
        forwards = [
            event("aten::mm", event(f"optimize_cudnn.layer/{layer}"), sequence_nr=1)
            for layer in ("a", "b")
        ]
        backward = event("MmBackward", scope=1, fwd_thread=1, sequence_nr=1, kernels=[launch("grad", 1)])
        record, = _summarize_kernels(self.torch, [*forwards, backward])["operation_kernels"]
        self.assertIsNone(record["layer"])
        self.assertEqual(record["phase"], "backward")

    def test_excludes_gpu_annotation_ranges_copies_and_legacy_operator_timings(self):
        profile = _summarize_kernels(self.torch, [
            event("Optimizer.step#AdamW.step", is_user_annotation=True),
            cuda_event("Optimizer.step#AdamW.step", 60),
            cuda_event("optimize_cudnn.profile_step", 100),
            cuda_event("optimize_cudnn.layer/block", 90),
            cuda_event("Memset (Device)", 1),
            cuda_event("custom", 8, activity_type="gpu_user_annotation"),
            cuda_event("my_kernel", 7),
            event("aten::x", kernels=[launch("my_kernel", 7), launch("Memcpy", 1)]),
            event("aten::y", is_legacy=True, kernels=[launch("aten::y", 1)]),
        ])
        self.assertEqual(profile["top_kernels"], [{"name": "my_kernel", "calls": 1, "device_us": 7}])
        self.assertEqual(profile["cuda_kernel_calls"], 1)
        self.assertEqual(profile["correlated_kernel_calls"], 1)
        self.assertEqual(profile["layer_kernel_calls"], 0)

    def test_full_groups_retained_beyond_top_150(self):
        launches = [launch(f"k{i}", 1) for i in range(200)]
        profile = _summarize_kernels(self.torch, [event("aten::mm", kernels=launches)])
        self.assertEqual(len(profile["operation_kernels"]), 200)
        self.assertEqual(len(profile["top_kernels"]), 40)


def kernel(name, elapsed, operator="aten::convolution_backward", shape=16):
    return {
        "name": name, "operator": operator, "layer": "features", "phase": "backward",
        "input_shapes": [[4, shape]], "cudnn": True, "calls": 1, "device_us": elapsed,
    }


def profile(*rows, stride=1):
    return {
        "status": "ok", "operation_kernels": list(rows),
        "layers": {"features": {"type": "Conv2d", "settings": {"stride": stride}}},
        "operation_kernel_group_count": len(rows),
    }


def record(*profiles, policy="default", seed=10):
    trials = [{"seed": seed + i, "profile": item} for i, item in enumerate(profiles)]
    return {
        "config": {"policy": policy}, "trial_results": trials,
        "profile": trials[-1].pop("profile"),
    }


def compare(*builds):
    stacks = {}
    ranked_stacks = []
    for number, records in enumerate(builds):
        stack = {"cudnn_build": f"9.{number}.0"}
        stacks[json.dumps(stack, separators=(",", ":"))] = records
        policies = []
        for item in records:
            trials = item["trial_results"]
            policies.append({
                "policy": item["config"]["policy"], "seeds": [t["seed"] for t in trials],
                "quality_pass": True, "trials": len(trials),
            })
        ranked_stacks.append({"stack": stack, "policies": policies})
    result = compare_layers(stacks, ranked_stacks)
    return json.loads(json.dumps(result, allow_nan=False))


class ComparisonTests(unittest.TestCase):
    def test_steps_are_summed_before_median_and_kernels_can_change(self):
        baseline = record(
            profile(kernel("a", 10), kernel("b", 3), kernel("c", 1, "aten::copy_")),
            profile(kernel("a", 1), kernel("b", 12), kernel("c", 1, "aten::copy_")),
            profile(kernel("a", 1), kernel("b", 3), kernel("c", 1, "aten::copy_")),
        )
        alternative = record(*[profile(kernel("d", 8), kernel("c", 1, "aten::copy_"))] * 3, policy="search")
        other = record(*[profile(kernel("e", 4), kernel("c", 1, "aten::copy_"))] * 3)
        report = compare([baseline, alternative], [other])
        layer, = report["layers"]
        self.assertEqual([o["median_device_us"] for o in layer["observations"]], [5, 9, 14])
        self.assertEqual([o["variant_id"] for o in layer["observations"]], [2, 1, 0])
        self.assertEqual(report["variants"][2]["cudnn_build"], "9.1.0")
        self.assertEqual(report["variants"][1]["policy"], "search")
        self.assertEqual(layer["spread_us"], 9)
        self.assertEqual(layer["seeds"], [10, 11, 12])
        self.assertEqual(layer["observations"][0]["profiled_steps"], 3)
        conv, copy = report["operations"]
        self.assertTrue(conv["kernel_set_changed"])
        self.assertFalse(copy["kernel_set_changed"])
        self.assertEqual(conv["slowest_over_fastest"], 13 / 4)
        fastest_kernel, = conv["observations"][0]["kernel_ids"]
        self.assertEqual(report["kernels"][fastest_kernel]["name"], "e")

    def test_incomplete_profiles_are_not_used_in_timing_comparisons(self):
        reference = profile(kernel("reference", 5))
        truncated = {**reference, "operation_kernel_group_count": 4}
        uncorrelated = {**reference, "cuda_kernel_calls": 3}
        failed = {"status": "error", "error": "not available"}
        report = compare([record(reference)], [record(truncated, uncorrelated, failed)])
        self.assertEqual(report["variants"][1]["incomplete_steps_excluded"], 2)
        self.assertEqual(report["variants"][1]["profiled_steps"], 0)
        self.assertIsNone(report["operations"][0]["spread_us"])

    def test_missing_profile_only_affects_its_own_seed(self):
        a = profile(kernel("a", 16))
        b = profile(kernel("b", 8))
        report = compare([record(None, a)], [record(b, b)])
        matched, unmatched = report["layers"]
        self.assertEqual(matched["seeds"], [11])
        self.assertEqual(matched["slowest_over_fastest"], 2.0)
        self.assertEqual(unmatched["seeds"], [10])
        self.assertIsNone(unmatched["slowest_over_fastest"])

    def test_shape_seed_and_layer_signature_are_respected(self):
        reference = profile(kernel("a", 3))
        changed_shape = profile(kernel("b", 2, shape=32))
        changed_layer = profile(kernel("c", 1), stride=2)
        report = compare(
            [record(reference)], [record(changed_shape)],
            [record(changed_layer)], [record(reference, seed=88)],
        )
        self.assertEqual(len(report["layers"]), 3)
        self.assertEqual(len(report["operations"]), 4)
        self.assertTrue(all(row["spread_us"] is None for row in report["operations"]))
