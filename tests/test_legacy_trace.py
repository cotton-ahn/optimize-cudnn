"""CPU fixtures for the pre-JSON cuDNN backend descriptor path."""
import json
from unittest import TestCase
from unittest.mock import patch

from optimize_cudnn import native


def recorded(base=712):
    # Raw ABI attributes captured at descriptor construction for the first
    # 24 -> 88 expansion convolution in MobileNetV3 Small.
    conv = {"100": 0, "101": 1, "106": 2, "104": [0, 0], "105": [0, 0], "102": [1, 1], "103": [1, 1]}

    def tensor(uid, dim, stride):
        return {"900": 32, "901": 2, "902": dim, "903": stride, "906": uid}

    w = tensor(119, [88, 24, 1, 1], [24, 1, 1, 1])
    x = tensor(120, [128, 24, 8, 8], [1536, 64, 8, 1])
    y = tensor(121, [128, 88, 8, 8], [5632, 64, 8, 1])
    attrs = {str(base + i): val for i, val in enumerate((1., 0., conv, w, x, y))}
    return {"legacy": attrs, "engineId": 62, "knobs": [[25, 2]]}


@patch("optimize_cudnn.replay._knob_ids", return_value={"WORKSPACE": 25})
class LegacyCaptureTests(TestCase):
    def test_shape_hash_matches_modern_backend_json(self, _):
        raw = json.dumps(recorded())
        row, = native._summarize([raw, raw])
        self.assertEqual(row["signature"], "0b64ce9a8e1a9d6fb892173034322672c3966e57a87148d4ff0af30360a5385f")
        self.assertEqual(row["calls"], 2)
        self.assertEqual(row["engine"], dict(engineId=62, knobChoices={"CUDNN_KNOB_TYPE_WORKSPACE": 2}))

    def test_directions_and_inferred_groups(self, _):
        records = []
        for base in (700, 706, 712):
            entry = recorded(base)
            entry["legacy"][str(base + 3)]["902"][1] = 12
            records.append(json.dumps(entry))
        rows = native._summarize(records)
        self.assertEqual([row["graph"]["finalizeMode"] for row in rows],
                         ["CONV_FORWARD", "CONV_BWD_DATA", "CONV_BWD_FILTER"])
        for row in rows:
            self.assertEqual(row["graph"]["nodes"][0]["groupCount"], 2)

    def test_unsupported_or_missing_attributes_never_alias_known_graph(self, _):
        invalid = []
        for attr, key, value in (("715", "902", [88, 0, 1, 1]), ("716", "907", None),
                                 ("714", "104", [1, 1]), ("717", "901", 99)):
            record = recorded()
            record["legacy"][attr][key] = value
            invalid.append(json.dumps(record))
        record = recorded()
        del record["legacy"]["716"]
        invalid.append(json.dumps(record))
        invalid.append(json.dumps(dict(recorded(), knobs=[[99, 1]])))
        self.assertEqual(native._summarize(invalid), [])


class LegacyLifetimeTests(TestCase):
    @patch.object(native, "load")
    def test_modern_versions_do_not_install_legacy_tracing(self, load):
        for version in (None, 8900, 91000, 92900):
            with native.legacy_capture(version):
                pass
        load.assert_not_called()

    @patch.object(native, "load")
    def test_releases_native_state_after_exception(self, load):
        from unittest.mock import call

        trace = load.return_value.oc_legacy_capture
        trace.return_value = 0
        with self.assertRaises(KeyboardInterrupt):
            with native.legacy_capture(90100):
                raise KeyboardInterrupt()
        self.assertEqual(trace.call_args_list, [call(1), call(0)])
        trace.reset_mock()
        trace.return_value = -1
        with self.assertRaisesRegex(RuntimeError, "overlapping"):
            with native.legacy_capture(90900):
                pass
        trace.assert_called_once_with(1)
