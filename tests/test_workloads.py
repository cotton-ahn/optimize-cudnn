"""Exercise the workload protocol on CPU with generated local fixtures."""

from importlib.util import find_spec
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from optimize_cudnn.workloads import (
    DEFAULT_BATCH_SIZES,
    DEFAULT_SHAPES,
    Workload,
    build_workload,
    validate_shape,
)


class GridTests(unittest.TestCase):
    def test_default_grids_match_and_are_valid(self):
        self.assertEqual(DEFAULT_SHAPES.keys(), DEFAULT_BATCH_SIZES.keys())
        for model, shapes in DEFAULT_SHAPES.items():
            self.assertGreater(min(DEFAULT_BATCH_SIZES[model]), 0)
            for shape in shapes:
                validate_shape(model, shape)

    def test_invalid_geometry_rejected_before_download(self):
        cases = (("vit_tiny", (16, 18)), ("unet", (7, 8)), ("gpt_small", (32, 32)))
        for model, shape in cases:
            with self.subTest(model=model), self.assertRaises(ValueError):
                build_workload(model, shape, 2, Path("missing"), 7)


@unittest.skipUnless(
    all(find_spec(package) for package in ("numpy", "PIL", "filelock", "torch")),
    "install the bench extra for workload tests",
)
class WorkloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    @unittest.skipUnless(find_spec("torchvision"), "install torchvision for CIFAR-100 workloads")
    def test_classifiers_share_resized_splits_and_produce_100_logits(self):
        import torch
        from PIL import Image

        raw = self.root / "cifar-100-python"
        raw.mkdir()
        for split in ("train", "test", "meta"):
            (raw / split).touch()

        class ExampleCifar:
            def __init__(self, root, train):
                self.label = 12 if train else 74

            def __getitem__(self, index):
                return Image.new("RGB", (32, 32), (0, 100, 255)), self.label

        fingerprints = set()
        datasets = set()
        with patch("torchvision.datasets.CIFAR100", ExampleCifar):
            for name in ("resnet18", "mobilenet_v3_small", "vit_tiny"):
                with self.subTest(model=name):
                    workload = build_workload(name, (32, 40), 2, self.root, 7, train_limit=2, eval_limit=2)
                    self.assertFalse(workload.complete_dataset)
                    fingerprints.add(workload.model_fingerprint)
                    datasets.add(workload.dataset)
                    images, targets = next(iter(workload.train_loader))
                    self.assertEqual(images.shape, (2, 3, 32, 40))
                    self.assertEqual(targets.tolist(), [12, 12])
                    self.assertEqual(next(iter(workload.eval_loader))[1].tolist(), [74, 74])
                    logits = workload.model(images)
                    self.assertEqual(logits.shape, (2, 100))
                    torch.nn.functional.cross_entropy(logits, targets).backward()
                    self.assertIsNotNone(next(workload.model.parameters()).grad)
        self.assertEqual(len(fingerprints), 3)
        self.assertEqual(len(datasets), 1)

    def _pets(self):
        from PIL import Image

        annotations = self.root / "annotations"
        (annotations / "trimaps").mkdir(parents=True)
        (self.root / "images").mkdir()
        for split, name in (("trainval", "a"), ("test", "b")):
            (annotations / f"{split}.txt").write_text(f"{name} 1 1 1\n")
            Image.new("RGB", (3, 1), (20, 40, 60)).save(self.root / "images" / f"{name}.jpg")
            Image.frombytes("L", (3, 1), bytes([1, 2, 3])).save(annotations / "trimaps" / f"{name}.png")

    def test_unet_prepares_both_splits_before_iteration_and_reuses_cache(self):
        import torch

        self._pets()
        workload = build_workload("unet", (9, 15), 1, self.root, 11)
        self.assertFalse(workload.complete_dataset)
        self.assertEqual(workload.ignore_index, 255)
        with patch("PIL.Image.Image.resize", side_effect=AssertionError("late resize")):
            for loader in (workload.train_loader, workload.eval_loader):
                images, masks = next(iter(loader))
                self.assertEqual(images.shape, (1, 3, 9, 15))
                self.assertEqual(masks.shape, (1, 9, 15))
                self.assertEqual(masks[0, 0].tolist(), [1] * 5 + [0] * 5 + [255] * 5)
                self.assertEqual(masks.dtype, torch.int64)
                self.assertEqual(workload.model(images).shape, (1, 2, 9, 15))
            another = build_workload("unet", (9, 15), 1, self.root, 12)
        self.assertEqual(another.dataset, workload.dataset)
        self.assertEqual(another.model_fingerprint, workload.model_fingerprint)
        self.assertFalse(torch.equal(next(another.model.parameters()), next(workload.model.parameters())))

    def test_duplicate_or_overlapping_pet_ids_are_rejected(self):
        self._pets()
        for rows, message in (("a\n", "overlap"), ("b\nb\n", "Duplicate")):
            (self.root / "annotations" / "test.txt").write_text(rows)
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, message):
                build_workload("unet", (9, 15), 1, self.root, 11)

    def test_language_vocabulary_uses_only_train_and_targets_are_shifted(self):
        import torch

        (self.root / "wiki.train.tokens").write_text("a b a b a b\n")
        test_path = self.root / "wiki.test.tokens"
        test_path.write_text("unseen a b\n")
        workload = build_workload("gpt_small", (3,), 2, self.root, 7)
        self.assertFalse(workload.complete_dataset)
        self.assertEqual(workload.num_classes, 4)
        inputs, targets = next(iter(workload.eval_loader))
        self.assertEqual(inputs.tolist(), [[0, 2, 3]])
        self.assertEqual(targets.tolist(), [[2, 3, 1]])
        training = workload.train_loader.dataset
        self.assertEqual(len(training), 2)
        with self.assertRaises(IndexError):
            training[len(training)]
        # Alter only a future token. The previous predictions must be identical.
        workload.model.eval()
        with torch.no_grad():
            logits = workload.model(torch.tensor([[0, 2, 3], [0, 2, 0]]))
        torch.testing.assert_close(logits[0, :2], logits[1, :2])
        test_path.write_text("a b a b a b\n")
        with self.assertRaisesRegex(ValueError, "identical"):
            build_workload("gpt_small", (3,), 2, self.root, 7)

    def test_plugin_identity_and_subset_flags(self):
        import torch

        module = types.ModuleType("example_model")
        loader = torch.utils.data.DataLoader([(torch.zeros(3), 0)])
        fields = {"dataset": "split-v1"}
        module.build = lambda **kw: Workload(
            torch.nn.Linear(kw["shape"][0], 2), loader, loader, "classification", **fields
        )
        with patch.dict(sys.modules, {module.__name__: module}):
            def build(width=3, **kwargs):
                return build_workload("example_model:build", (width,), 1, self.root, 11, **kwargs)

            original = build()
            self.assertTrue(original.complete_dataset)
            self.assertEqual(original.model_fingerprint, build().model_fingerprint)
            self.assertNotEqual(original.model_fingerprint, build(width=4).model_fingerprint)
            self.assertFalse(build(train_limit=1).complete_dataset)
            fields["model_fingerprint"] = "custom-graph-v1"
            self.assertEqual(build().model_fingerprint, "custom-graph-v1")
            fields.clear()
            self.assertFalse(build().complete_dataset)

    def test_segmentation_metric_ignores_ambiguous_pixels(self):
        import torch
        from optimize_cudnn.benchmark import _evaluate

        logits = torch.tensor([[[[1., 1., 1., 0.]], [[0., 0., 0., 1.]]]])
        targets = torch.tensor([[[0, 1, 255, 1]]])
        loader = [(logits, targets)]
        workload = Workload(torch.nn.Identity(), loader, loader, "segmentation", 255, 2)
        result = _evaluate(torch, workload, torch.device("cpu"), "fp32")
        self.assertEqual(result["labeled_elements"], 3)
        self.assertAlmostEqual(result["pixel_accuracy"], 2 / 3)
        self.assertAlmostEqual(result["mean_iou"], 0.5)
