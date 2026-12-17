from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from optimize_cudnn.frontend import PlanRecipe, autotune_plan, prepare_plan


class FrontendRecipeTests(unittest.TestCase):
    def test_recipe_round_trips_through_serializable_fields(self):
        recipe = PlanRecipe("graph:v1", {"cudnn": 91700}, "1.33.0", 4, {"SPLIT_K": 2}, "plan", 128, 0.4)
        self.assertEqual(PlanRecipe(**recipe.to_dict()), recipe)

    def test_preparation_rejects_graph_frontend_and_runtime_mismatches(self):
        runtime = {"cuda": "12.6", "cudnn": 91700}
        recipe = PlanRecipe("graph:v1", runtime, "1.33.0", 4, {}, "plan", 128, 0.4)
        for invalid in (
            replace(recipe, signature="different"),
            replace(recipe, stack={"cuda": "12.8", "cudnn": 91700}),
            replace(recipe, frontend="1.34.0"),
            replace(recipe, schema_version=99),
        ):
            with (
                self.subTest(recipe=invalid),
                patch("optimize_cudnn.frontend._modules", return_value=(None, None)),
                patch("optimize_cudnn.frontend._device_for", return_value="cuda:0"),
                patch("optimize_cudnn.frontend.get_stack", return_value=runtime),
                patch("optimize_cudnn.frontend.importlib.metadata.version", return_value="1.33.0"),
            ):
                with self.assertRaisesRegex(ValueError, "different graph or runtime"):
                    prepare_plan(SimpleNamespace(), {}, invalid, signature=recipe.signature)

    def test_tuning_rejects_invalid_tolerance_before_loading_cuda(self):
        with patch("optimize_cudnn.frontend._modules") as load_modules:
            with self.assertRaisesRegex(ValueError, "tolerances must be finite"):
                autotune_plan(None, {}, {}, signature="graph:v1", rtol=float("inf"))
            load_modules.assert_not_called()
