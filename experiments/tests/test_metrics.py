import math
import unittest

from symbolic_regression import CorridorConfig, MetricsEvaluator


class CorridorConfigurationTests(unittest.TestCase):
    def test_reference_and_minimum_coverage_are_validated(self):
        with self.assertRaises(ValueError):
            CorridorConfig("forecast", 1)
        for coverage in (-0.1, 1.1, math.nan, math.inf):
            with self.subTest(coverage=coverage):
                with self.assertRaises(ValueError):
                    CorridorConfig("actual", coverage)

    def test_invalid_observations_are_rejected(self):
        evaluator = MetricsEvaluator(CorridorConfig("actual", 1))
        cases = [
            ((), ()),
            ((1,), ()),
            ((math.nan,), (1,)),
            ((1,), (math.inf,)),
            (("actual",), (1,)),
            ((1,), ("prediction",)),
        ]
        for actual, predictions in cases:
            with self.subTest(actual=actual, predictions=predictions):
                with self.assertRaises(ValueError):
                    evaluator.evaluate(actual, predictions)


class RequiredMetricsTests(unittest.TestCase):
    def test_known_series_has_precomputed_metrics(self):
        result = MetricsEvaluator(CorridorConfig("actual", 1)).evaluate(
            (2, 4, 6),
            (1, 5, 4),
        )

        self.assertEqual(result.count, 3)
        self.assertEqual(result.errors, (1, -1, 2))
        self.assertAlmostEqual(result.mae, 4 / 3)
        self.assertAlmostEqual(result.mse, 2)
        self.assertAlmostEqual(result.rmse, math.sqrt(2))
        self.assertAlmostEqual(result.mape, 100 * 13 / 36)
        self.assertAlmostEqual(result.error_variance, 7 / 3)
        self.assertIsNone(result.mape_reason)
        self.assertIsNone(result.error_variance_reason)

    def test_single_observation_has_nan_sample_variance(self):
        result = MetricsEvaluator(CorridorConfig("actual", 1)).evaluate(
            (2,),
            (1,),
        )

        self.assertEqual(result.mae, 1)
        self.assertEqual(result.mse, 1)
        self.assertEqual(result.rmse, 1)
        self.assertEqual(result.mape, 50)
        self.assertTrue(math.isnan(result.error_variance))
        self.assertIn("at least two", result.error_variance_reason)

    def test_zero_actual_makes_mape_nan_without_epsilon(self):
        result = MetricsEvaluator(CorridorConfig("actual", 0.5)).evaluate(
            (0, 100),
            (0, 95),
        )

        self.assertTrue(math.isnan(result.mape))
        self.assertIn("contain zero", result.mape_reason)
        self.assertTrue(math.isnan(result.relative_errors_actual[0]))
        self.assertEqual(result.relative_errors_actual[1], 0.05)
        self.assertEqual(result.undefined_actual_count, 1)
        self.assertEqual(result.coverage_5_actual, 0.5)
        self.assertEqual(result.within_corridor, (False, True))
        self.assertTrue(result.corridor_satisfied)

    def test_zero_prediction_has_undefined_relative_error(self):
        result = MetricsEvaluator(CorridorConfig("prediction", 1)).evaluate(
            (1,),
            (0,),
        )

        self.assertTrue(math.isnan(result.relative_errors_prediction[0]))
        self.assertEqual(result.relative_errors_actual[0], 1)
        self.assertEqual(result.undefined_prediction_count, 1)
        self.assertEqual(result.undefined_corridor_count, 1)
        self.assertEqual(result.coverage_5_prediction, 0)
        self.assertEqual(result.within_corridor, (False,))
        self.assertFalse(result.corridor_satisfied)


class CorridorTests(unittest.TestCase):
    def test_exact_five_percent_boundary_is_included(self):
        result = MetricsEvaluator(CorridorConfig("actual", 1)).evaluate(
            (100,),
            (95,),
        )

        self.assertEqual(result.relative_errors_actual[0], 0.05)
        self.assertEqual(result.coverage_5_actual, 1)
        self.assertEqual(result.within_corridor, (True,))
        self.assertTrue(result.corridor_satisfied)

    def test_actual_and_prediction_references_differ(self):
        actual_result = MetricsEvaluator(
            CorridorConfig("actual", 1)
        ).evaluate((100,), (95,))
        prediction_result = MetricsEvaluator(
            CorridorConfig("prediction", 1)
        ).evaluate((100,), (95,))

        self.assertAlmostEqual(
            actual_result.relative_errors_prediction[0],
            5 / 95,
        )
        self.assertEqual(actual_result.coverage_5_actual, 1)
        self.assertEqual(actual_result.coverage_5_prediction, 0)
        self.assertTrue(actual_result.corridor_satisfied)
        self.assertEqual(prediction_result.corridor_reference, "prediction")
        self.assertEqual(prediction_result.corridor_coverage, 0)
        self.assertFalse(prediction_result.corridor_satisfied)

    def test_minimum_coverage_is_applied_without_rounding(self):
        evaluator = MetricsEvaluator(CorridorConfig("actual", 0.95))
        result = evaluator.evaluate(
            (100, 100, 100),
            (95, 95, 90),
        )

        self.assertAlmostEqual(result.corridor_coverage, 2 / 3)
        self.assertEqual(result.within_corridor, (True, True, False))
        self.assertFalse(result.corridor_satisfied)

    def test_negative_denominator_uses_absolute_value(self):
        result = MetricsEvaluator(CorridorConfig("actual", 1)).evaluate(
            (-100,),
            (-95,),
        )

        self.assertEqual(result.relative_errors_actual[0], 0.05)
        self.assertTrue(result.corridor_satisfied)

    def test_undefined_relative_errors_count_as_corridor_misses(self):
        result = MetricsEvaluator(CorridorConfig("actual", 0.5)).evaluate(
            (0, 100, 100),
            (1, 95, 90),
        )

        self.assertEqual(result.coverage_5_actual, 1 / 3)
        self.assertEqual(result.undefined_corridor_count, 1)
        self.assertEqual(result.within_corridor, (False, True, False))
        self.assertFalse(result.corridor_satisfied)


if __name__ == "__main__":
    unittest.main()
