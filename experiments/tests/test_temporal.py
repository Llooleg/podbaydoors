import math
import unittest
from unittest.mock import patch

from symbolic_regression import (
    CorridorConfig,
    GPConfig,
    MetricsEvaluator,
    OptimizationConfig,
    ParameterOptimizer,
    TemporalSearch,
    TimeSplit,
    TreeGeneratorConfig,
    aggregate_metrics,
    make_time_splits,
)


def make_tree_config():
    return TreeGeneratorConfig(
        variables=("x",),
        min_depth=1,
        max_depth=3,
        max_nodes=7,
        unary_functions=("neg",),
        binary_operators=("add", "sub", "mul"),
        include_power=False,
        variable_probability=1.0,
        parameter_probability=0.0,
        leaf_probability=0.35,
        constant_lower=-10.0,
        constant_upper=10.0,
    )


def make_gp_config():
    return GPConfig(
        population_size=6,
        generations=0,
        seed=29,
        elite_size=1,
        max_parameters=2,
        crossover_probability=0.4,
        point_mutation_probability=0.2,
        subtree_mutation_probability=0.25,
        parameter_mutation_probability=0.15,
        tournament_size=2,
        max_initialization_attempts=200,
        max_generation_attempts=100,
        parameter_mutation_scale=0.15,
        max_operator_attempts=20,
        node_weight=1.0,
        parameter_weight=0.5,
        nonlinear_parameter_weight=1.0,
        minimum_relative_rmse_improvement=0.0,
        rmse_tolerance=1e-12,
    )


def make_search(splits=None):
    if splits is None:
        splits = make_time_splits(
            observation_count=9,
            initial_train_size=5,
            validation_size=2,
            step_size=2,
        )
    return TemporalSearch(
        splits=splits,
        generator_config=make_tree_config(),
        config=make_gp_config(),
        optimization_config=OptimizationConfig(max_evaluations=80),
        corridor_config=CorridorConfig(
            reference="actual",
            minimum_coverage=1.0,
        ),
    )


def synthetic_data():
    x_values = tuple(range(-2, 7))
    rows = tuple({"x": value} for value in x_values)
    targets = tuple(2 * value + 1 for value in x_values)
    return rows, targets


def find_linear_candidate(result):
    matches = [
        candidate
        for candidate in result.candidates
        if set(candidate.source.expression.parameters())
        == {"baseline_intercept", "baseline_coefficient_0"}
    ]
    if len(matches) != 1:
        raise AssertionError("expected one mandatory linear structure")
    return matches[0]


class TimeSplitTests(unittest.TestCase):
    def test_expanding_and_fixed_training_windows(self):
        expanding = make_time_splits(12, 4, 2, 2)
        indices = tuple(
            (
                split.train_start,
                split.train_end,
                split.validation_start,
                split.validation_end,
            )
            for split in expanding
        )
        self.assertEqual(
            indices,
            (
                (0, 4, 4, 6),
                (0, 6, 6, 8),
                (0, 8, 8, 10),
                (0, 10, 10, 12),
            ),
        )

        fixed = make_time_splits(12, 4, 2, 2, train_window_size=3)
        self.assertEqual(
            tuple(split.train_start for split in fixed),
            (1, 3, 5, 7),
        )
        self.assertTrue(all(split.train_size == 3 for split in fixed))

    def test_invalid_or_incomplete_windows_are_rejected(self):
        cases = (
            (-1, 2, 2, 3),
            (1, 1, 2, 3),
            (0, 3, 2, 4),
            (0, 2, 2, 2),
            (0.0, 2, 2, 3),
        )
        for arguments in cases:
            with self.subTest(arguments=arguments):
                with self.assertRaises(ValueError):
                    TimeSplit(*arguments)
        with self.assertRaises(ValueError):
            TimeSplit(0, 2, 2, 4).validate_total(3)
        with self.assertRaises(ValueError):
            make_time_splits(5, 4, 1, 1)
        with self.assertRaises(ValueError):
            make_time_splits(10, 0, 2, 2)
        with self.assertRaises(ValueError):
            make_time_splits(10, 4, 0, 2)
        with self.assertRaises(ValueError):
            make_time_splits(10, 4, 2, 0)
        with self.assertRaises(ValueError):
            make_search(
                make_time_splits(12, 4, 2, 2)[:1]
            )


class AggregateMetricTests(unittest.TestCase):
    def setUp(self):
        self.evaluator = MetricsEvaluator(
            CorridorConfig(reference="actual", minimum_coverage=0.5)
        )

    def test_mean_and_sample_standard_deviation(self):
        first = self.evaluator.evaluate((1, 1), (0, 0))
        second = self.evaluator.evaluate((3, 3), (0, 0))

        result = aggregate_metrics((first, second))

        self.assertAlmostEqual(result.mae.mean, 2)
        self.assertAlmostEqual(result.mae.standard_deviation, math.sqrt(2))
        self.assertAlmostEqual(result.mse.mean, 5)
        self.assertAlmostEqual(result.rmse.mean, 2)
        self.assertAlmostEqual(result.mape.mean, 100)
        self.assertAlmostEqual(result.mape.standard_deviation, 0)
        self.assertEqual(result.mae.split_count, 2)
        self.assertIsNone(result.mae.reason)

    def test_undefined_mape_is_not_hidden(self):
        zero_actual = self.evaluator.evaluate((0, 1), (0, 1))
        nonzero_actual = self.evaluator.evaluate((1, 1), (1, 1))

        result = aggregate_metrics((zero_actual, nonzero_actual))

        self.assertTrue(math.isnan(result.mape.mean))
        self.assertTrue(math.isnan(result.mape.standard_deviation))
        self.assertEqual(result.mape.reason, "undefined on at least one split")
        self.assertEqual(result.rmse.mean, 0)
        with self.assertRaises(ValueError):
            aggregate_metrics((nonzero_actual,))


class TemporalSearchTests(unittest.TestCase):
    def test_candidates_are_reevaluated_on_every_split(self):
        result = make_search().run(*synthetic_data())

        self.assertEqual(len(result.split_results), 2)
        self.assertTrue(result.candidates)
        linear = find_linear_candidate(result)
        self.assertTrue(linear.valid_on_all_splits)
        self.assertTrue(linear.all_splits_corridor_satisfied)
        self.assertIsNotNone(linear.metrics)
        self.assertEqual(len(linear.evaluations), 2)
        self.assertEqual(result.selection_status, "selected")
        self.assertEqual(result.selected_candidate, linear)
        self.assertEqual(result.best_candidate, linear)
        self.assertIn(linear, result.pareto_front)
        self.assertTrue(result.selected_candidate.corridor_satisfied)

        rmse_values = []
        for index, evaluation in enumerate(linear.evaluations):
            candidate = evaluation.candidate
            self.assertIsNotNone(candidate)
            split = result.split_results[index].split
            self.assertEqual(candidate.train_metrics.count, split.train_size)
            self.assertEqual(
                candidate.validation_metrics.count,
                split.validation_size,
            )
            parameters = candidate.expression.parameters()
            self.assertAlmostEqual(
                parameters["baseline_coefficient_0"].value,
                2,
                places=8,
            )
            self.assertAlmostEqual(
                parameters["baseline_intercept"].value,
                1,
                places=8,
            )
            rmse_values.append(candidate.validation_metrics.rmse)

        expected_mean = math.fsum(rmse_values) / 2
        expected_std = math.sqrt(
            math.fsum((value - expected_mean) ** 2 for value in rmse_values)
        )
        self.assertAlmostEqual(linear.metrics.rmse.mean, expected_mean)
        self.assertAlmostEqual(
            linear.metrics.rmse.standard_deviation,
            expected_std,
        )

    def test_same_search_repeats_all_fold_parameters_and_aggregates(self):
        search = make_search()

        first = search.run(*synthetic_data())
        second = search.run(*synthetic_data())

        def signature(result):
            return tuple(
                (
                    candidate.structural_key,
                    tuple(
                        evaluation.candidate.expression.to_dict()
                        if evaluation.candidate is not None
                        else None
                        for evaluation in candidate.evaluations
                    ),
                    candidate.metrics,
                )
                for candidate in result.candidates
            )

        self.assertEqual(signature(first), signature(second))
        self.assertEqual(
            tuple(item.structural_key for item in first.pareto_front),
            tuple(item.structural_key for item in second.pareto_front),
        )
        self.assertEqual(
            first.selected_candidate.structural_key,
            second.selected_candidate.structural_key,
        )
        self.assertEqual(first.selection_status, second.selection_status)
        self.assertEqual(
            first.cross_evaluation_count,
            second.cross_evaluation_count,
        )
        self.assertEqual(
            first.cross_evaluation_failure_count,
            second.cross_evaluation_failure_count,
        )

    def test_all_optimizations_receive_only_their_training_targets(self):
        rows, targets = synthetic_data()
        splits = make_time_splits(9, 5, 2, 2)
        training_targets = {
            tuple(targets[split.train_start : split.train_end])
            for split in splits
        }
        validation_targets = {
            tuple(targets[split.validation_start : split.validation_end])
            for split in splits
        }
        optimizer = ParameterOptimizer(OptimizationConfig(max_evaluations=80))

        with patch(
            "symbolic_regression.gp.ParameterOptimizer.optimize",
            wraps=optimizer.optimize,
        ) as optimize:
            make_search(splits).run(rows, targets)

        self.assertGreater(optimize.call_count, 0)
        for call in optimize.call_args_list:
            call_targets = tuple(call.args[-1])
            self.assertIn(call_targets, training_targets)
            self.assertNotIn(call_targets, validation_targets)


if __name__ == "__main__":
    unittest.main()
