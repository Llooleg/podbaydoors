import math
import random
import unittest
from dataclasses import replace
from unittest.mock import patch

from symbolic_regression import (
    CorridorConfig,
    GPConfig,
    GPEngine,
    GPExecutionError,
    OptimizationConfig,
    ParameterNode,
    TreeGeneratorConfig,
)


def make_tree_config(**overrides):
    arguments = {
        "variables": ("x",),
        "min_depth": 1,
        "max_depth": 3,
        "max_nodes": 7,
        "unary_functions": ("neg",),
        "binary_operators": ("add", "sub", "mul"),
        "include_power": False,
        "variable_probability": 1.0,
        "parameter_probability": 0.0,
        "leaf_probability": 0.35,
        "constant_lower": -10.0,
        "constant_upper": 10.0,
    }
    arguments.update(overrides)
    return TreeGeneratorConfig(**arguments)


def make_gp_config(**overrides):
    arguments = {
        "population_size": 6,
        "generations": 1,
        "seed": 17,
        "elite_size": 1,
        "max_parameters": 2,
        "crossover_probability": 0.4,
        "point_mutation_probability": 0.2,
        "subtree_mutation_probability": 0.25,
        "parameter_mutation_probability": 0.15,
        "tournament_size": 2,
        "max_initialization_attempts": 200,
        "max_generation_attempts": 100,
        "parameter_mutation_scale": 0.15,
        "max_operator_attempts": 20,
        "node_weight": 1.0,
        "parameter_weight": 0.5,
        "nonlinear_parameter_weight": 1.0,
        "minimum_relative_rmse_improvement": 0.0,
        "rmse_tolerance": 1e-12,
    }
    arguments.update(overrides)
    return GPConfig(**arguments)


def make_engine(config=None, tree_config=None):
    return GPEngine(
        tree_config or make_tree_config(),
        config or make_gp_config(),
        OptimizationConfig(max_evaluations=80),
        CorridorConfig(reference="actual", minimum_coverage=1.0),
    )


def synthetic_partitions():
    train_x = (-2, -1, 0, 1, 2, 3)
    validation_x = (4, 5, 6)
    train_rows = tuple({"x": value} for value in train_x)
    validation_rows = tuple({"x": value} for value in validation_x)
    train_targets = tuple(2 * value + 1 for value in train_x)
    validation_targets = tuple(2 * value + 1 for value in validation_x)
    return train_rows, train_targets, validation_rows, validation_targets


def population_expressions(population):
    return tuple(candidate.expression.to_dict() for candidate in population)


class GPConfigurationTests(unittest.TestCase):
    def test_invalid_limits_and_weights_are_rejected(self):
        base = make_gp_config()
        cases = (
            {"population_size": 1},
            {"generations": -1},
            {"elite_size": 0},
            {"elite_size": 6},
            {"max_parameters": 0},
            {"tournament_size": 0},
            {"tournament_size": 7},
            {"max_initialization_attempts": 0},
            {"max_generation_attempts": 0},
            {"max_operator_attempts": 0},
            {"parameter_mutation_scale": 0},
            {"parameter_mutation_scale": math.inf},
            {"node_weight": -1},
            {"parameter_weight": math.nan},
            {"nonlinear_parameter_weight": math.inf},
            {"minimum_relative_rmse_improvement": -0.1},
            {"minimum_relative_rmse_improvement": math.nan},
            {"rmse_tolerance": -1},
            {"rmse_tolerance": math.inf},
        )
        for changes in cases:
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    replace(base, **changes)

    def test_operator_probabilities_must_be_valid_and_sum_to_one(self):
        base = make_gp_config()
        cases = (
            {"crossover_probability": 0.5},
            {"point_mutation_probability": -0.1},
            {"subtree_mutation_probability": 1.1},
            {"parameter_mutation_probability": math.nan},
        )
        for changes in cases:
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    replace(base, **changes)

    def test_invalid_partitions_are_rejected_without_reordering(self):
        engine = make_engine()
        train_rows, train_targets, val_rows, val_targets = (
            synthetic_partitions()
        )
        cases = (
            ((), (), val_rows, val_targets),
            (train_rows, (), val_rows, val_targets),
            (train_rows, train_targets, (), ()),
            (train_rows, train_targets, val_rows, ()),
            (({"other": 1},), (1,), val_rows, val_targets),
            (({"x": math.inf},), (1,), val_rows, val_targets),
            (({"x": 1},), (math.nan,), val_rows, val_targets),
            (train_rows, train_targets, ({"y": 4},), (9,)),
        )
        for case in cases:
            with self.subTest(case=case):
                with self.assertRaises(ValueError):
                    engine.run(*case)


class InitialPopulationTests(unittest.TestCase):
    def test_required_candidates_and_linear_recovery(self):
        result = make_engine(make_gp_config(generations=0)).run(
            *synthetic_partitions()
        )

        self.assertTrue(any(
            isinstance(candidate.expression, ParameterNode)
            for candidate in result.initial_population
        ))
        linear = [
            candidate
            for candidate in result.initial_population
            if set(candidate.expression.parameters())
            == {"baseline_intercept", "baseline_coefficient_0"}
        ]
        self.assertEqual(len(linear), 1)
        parameters = linear[0].expression.parameters()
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
        self.assertLess(result.best_candidate.validation_metrics.rmse, 1e-7)
        self.assertTrue(result.best_candidate.corridor_satisfied)
        self.assertEqual(result.best_candidate.train_metrics.count, 6)
        self.assertEqual(result.best_candidate.validation_metrics.count, 3)

    def test_impossible_initialization_fails_with_recorded_reasons(self):
        tree_config = make_tree_config(
            max_depth=1,
            max_nodes=1,
            unary_functions=(),
            binary_operators=(),
        )
        config = make_gp_config(
            population_size=3,
            generations=0,
            elite_size=1,
            tournament_size=2,
            max_initialization_attempts=12,
        )
        engine = make_engine(config, tree_config)

        with self.assertRaises(GPExecutionError) as context:
            engine.run(*synthetic_partitions())

        reasons = context.exception.rejection_reasons
        self.assertGreater(reasons["depth_limit"], 0)
        self.assertGreater(reasons["duplicate_structure"], 0)


class EvolutionaryCycleTests(unittest.TestCase):
    def test_history_population_size_and_structural_uniqueness(self):
        config = make_gp_config(generations=2)
        result = make_engine(config).run(*synthetic_partitions())

        self.assertEqual(len(result.history), 3)
        self.assertEqual(
            tuple(summary.generation for summary in result.history),
            (0, 1, 2),
        )
        self.assertEqual(result.initial_population_size, 6)
        self.assertEqual(result.final_population_size, 6)
        self.assertEqual(result.stop_reason, "generation_limit")
        self.assertEqual(
            result.selection_method,
            "constrained-nsga-ii-feasibility-first",
        )
        self.assertTrue(result.pareto_front)
        self.assertIn(result.selected_candidate, result.pareto_front)
        self.assertEqual(result.best_candidate, result.selected_candidate)
        self.assertLessEqual(
            len(result.population[0].expression.parameters()),
            2,
        )
        for summary in result.history:
            self.assertEqual(summary.population_size, 6)
            self.assertGreater(summary.pareto_front_size, 0)
            self.assertLessEqual(summary.attempts, 200)
        keys = [candidate.structural_key for candidate in result.population]
        self.assertEqual(len(keys), len(set(keys)))
        for candidate in result.population:
            self.assertLessEqual(candidate.complexity.depth, 3)
            self.assertLessEqual(candidate.complexity.node_count, 7)
            self.assertLessEqual(candidate.complexity.free_parameters, 2)

    def test_same_engine_repeats_identical_populations(self):
        engine = make_engine(make_gp_config(generations=2))
        partitions = synthetic_partitions()

        first = engine.run(*partitions)
        second = engine.run(*partitions)

        self.assertEqual(
            population_expressions(first.initial_population),
            population_expressions(second.initial_population),
        )
        self.assertEqual(
            population_expressions(first.population),
            population_expressions(second.population),
        )
        self.assertEqual(
            population_expressions(first.pareto_front),
            population_expressions(second.pareto_front),
        )
        self.assertEqual(
            first.selected_candidate.expression.to_dict(),
            second.selected_candidate.expression.to_dict(),
        )
        self.assertEqual(first.optimization_count, second.optimization_count)
        self.assertEqual(first.cache_hits, second.cache_hits)
        self.assertEqual(first.rejection_reasons, second.rejection_reasons)
        self.assertEqual(first.stop_reason, second.stop_reason)
        self.assertEqual(first.seed, 17)

    def test_global_random_state_is_not_changed(self):
        random.seed(2026)
        state = random.getstate()
        engine = make_engine()

        engine.run(*synthetic_partitions())

        self.assertEqual(random.getstate(), state)

    def test_optimizer_receives_only_training_rows_and_targets(self):
        engine = make_engine(make_gp_config(generations=2))
        train_rows, train_targets, val_rows, val_targets = (
            synthetic_partitions()
        )

        with patch(
            "symbolic_regression.gp.ParameterOptimizer.optimize",
            wraps=engine.optimizer.optimize,
        ) as optimize:
            result = engine.run(
                train_rows,
                train_targets,
                val_rows,
                val_targets,
            )

        self.assertGreater(optimize.call_count, 0)
        for call in optimize.call_args_list:
            self.assertEqual(tuple(call.args[-2]), train_rows)
            self.assertEqual(tuple(call.args[-1]), train_targets)
            self.assertNotEqual(tuple(call.args[-1]), val_targets)
        self.assertEqual(result.optimization_count, optimize.call_count)

    def test_structural_cache_avoids_repeated_optimization(self):
        engine = make_engine(make_gp_config(generations=2))

        with patch(
            "symbolic_regression.gp.ParameterOptimizer.optimize",
            wraps=engine.optimizer.optimize,
        ) as optimize:
            result = engine.run(*synthetic_partitions())

        self.assertGreater(result.cache_hits, 0)
        self.assertEqual(result.optimization_count, optimize.call_count)
        self.assertGreater(result.rejection_reasons["duplicate_structure"], 0)
        self.assertGreaterEqual(result.elapsed_seconds, 0)


if __name__ == "__main__":
    unittest.main()
