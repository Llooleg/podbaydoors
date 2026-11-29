import math
import unittest
from dataclasses import replace

from symbolic_regression import (
    Candidate,
    Complexity,
    Constant,
    CorridorConfig,
    MetricsEvaluator,
    OptimizationResult,
    ranked_candidates,
    select_from_pareto_front,
    validation_pareto_front,
)


MINIMUM_COVERAGE = 0.8


def make_candidate(
    name,
    rmse,
    weighted_complexity,
    node_count,
    free_parameters=1,
    coverage=1.0,
):
    expression = Constant(0)
    optimization = OptimizationResult(
        expression=expression,
        predictions=(1,),
        mse=rmse * rmse,
        objective_evaluations=1,
        iterations=0,
        status="converged",
        method="none",
        elapsed_seconds=0,
        message="synthetic selection fixture",
    )
    metrics = MetricsEvaluator(
        CorridorConfig(
            reference="actual",
            minimum_coverage=MINIMUM_COVERAGE,
        )
    ).evaluate((1,), (1,))
    validation_metrics = replace(
        metrics,
        mse=rmse * rmse,
        rmse=rmse,
        corridor_coverage=coverage,
        corridor_satisfied=coverage >= MINIMUM_COVERAGE,
    )
    return Candidate(
        expression=expression,
        optimization=optimization,
        train_metrics=metrics,
        validation_metrics=validation_metrics,
        complexity=Complexity(
            node_count=node_count,
            depth=1,
            free_parameters=free_parameters,
            nonlinear_parameters=0,
        ),
        weighted_complexity=weighted_complexity,
        structural_key=name,
    )


class ParetoFrontTests(unittest.TestCase):
    def test_front_excludes_dominated_and_infeasible_candidates(self):
        simple = make_candidate("simple", 2, 3, 3)
        accurate = make_candidate("accurate", 1, 5, 5)
        dominated = make_candidate("dominated", 3, 4, 4)
        infeasible = make_candidate(
            "infeasible",
            0.1,
            1,
            1,
            coverage=0,
        )

        front = validation_pareto_front(
            (accurate, dominated, infeasible, simple)
        )

        self.assertEqual(front, (simple, accurate))
        ranked = ranked_candidates((accurate, dominated, infeasible, simple))
        ranks = {
            item.candidate.structural_key: item.rank for item in ranked
        }
        self.assertLess(ranks["simple"], ranks["infeasible"])
        self.assertLess(ranks["accurate"], ranks["infeasible"])

    def test_diagnostic_front_uses_violation_as_third_objective(self):
        first = make_candidate("first", 2, 5, 5, coverage=0.4)
        second = make_candidate("second", 3, 6, 6, coverage=0.6)
        dominated = make_candidate("dominated", 4, 6, 6, coverage=0.4)

        front = validation_pareto_front((first, second, dominated))

        self.assertEqual(front, (first, second))
        self.assertAlmostEqual(first.corridor_violation, 0.4)
        self.assertAlmostEqual(second.corridor_violation, 0.2)

    def test_ranking_assigns_infinite_distance_to_front_boundaries(self):
        first = make_candidate("first", 1, 3, 3)
        middle = make_candidate("middle", 2, 2, 2)
        last = make_candidate("last", 3, 1, 1)

        ranked = ranked_candidates((first, middle, last))

        self.assertEqual({item.rank for item in ranked}, {0})
        distances = {
            item.candidate.structural_key: item.crowding_distance
            for item in ranked
        }
        self.assertTrue(math.isinf(distances["first"]))
        self.assertTrue(math.isinf(distances["last"]))
        self.assertAlmostEqual(distances["middle"], 2)


class FinalSelectionTests(unittest.TestCase):
    def setUp(self):
        self.simple = make_candidate("simple", 10, 1, 1)
        self.middle = make_candidate("middle", 9, 2, 2)
        self.complex = make_candidate("complex", 8.8, 3, 3)
        self.front = (self.complex, self.simple, self.middle)

    def test_elbow_selects_last_significant_improvement(self):
        selected = select_from_pareto_front(
            self.front,
            minimum_relative_improvement=0.05,
            rmse_tolerance=0,
        )

        self.assertEqual(selected, self.middle)

    def test_insufficient_improvement_keeps_simplest_candidate(self):
        selected = select_from_pareto_front(
            self.front,
            minimum_relative_improvement=0.2,
            rmse_tolerance=0,
        )

        self.assertEqual(selected, self.simple)

    def test_rmse_ties_prefer_fewer_nodes_then_parameters(self):
        more_nodes = make_candidate("more_nodes", 10, 1, 5, 3)
        fewer_nodes = make_candidate("fewer_nodes", 9.999, 2, 3, 2)
        selected = select_from_pareto_front(
            (more_nodes, fewer_nodes),
            minimum_relative_improvement=0,
            rmse_tolerance=0.01,
        )
        self.assertEqual(selected, fewer_nodes)

        more_parameters = make_candidate("more_parameters", 10, 1, 3, 3)
        fewer_parameters = make_candidate("fewer_parameters", 9.999, 2, 3, 2)
        selected = select_from_pareto_front(
            (more_parameters, fewer_parameters),
            minimum_relative_improvement=0,
            rmse_tolerance=0.01,
        )
        self.assertEqual(selected, fewer_parameters)

    def test_invalid_selection_arguments_are_rejected(self):
        with self.assertRaises(ValueError):
            select_from_pareto_front((), 0, 0)
        for threshold in (-1, math.nan, math.inf):
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    select_from_pareto_front((self.simple,), threshold, 0)
        for tolerance in (-1, math.nan, math.inf):
            with self.subTest(tolerance=tolerance):
                with self.assertRaises(ValueError):
                    select_from_pareto_front((self.simple,), 0, tolerance)


if __name__ == "__main__":
    unittest.main()
