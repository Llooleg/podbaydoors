import unittest
from dataclasses import replace
from types import MappingProxyType

from symbolic_regression import (
    SELECTION_RULE,
    TEMPORAL_DIAGNOSTIC_RULE,
    Candidate,
    Complexity,
    Constant,
    CorridorConfig,
    FoldEvaluation,
    MetricsEvaluator,
    OptimizationResult,
    TemporalCandidate,
    aggregate_metrics,
    select_temporal_candidate,
)


MINIMUM_COVERAGE = 0.8


def make_temporal_candidate(
    name,
    rmse_by_fold,
    coverage_by_fold,
    weighted_complexity,
    node_count,
    free_parameters=1,
):
    expression = Constant(0)
    complexity = Complexity(
        node_count=node_count,
        depth=1,
        free_parameters=free_parameters,
        nonlinear_parameters=0,
    )
    evaluator = MetricsEvaluator(
        CorridorConfig(
            reference="actual",
            minimum_coverage=MINIMUM_COVERAGE,
        )
    )
    fold_candidates = []
    for index, (rmse, coverage) in enumerate(
        zip(rmse_by_fold, coverage_by_fold, strict=True)
    ):
        optimization = OptimizationResult(
            expression=expression,
            predictions=(1, 1),
            mse=rmse * rmse,
            objective_evaluations=1,
            iterations=0,
            status="converged",
            method="none",
            elapsed_seconds=0,
            message="synthetic temporal selection fixture",
        )
        metrics = evaluator.evaluate((1, 1), (1, 1))
        validation_metrics = replace(
            metrics,
            mse=rmse * rmse,
            rmse=rmse,
            corridor_coverage=coverage,
            corridor_satisfied=coverage >= MINIMUM_COVERAGE,
        )
        fold_candidates.append(
            Candidate(
                expression=expression,
                optimization=optimization,
                train_metrics=metrics,
                validation_metrics=validation_metrics,
                complexity=complexity,
                weighted_complexity=weighted_complexity,
                structural_key=name,
            )
        )

    evaluations = tuple(
        FoldEvaluation(
            split_index=index,
            candidate=candidate,
            rejection_reasons=MappingProxyType({}),
        )
        for index, candidate in enumerate(fold_candidates)
    )
    metrics = aggregate_metrics(
        tuple(candidate.validation_metrics for candidate in fold_candidates)
    )
    return TemporalCandidate(
        source=fold_candidates[0],
        evaluations=evaluations,
        metrics=metrics,
    )


class TemporalSelectionTests(unittest.TestCase):
    def test_front_uses_mean_rmse_and_excludes_dominated_candidates(self):
        simple = make_temporal_candidate(
            "simple", (4, 6), (1, 1), 1, 1
        )
        accurate = make_temporal_candidate(
            "accurate", (1, 3), (1, 1), 3, 3
        )
        dominated = make_temporal_candidate(
            "dominated", (5, 7), (1, 1), 2, 2
        )
        infeasible = make_temporal_candidate(
            "infeasible", (0, 0), (1, 0), 0.5, 1
        )

        selection = select_temporal_candidate(
            (accurate, dominated, infeasible, simple), 0, 0
        )

        self.assertEqual(selection.pareto_front, (simple, accurate))
        self.assertAlmostEqual(simple.selection_rmse, 5)
        self.assertAlmostEqual(accurate.selection_rmse, 2)
        self.assertNotIn(dominated, selection.pareto_front)
        self.assertNotIn(infeasible, selection.pareto_front)

    def test_corridor_violation_is_the_worst_fold_violation(self):
        candidate = make_temporal_candidate(
            "worst_fold", (1, 1), (0.7, 0.5), 1, 1
        )

        self.assertAlmostEqual(candidate.corridor_violation, 0.3)
        self.assertFalse(candidate.corridor_satisfied)

    def test_without_corridor_candidates_selects_diagnostic_minimum(self):
        worse_violation = make_temporal_candidate(
            "worse_violation", (2, 2), (0.8, 0.5), 1, 1
        )
        better_violation = make_temporal_candidate(
            "better_violation", (3, 3), (0.6, 0.6), 2, 2
        )

        selection = select_temporal_candidate(
            (worse_violation, better_violation), 0, 0
        )

        self.assertEqual(
            selection.selection_status,
            "diagnostic_no_corridor_candidate",
        )
        self.assertEqual(
            selection.selection_rule,
            TEMPORAL_DIAGNOSTIC_RULE,
        )
        self.assertEqual(selection.selected_candidate, better_violation)
        self.assertFalse(selection.selected_candidate.corridor_satisfied)

    def test_elbow_uses_mean_rmse_across_folds(self):
        simple = make_temporal_candidate(
            "simple", (10, 10), (1, 1), 1, 1
        )
        middle = make_temporal_candidate(
            "middle", (9, 9), (1, 1), 2, 2
        )
        complex_candidate = make_temporal_candidate(
            "complex", (8.8, 8.8), (1, 1), 3, 3
        )

        selection = select_temporal_candidate(
            (complex_candidate, simple, middle), 0.05, 0
        )

        self.assertEqual(selection.selected_candidate, middle)
        self.assertEqual(selection.selection_status, "selected")
        self.assertEqual(selection.selection_rule, SELECTION_RULE)

    def test_empty_or_incomplete_candidates_are_not_selected(self):
        empty = select_temporal_candidate((), 0, 0)
        self.assertIsNone(empty.selected_candidate)
        self.assertEqual(empty.selection_status, "no_selectable_candidate")
        self.assertEqual(empty.pareto_front, ())
        self.assertIsNone(empty.selection_rule)

        complete = make_temporal_candidate(
            "incomplete", (1, 1), (1, 1), 1, 1
        )
        incomplete = replace(
            complete,
            evaluations=(
                replace(
                    complete.evaluations[0],
                    candidate=None,
                    rejection_reasons=MappingProxyType(
                        {"invalid": 1}
                    ),
                ),
                complete.evaluations[1],
            ),
            metrics=None,
        )
        result = select_temporal_candidate((incomplete,), 0, 0)
        self.assertIsNone(result.selected_candidate)
        self.assertEqual(
            result.selection_status,
            "no_selectable_candidate",
        )


if __name__ == "__main__":
    unittest.main()
