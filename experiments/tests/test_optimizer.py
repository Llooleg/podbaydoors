import math
import unittest

from symbolic_regression import (
    Binary,
    Constant,
    OptimizationConfig,
    Parameter,
    ParameterNode,
    ParameterOptimizer,
    Power,
    Unary,
    Variable,
    expression_from_dict,
)


def linear_expression(a=0, b=0, lower=-10, upper=10):
    return Binary(
        "add",
        Binary(
            "mul",
            ParameterNode(Parameter("a", a, lower=lower, upper=upper)),
            Variable("x"),
        ),
        ParameterNode(Parameter("b", b, lower=lower, upper=upper)),
    )


def power_expression():
    return Power(
        Variable("x"),
        ParameterNode(
            Parameter("p", 1, lower=0.5, upper=3, nonlinear=True)
        ),
    )


def power_training_data():
    rows = tuple({"x": value} for value in (1, 2, 4, 8))
    targets = tuple(value**2 for value in (1, 2, 4, 8))
    return rows, targets


class OptimizationConfigurationTests(unittest.TestCase):
    def test_invalid_configurations_are_rejected(self):
        with self.assertRaises(ValueError):
            OptimizationConfig(max_evaluations=0)
        for tolerance in (0, -1, math.nan, math.inf):
            with self.subTest(tolerance=tolerance):
                with self.assertRaises(ValueError):
                    OptimizationConfig(tolerance=tolerance)

    def test_invalid_training_targets_are_rejected(self):
        optimizer = ParameterOptimizer(OptimizationConfig())
        cases = [
            ((), ()),
            (({"x": 1},), ()),
            (({"x": 1},), (math.nan,)),
            (({"x": 1},), (math.inf,)),
            (({"x": 1},), ("target",)),
        ]
        for rows, targets in cases:
            with self.subTest(rows=rows, targets=targets):
                with self.assertRaises(ValueError):
                    optimizer.optimize(Constant(1), rows, targets)


class FixedExpressionOptimizationTests(unittest.TestCase):
    def test_fixed_expression_is_evaluated_without_optimization(self):
        result = ParameterOptimizer(OptimizationConfig()).optimize(
            Constant(2),
            ({}, {}),
            (1, 3),
        )

        self.assertEqual(result.expression, Constant(2))
        self.assertEqual(result.predictions, (2, 2))
        self.assertEqual(result.mse, 1)
        self.assertEqual(result.rmse, 1)
        self.assertEqual(result.objective_evaluations, 1)
        self.assertEqual(result.method, "none")
        self.assertTrue(result.converged)
        self.assertGreaterEqual(result.elapsed_seconds, 0)

    def test_non_optimizable_parameter_remains_fixed(self):
        expression = Binary(
            "mul",
            ParameterNode(Parameter("a", 2, optimizable=False)),
            Variable("x"),
        )

        result = ParameterOptimizer(OptimizationConfig()).optimize(
            expression,
            ({"x": 2}, {"x": 3}),
            (100, 100),
        )

        self.assertEqual(result.expression, expression)
        self.assertEqual(result.predictions, (4, 6))
        self.assertEqual(result.method, "none")

    def test_equal_bounds_make_parameter_fixed(self):
        expression = ParameterNode(
            Parameter("a", 2, lower=2, upper=2)
        )

        result = ParameterOptimizer(OptimizationConfig()).optimize(
            expression,
            ({},),
            (2,),
        )

        self.assertEqual(result.expression, expression)
        self.assertEqual(result.method, "none")
        self.assertTrue(result.converged)


class LinearOptimizationTests(unittest.TestCase):
    def test_linear_coefficients_are_recovered(self):
        rows = tuple({"x": value} for value in (-2, -1, 0, 1, 2, 3))
        targets = tuple(3 * value - 2 for value in (-2, -1, 0, 1, 2, 3))
        expression = linear_expression()

        result = ParameterOptimizer(OptimizationConfig()).optimize(
            expression,
            rows,
            targets,
        )

        parameters = result.expression.parameters()
        self.assertAlmostEqual(parameters["a"].value, 3, places=8)
        self.assertAlmostEqual(parameters["b"].value, -2, places=8)
        self.assertAlmostEqual(result.mse, 0, places=16)
        self.assertEqual(result.method, "bounded-least-squares")
        self.assertEqual(result.objective_evaluations, 1)
        self.assertTrue(result.converged)
        self.assertEqual(expression.parameters()["a"].value, 0)
        self.assertEqual(expression.parameters()["b"].value, 0)

    def test_multivariable_linear_expression_is_supported(self):
        expression = Binary(
            "add",
            Binary(
                "add",
                Binary(
                    "mul",
                    ParameterNode(Parameter("a", 0)),
                    Variable("x"),
                ),
                Binary(
                    "mul",
                    ParameterNode(Parameter("b", 0)),
                    Variable("y"),
                ),
            ),
            ParameterNode(Parameter("c", 0)),
        )
        coordinates = ((0, 0), (1, 0), (0, 1), (2, 3), (-1, 4))
        rows = tuple({"x": x, "y": y} for x, y in coordinates)
        targets = tuple(2 * x - y + 3 for x, y in coordinates)

        result = ParameterOptimizer(OptimizationConfig()).optimize(
            expression,
            rows,
            targets,
        )

        parameters = result.expression.parameters()
        self.assertAlmostEqual(parameters["a"].value, 2, places=8)
        self.assertAlmostEqual(parameters["b"].value, -1, places=8)
        self.assertAlmostEqual(parameters["c"].value, 3, places=8)
        self.assertAlmostEqual(result.mse, 0, places=16)

    def test_linear_solution_respects_bounds(self):
        expression = Binary(
            "mul",
            ParameterNode(Parameter("a", 1, lower=0, upper=2)),
            Variable("x"),
        )
        rows = ({"x": -1}, {"x": 0}, {"x": 1})

        result = ParameterOptimizer(OptimizationConfig()).optimize(
            expression,
            rows,
            (-5, 0, 5),
        )

        self.assertAlmostEqual(result.expression.parameters()["a"].value, 2)
        for prediction, expected in zip(
            result.predictions,
            (-2, 0, 2),
            strict=True,
        ):
            self.assertAlmostEqual(prediction, expected)

    def test_unbounded_linear_parameters_are_optimized(self):
        expression = Binary(
            "mul",
            ParameterNode(Parameter("a", 10)),
            Variable("x"),
        )

        result = ParameterOptimizer(OptimizationConfig()).optimize(
            expression,
            ({"x": 1}, {"x": 2}),
            (3, 6),
        )

        self.assertAlmostEqual(result.expression.parameters()["a"].value, 3)
        self.assertAlmostEqual(result.mse, 0, places=16)

    def test_shared_parameter_has_one_combined_design_column(self):
        parameter = Parameter("a", 0)
        expression = Binary(
            "add",
            Binary("mul", ParameterNode(parameter), Variable("x")),
            ParameterNode(parameter),
        )

        result = ParameterOptimizer(OptimizationConfig()).optimize(
            expression,
            ({"x": 0}, {"x": 1}, {"x": 2}),
            (2, 4, 6),
        )

        self.assertAlmostEqual(result.expression.parameters()["a"].value, 2)
        values = {
            node.parameter.value
            for node in result.expression.walk()
            if isinstance(node, ParameterNode)
        }
        self.assertEqual(values, {2})

    def test_rank_deficient_linear_candidate_is_rejected(self):
        expression = linear_expression()

        result = ParameterOptimizer(OptimizationConfig()).optimize(
            expression,
            ({"x": 1}, {"x": 1}),
            (2, 2),
        )

        self.assertEqual(result.status, "degenerate")
        self.assertFalse(result.converged)
        self.assertEqual(result.predictions, ())
        self.assertTrue(math.isinf(result.mse))
        self.assertIn("rank deficient", result.message)
        self.assertEqual(result.expression, expression)

    def test_optimized_expression_survives_serialization(self):
        result = ParameterOptimizer(OptimizationConfig()).optimize(
            linear_expression(),
            ({"x": 0}, {"x": 1}, {"x": 2}),
            (1, 3, 5),
        )

        restored = expression_from_dict(result.expression.to_dict())
        self.assertEqual(restored, result.expression)
        self.assertEqual(restored.parameters(), result.expression.parameters())


class NonlinearOptimizationTests(unittest.TestCase):
    def test_power_exponent_is_recovered_within_bounds(self):
        rows, targets = power_training_data()

        result = ParameterOptimizer(
            OptimizationConfig(max_evaluations=400, tolerance=1e-11)
        ).optimize(power_expression(), rows, targets)

        value = result.expression.parameters()["p"].value
        self.assertAlmostEqual(value, 2, places=6)
        self.assertGreaterEqual(value, 0.5)
        self.assertLessEqual(value, 3)
        self.assertLess(result.mse, 1e-12)
        self.assertEqual(result.method, "bounded-nelder-mead")
        self.assertTrue(result.converged)
        self.assertGreater(result.objective_evaluations, 1)

    def test_coefficient_inside_nonlinear_function_is_optimized(self):
        parameter = Parameter(
            "p",
            1,
            lower=0.2,
            upper=4,
            nonlinear=True,
        )
        expression = Unary(
            "sin",
            Binary("mul", ParameterNode(parameter), Variable("x")),
        )
        coordinates = (0.2, 0.4, 0.6, 0.8)
        rows = tuple({"x": value} for value in coordinates)
        targets = tuple(math.sin(2 * value) for value in coordinates)

        result = ParameterOptimizer(
            OptimizationConfig(max_evaluations=400, tolerance=1e-11)
        ).optimize(expression, rows, targets)

        self.assertAlmostEqual(
            result.expression.parameters()["p"].value,
            2,
            places=5,
        )
        self.assertLess(result.mse, 1e-10)

    def test_mixed_expression_uses_inner_least_squares(self):
        parameter = Parameter("p", 1, lower=0.5, upper=3)
        basis = Unary(
            "sin",
            Binary("mul", ParameterNode(parameter), Variable("x")),
        )
        expression = Binary(
            "add",
            Binary(
                "mul",
                ParameterNode(Parameter("a", 0, lower=-6, upper=6)),
                basis,
            ),
            ParameterNode(Parameter("b", 0, lower=-3, upper=3)),
        )
        coordinates = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2)
        rows = tuple({"x": value} for value in coordinates)
        targets = tuple(
            2.5 * math.sin(2 * value) - 0.7 for value in coordinates
        )

        result = ParameterOptimizer(
            OptimizationConfig(max_evaluations=500, tolerance=1e-11)
        ).optimize(expression, rows, targets)

        parameters = result.expression.parameters()
        self.assertAlmostEqual(parameters["p"].value, 2, places=5)
        self.assertAlmostEqual(parameters["a"].value, 2.5, places=5)
        self.assertAlmostEqual(parameters["b"].value, -0.7, places=5)
        self.assertLess(result.mse, 1e-12)
        self.assertEqual(
            result.method,
            "bounded-nelder-mead+least-squares",
        )
        self.assertTrue(result.converged)

    def test_mixed_expression_rejects_initial_rank_deficiency(self):
        parameter = Parameter("p", 1, lower=0.5, upper=2)
        basis = Unary(
            "sin",
            Binary("mul", ParameterNode(parameter), Variable("x")),
        )
        expression = Binary(
            "add",
            Binary("mul", ParameterNode(Parameter("a", 0)), basis),
            Binary("mul", ParameterNode(Parameter("b", 0)), basis),
        )
        rows = ({"x": 0.2}, {"x": 0.4}, {"x": 0.8})
        targets = (0.1, 0.2, 0.3)

        result = ParameterOptimizer(OptimizationConfig()).optimize(
            expression,
            rows,
            targets,
        )

        self.assertEqual(result.status, "degenerate")
        self.assertEqual(result.predictions, ())
        self.assertIn("rank deficient", result.message)
        self.assertEqual(result.expression, expression)

    def test_optimization_is_reproducible(self):
        rows, targets = power_training_data()
        config = OptimizationConfig(max_evaluations=300)

        first = ParameterOptimizer(config).optimize(
            power_expression(),
            rows,
            targets,
        )
        second = ParameterOptimizer(config).optimize(
            power_expression(),
            rows,
            targets,
        )

        self.assertEqual(first.expression, second.expression)
        self.assertEqual(first.predictions, second.predictions)
        self.assertEqual(
            first.objective_evaluations,
            second.objective_evaluations,
        )
        self.assertEqual(first.status, second.status)

    def test_initially_invalid_candidate_gets_invalid_status(self):
        expression = Unary(
            "log",
            Binary(
                "add",
                Variable("x"),
                ParameterNode(
                    Parameter("s", 0, lower=0, upper=5, nonlinear=True)
                ),
            ),
        )

        result = ParameterOptimizer(OptimizationConfig()).optimize(
            expression,
            ({"x": -1}, {"x": 1}),
            (0, 0),
        )

        self.assertEqual(result.status, "invalid")
        self.assertEqual(result.predictions, ())
        self.assertEqual(result.objective_evaluations, 1)
        self.assertIn("observation 0", result.message)
        self.assertEqual(result.expression, expression)

    def test_invalid_trial_parameters_are_never_returned(self):
        expression = Power(
            Constant(-2),
            ParameterNode(
                Parameter("p", 2, lower=1.5, upper=2.5, nonlinear=True)
            ),
        )

        result = ParameterOptimizer(OptimizationConfig()).optimize(
            expression,
            ({}, {}),
            (4, 4),
        )

        self.assertEqual(result.expression.parameters()["p"].value, 2)
        self.assertEqual(result.predictions, (4, 4))
        self.assertEqual(result.mse, 0)
        self.assertTrue(math.isfinite(result.rmse))

    def test_evaluation_budget_is_enforced(self):
        rows, targets = power_training_data()
        config = OptimizationConfig(max_evaluations=2)

        result = ParameterOptimizer(config).optimize(
            power_expression(),
            rows,
            targets,
        )

        self.assertEqual(result.status, "evaluation_limit")
        self.assertFalse(result.converged)
        self.assertLessEqual(result.objective_evaluations, 2)
        self.assertTrue(math.isfinite(result.mse))


if __name__ == "__main__":
    unittest.main()
