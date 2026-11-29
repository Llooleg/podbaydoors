"""Bounded least-squares optimization for immutable expression trees."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import Bounds, lsq_linear, minimize

from symbolic_regression.expressions import (
    Binary,
    Constant,
    Expr,
    ExpressionEvaluationError,
    ParameterNode,
    Power,
    Unary,
    Variable,
)
from symbolic_regression.transforms import iter_subtrees, replace_subtree


@dataclass(frozen=True, slots=True)
class OptimizationConfig:
    """Numerical budget and stopping tolerance for one candidate."""

    max_evaluations: int = 500
    tolerance: float = 1e-10

    def __post_init__(self) -> None:
        if self.max_evaluations < 1:
            raise ValueError("max_evaluations must be at least one")
        if not math.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    """Optimized candidate and diagnostics from the training data only."""

    expression: Expr
    predictions: tuple[float, ...]
    mse: float
    objective_evaluations: int
    iterations: int
    status: str
    method: str
    elapsed_seconds: float
    message: str

    @property
    def converged(self) -> bool:
        return self.status == "converged"

    @property
    def rmse(self) -> float:
        return math.sqrt(self.mse)


@dataclass(frozen=True, slots=True)
class _AffineForm:
    offset: Expr
    coefficients: dict[str, Expr]


class _InvalidCandidate(RuntimeError):
    pass


class _EvaluationBudgetExceeded(RuntimeError):
    pass


class _InitialLinearFailure(RuntimeError):
    def __init__(self, status: str, message: str) -> None:
        super().__init__(message)
        self.status = status


class ParameterOptimizer:
    """Optimize movable parameters against a supplied training partition."""

    def __init__(self, config: OptimizationConfig) -> None:
        self.config = config

    def optimize(
        self,
        expression: Expr,
        train_variables: Sequence[Mapping[str, float]],
        train_targets: Sequence[float],
    ) -> OptimizationResult:
        """Minimize MSE without mutating or inspecting a test partition."""

        started = time.perf_counter()
        rows = tuple(train_variables)
        targets = _validated_targets(train_targets, len(rows))
        parameters = expression.parameters()
        names = tuple(
            name
            for name, parameter in parameters.items()
            if _is_movable(parameter)
        )

        if not names:
            return self._optimize_fixed(
                expression,
                rows,
                targets,
                started,
            )

        linear_names, affine = _linear_partition(expression, names)
        nonlinear_names = tuple(
            name for name in names if name not in linear_names
        )
        if not nonlinear_names:
            assert affine is not None
            return self._optimize_affine(
                expression,
                affine,
                linear_names,
                rows,
                targets,
                started,
            )
        return self._optimize_nonlinear(
            expression,
            nonlinear_names,
            rows,
            targets,
            started,
            linear_names,
        )

    def _optimize_fixed(
        self,
        expression: Expr,
        rows: tuple[Mapping[str, float], ...],
        targets: tuple[float, ...],
        started: float,
    ) -> OptimizationResult:
        try:
            predictions = _predict(expression, rows)
        except _InvalidCandidate as error:
            return _result(
                expression,
                (),
                math.inf,
                1,
                0,
                "invalid",
                "none",
                started,
                str(error),
            )
        mse = _mean_squared_error(predictions, targets)
        status = "converged" if math.isfinite(mse) else "invalid"
        message = "no movable parameters"
        if status == "invalid":
            message = "least-squares objective is not finite"
        return _result(
            expression,
            predictions if status == "converged" else (),
            mse,
            1,
            0,
            status,
            "none",
            started,
            message,
        )

    def _optimize_affine(
        self,
        expression: Expr,
        affine: _AffineForm,
        names: tuple[str, ...],
        rows: tuple[Mapping[str, float], ...],
        targets: tuple[float, ...],
        started: float,
    ) -> OptimizationResult:
        method = "bounded-least-squares"
        matrix_rows = []
        adjusted_targets = []
        for index, variables in enumerate(rows):
            try:
                offset = affine.offset.evaluate(variables)
                coefficients = [
                    affine.coefficients[name].evaluate(variables)
                    for name in names
                ]
            except ExpressionEvaluationError as error:
                return _invalid_result(
                    expression,
                    method,
                    started,
                    index,
                    error,
                )
            matrix_rows.append(coefficients)
            adjusted_targets.append(targets[index] - offset)

        matrix = np.asarray(matrix_rows, dtype=float)
        vector = np.asarray(adjusted_targets, dtype=float)
        try:
            rank = np.linalg.matrix_rank(matrix)
        except np.linalg.LinAlgError as error:
            return _result(
                expression,
                (),
                math.inf,
                0,
                0,
                "failed",
                method,
                started,
                f"linear rank calculation failed: {error}",
            )
        if rank < len(names):
            return _result(
                expression,
                (),
                math.inf,
                0,
                0,
                "degenerate",
                method,
                started,
                "linear design matrix is rank deficient",
            )

        parameters = expression.parameters()
        lower = np.asarray([
            _lower_bound(parameters[name]) for name in names
        ])
        upper = np.asarray([
            _upper_bound(parameters[name]) for name in names
        ])
        try:
            solution = lsq_linear(
                matrix,
                vector,
                bounds=(lower, upper),
                method="trf",
                tol=self.config.tolerance,
                max_iter=self.config.max_evaluations,
            )
        except (ValueError, np.linalg.LinAlgError) as error:
            return _result(
                expression,
                (),
                math.inf,
                0,
                0,
                "failed",
                method,
                started,
                f"linear solver failed: {error}",
            )

        values = dict(zip(names, solution.x, strict=True))
        optimized = _with_parameters(expression, values)
        try:
            predictions = _predict(optimized, rows)
        except _InvalidCandidate as error:
            return _result(
                expression,
                (),
                math.inf,
                1,
                solution.nit,
                "invalid",
                method,
                started,
                str(error),
            )
        mse = _mean_squared_error(predictions, targets)
        if not math.isfinite(mse):
            return _result(
                expression,
                (),
                math.inf,
                1,
                solution.nit,
                "invalid",
                method,
                started,
                "least-squares objective is not finite",
            )
        status = "converged" if solution.success else "evaluation_limit"
        return _result(
            optimized,
            predictions,
            mse,
            1,
            solution.nit,
            status,
            method,
            started,
            str(solution.message),
        )

    def _optimize_nonlinear(
        self,
        expression: Expr,
        names: tuple[str, ...],
        rows: tuple[Mapping[str, float], ...],
        targets: tuple[float, ...],
        started: float,
        linear_names: tuple[str, ...] = (),
    ) -> OptimizationResult:
        method = "bounded-nelder-mead"
        if linear_names:
            method = "bounded-nelder-mead+least-squares"
        parameters = expression.parameters()
        initial = np.asarray([
            parameters[name].value for name in names
        ])
        try:
            initial_predictions = _predict(expression, rows)
        except _InvalidCandidate as error:
            return _result(
                expression,
                (),
                math.inf,
                1,
                0,
                "invalid",
                method,
                started,
                str(error),
            )
        initial_mse = _mean_squared_error(initial_predictions, targets)
        if not math.isfinite(initial_mse):
            return _result(
                expression,
                (),
                math.inf,
                1,
                0,
                "invalid",
                method,
                started,
                "least-squares objective is not finite",
            )

        objective_evaluations = 1
        inner_iterations = 0
        best_expression = expression
        best_mse = initial_mse
        best_predictions = initial_predictions
        best_inner_converged = True
        initial_key = tuple(float(value) for value in initial)
        cache = {} if linear_names else {initial_key: initial_mse}

        def objective(vector: np.ndarray) -> float:
            nonlocal objective_evaluations, inner_iterations
            nonlocal best_expression, best_mse, best_predictions
            nonlocal best_inner_converged
            key = tuple(float(value) for value in vector)
            if key in cache:
                return cache[key]
            if objective_evaluations >= self.config.max_evaluations:
                raise _EvaluationBudgetExceeded

            objective_evaluations += 1
            values = dict(zip(names, vector, strict=True))
            candidate = _with_parameters(expression, values)
            inner_converged = True
            if linear_names:
                affine = _affine_form(
                    candidate,
                    frozenset(linear_names),
                )
                if affine is None:
                    raise RuntimeError("linear parameter partition changed")
                inner = self._optimize_affine(
                    candidate,
                    affine,
                    linear_names,
                    rows,
                    targets,
                    started,
                )
                inner_iterations += inner.iterations
                if key == initial_key and inner.status in (
                    "invalid",
                    "degenerate",
                    "failed",
                ):
                    raise _InitialLinearFailure(
                        inner.status,
                        inner.message,
                    )
                inner_converged = inner.converged
                candidate = inner.expression
                predictions = inner.predictions
                mse = inner.mse
            else:
                try:
                    predictions = _predict(candidate, rows)
                except _InvalidCandidate:
                    predictions = ()
                    mse = math.inf
                else:
                    mse = _mean_squared_error(predictions, targets)

            cache[key] = mse
            if math.isfinite(mse) and mse < best_mse:
                best_expression = candidate
                best_mse = mse
                best_predictions = predictions
                best_inner_converged = inner_converged
            return mse

        lower = np.asarray([
            _lower_bound(parameters[name]) for name in names
        ])
        upper = np.asarray([
            _upper_bound(parameters[name]) for name in names
        ])
        solution = None
        budget_exceeded = False
        try:
            solution = minimize(
                objective,
                initial,
                method="Nelder-Mead",
                bounds=Bounds(lower, upper),
                options={
                    "adaptive": True,
                    "fatol": self.config.tolerance,
                    "xatol": self.config.tolerance,
                    "maxfev": self.config.max_evaluations,
                    "maxiter": self.config.max_evaluations,
                },
            )
        except _EvaluationBudgetExceeded:
            budget_exceeded = True
        except _InitialLinearFailure as error:
            return _result(
                expression,
                (),
                math.inf,
                objective_evaluations,
                inner_iterations,
                error.status,
                method,
                started,
                str(error),
            )

        if budget_exceeded:
            status = "evaluation_limit"
            message = "objective evaluation budget exhausted"
            iterations = inner_iterations
        else:
            assert solution is not None
            iterations = solution.nit + inner_iterations
            if solution.success:
                status = "converged"
            elif solution.status in (1, 2):
                status = "evaluation_limit"
            else:
                status = "failed"
            message = str(solution.message)
        if status == "converged" and not best_inner_converged:
            status = "evaluation_limit"
            message += "; inner least-squares solve reached its limit"

        return _result(
            best_expression,
            best_predictions,
            best_mse,
            objective_evaluations,
            iterations,
            status,
            method,
            started,
            message,
        )


def _validated_targets(
    targets: Sequence[float],
    row_count: int,
) -> tuple[float, ...]:
    if row_count < 1:
        raise ValueError("at least one training observation is required")
    if len(targets) != row_count:
        raise ValueError(
            "training variables and targets must have equal length"
        )
    result = []
    for index, value in enumerate(targets):
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"target at index {index} is not numeric"
            ) from error
        if not math.isfinite(number):
            raise ValueError(f"target at index {index} is not finite")
        result.append(number)
    return tuple(result)


def _is_movable(parameter) -> bool:
    if not parameter.optimizable:
        return False
    return not (
        parameter.lower is not None
        and parameter.upper is not None
        and parameter.lower == parameter.upper
    )


def _predict(
    expression: Expr,
    rows: tuple[Mapping[str, float], ...],
) -> tuple[float, ...]:
    predictions = []
    for index, variables in enumerate(rows):
        try:
            predictions.append(expression.evaluate(variables))
        except ExpressionEvaluationError as error:
            raise _InvalidCandidate(
                f"invalid expression at observation {index}: {error}"
            ) from error
    return tuple(predictions)


def _mean_squared_error(
    predictions: tuple[float, ...],
    targets: tuple[float, ...],
) -> float:
    try:
        value = math.fsum(
            (target - prediction) ** 2
            for prediction, target in zip(predictions, targets, strict=True)
        ) / len(targets)
    except OverflowError:
        return math.inf
    return value if math.isfinite(value) else math.inf


def _with_parameters(expression: Expr, values: Mapping[str, float]) -> Expr:
    result = expression
    for path, node in tuple(iter_subtrees(expression)):
        if not isinstance(node, ParameterNode):
            continue
        if node.parameter.name not in values:
            continue
        parameter = replace(
            node.parameter,
            value=float(values[node.parameter.name]),
        )
        result = replace_subtree(result, path, ParameterNode(parameter))
    return result


def _lower_bound(parameter) -> float:
    return -math.inf if parameter.lower is None else parameter.lower


def _upper_bound(parameter) -> float:
    return math.inf if parameter.upper is None else parameter.upper


def _linear_partition(
    expression: Expr,
    names: tuple[str, ...],
) -> tuple[tuple[str, ...], _AffineForm | None]:
    """Greedily select a compatible set of affine linear parameters."""

    accepted = []
    form = None
    for name in names:
        trial_names = frozenset((*accepted, name))
        trial_form = _affine_form(expression, trial_names)
        if trial_form is not None:
            accepted.append(name)
            form = trial_form
    return tuple(accepted), form


def _affine_form(
    expression: Expr,
    names: frozenset[str],
) -> _AffineForm | None:
    if isinstance(expression, ParameterNode):
        if expression.parameter.name in names:
            return _AffineForm(
                Constant(0),
                {expression.parameter.name: Constant(1)},
            )
        return _AffineForm(expression, {})
    if isinstance(expression, (Variable, Constant)):
        return _AffineForm(expression, {})
    if isinstance(expression, Power):
        if _contains_parameter(expression, names):
            return None
        return _AffineForm(expression, {})
    if isinstance(expression, Unary):
        if not _contains_parameter(expression, names):
            return _AffineForm(expression, {})
        if expression.function != "neg":
            return None
        operand = _affine_form(expression.operand, names)
        if operand is None:
            return None
        return _scale_affine(operand, Constant(-1))
    if not isinstance(expression, Binary):
        raise TypeError(f"unsupported expression node: {type(expression)!r}")

    left_has = _contains_parameter(expression.left, names)
    right_has = _contains_parameter(expression.right, names)
    if not left_has and not right_has:
        return _AffineForm(expression, {})
    if expression.operator in ("add", "sub"):
        left = _affine_form(expression.left, names)
        right = _affine_form(expression.right, names)
        if left is None or right is None:
            return None
        return _combine_affine(left, right, expression.operator)
    if expression.operator == "mul":
        if left_has and right_has:
            return None
        if left_has:
            left = _affine_form(expression.left, names)
            if left is None:
                return None
            return _scale_affine(left, expression.right)
        right = _affine_form(expression.right, names)
        if right is None:
            return None
        return _scale_affine(right, expression.left)
    if expression.operator == "div" and not right_has:
        numerator = _affine_form(expression.left, names)
        if numerator is None:
            return None
        factor = Binary("div", Constant(1), expression.right)
        return _scale_affine(numerator, factor)
    return None


def _contains_parameter(expression: Expr, names: frozenset[str]) -> bool:
    return any(
        isinstance(node, ParameterNode) and node.parameter.name in names
        for node in expression.walk()
    )


def _combine_affine(
    left: _AffineForm,
    right: _AffineForm,
    operator: str,
) -> _AffineForm:
    coefficients = {}
    for name in left.coefficients.keys() | right.coefficients.keys():
        left_term = left.coefficients.get(name)
        right_term = right.coefficients.get(name)
        if left_term is None:
            term = right_term
            if operator == "sub":
                term = Binary("mul", Constant(-1), term)
        elif right_term is None:
            term = left_term
        else:
            term = Binary(operator, left_term, right_term)
        coefficients[name] = term
    return _AffineForm(
        Binary(operator, left.offset, right.offset),
        coefficients,
    )


def _scale_affine(form: _AffineForm, factor: Expr) -> _AffineForm:
    return _AffineForm(
        Binary("mul", factor, form.offset),
        {
            name: Binary("mul", factor, coefficient)
            for name, coefficient in form.coefficients.items()
        },
    )


def _invalid_result(
    expression: Expr,
    method: str,
    started: float,
    index: int,
    error: Exception,
) -> OptimizationResult:
    return _result(
        expression,
        (),
        math.inf,
        1,
        0,
        "invalid",
        method,
        started,
        f"invalid expression at observation {index}: {error}",
    )


def _result(
    expression: Expr,
    predictions: tuple[float, ...],
    mse: float,
    objective_evaluations: int,
    iterations: int,
    status: str,
    method: str,
    started: float,
    message: str,
) -> OptimizationResult:
    return OptimizationResult(
        expression=expression,
        predictions=predictions,
        mse=mse,
        objective_evaluations=objective_evaluations,
        iterations=iterations,
        status=status,
        method=method,
        elapsed_seconds=time.perf_counter() - started,
        message=message,
    )
