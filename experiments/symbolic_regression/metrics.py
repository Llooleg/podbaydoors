"""Regression metrics and explicit five-percent corridor evaluation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


CORRIDOR_FRACTION = 0.05


@dataclass(frozen=True, slots=True)
class CorridorConfig:
    """Required acceptance criterion; no reference or coverage is assumed."""

    reference: str
    minimum_coverage: float

    def __post_init__(self) -> None:
        if self.reference not in ("actual", "prediction"):
            raise ValueError(
                "corridor reference must be 'actual' or 'prediction'"
            )
        if not math.isfinite(self.minimum_coverage):
            raise ValueError("minimum corridor coverage must be finite")
        if not 0 <= self.minimum_coverage <= 1:
            raise ValueError(
                "minimum corridor coverage must be between zero and one"
            )


@dataclass(frozen=True, slots=True)
class MetricsResult:
    """Metrics for exactly one train, validation, or test partition."""

    count: int
    errors: tuple[float, ...]
    mae: float
    mse: float
    mape: float
    rmse: float
    error_variance: float
    relative_errors_actual: tuple[float, ...]
    relative_errors_prediction: tuple[float, ...]
    coverage_5_actual: float
    coverage_5_prediction: float
    corridor_fraction: float
    corridor_reference: str
    minimum_coverage: float
    corridor_coverage: float
    corridor_satisfied: bool
    within_corridor: tuple[bool, ...]
    undefined_actual_count: int
    undefined_prediction_count: int
    mape_reason: str | None
    error_variance_reason: str | None

    @property
    def undefined_corridor_count(self) -> int:
        if self.corridor_reference == "actual":
            return self.undefined_actual_count
        return self.undefined_prediction_count


class MetricsEvaluator:
    """Calculate all required metrics without mixing data partitions."""

    def __init__(self, corridor: CorridorConfig) -> None:
        self.corridor = corridor

    def evaluate(
        self,
        actual: Sequence[float],
        predictions: Sequence[float],
    ) -> MetricsResult:
        actual_values, prediction_values = _validated_pair(actual, predictions)
        count = len(actual_values)
        errors = tuple(
            actual_value - prediction
            for actual_value, prediction in zip(
                actual_values,
                prediction_values,
                strict=True,
            )
        )
        absolute_errors = tuple(abs(error) for error in errors)
        mae = math.fsum(absolute_errors) / count
        mse = math.fsum(error * error for error in errors) / count

        if 0 in actual_values:
            mape = math.nan
            mape_reason = "MAPE is undefined when actual values contain zero"
        else:
            mape = 100 * math.fsum(
                absolute_error / abs(actual_value)
                for absolute_error, actual_value in zip(
                    absolute_errors,
                    actual_values,
                    strict=True,
                )
            ) / count
            mape_reason = None

        if count < 2:
            error_variance = math.nan
            variance_reason = (
                "sample error variance requires at least two observations"
            )
        else:
            mean_error = math.fsum(errors) / count
            error_variance = math.fsum(
                (error - mean_error) ** 2 for error in errors
            ) / (count - 1)
            variance_reason = None

        relative_actual = _relative_errors(errors, actual_values)
        relative_prediction = _relative_errors(errors, prediction_values)
        coverage_actual = _coverage(relative_actual)
        coverage_prediction = _coverage(relative_prediction)
        selected_relative = (
            relative_actual
            if self.corridor.reference == "actual"
            else relative_prediction
        )
        within_corridor = tuple(
            _is_within(value) for value in selected_relative
        )
        corridor_coverage = (
            coverage_actual
            if self.corridor.reference == "actual"
            else coverage_prediction
        )

        return MetricsResult(
            count=count,
            errors=errors,
            mae=mae,
            mse=mse,
            mape=mape,
            rmse=math.sqrt(mse),
            error_variance=error_variance,
            relative_errors_actual=relative_actual,
            relative_errors_prediction=relative_prediction,
            coverage_5_actual=coverage_actual,
            coverage_5_prediction=coverage_prediction,
            corridor_fraction=CORRIDOR_FRACTION,
            corridor_reference=self.corridor.reference,
            minimum_coverage=self.corridor.minimum_coverage,
            corridor_coverage=corridor_coverage,
            corridor_satisfied=(
                corridor_coverage >= self.corridor.minimum_coverage
            ),
            within_corridor=within_corridor,
            undefined_actual_count=_undefined_count(relative_actual),
            undefined_prediction_count=_undefined_count(relative_prediction),
            mape_reason=mape_reason,
            error_variance_reason=variance_reason,
        )


def _validated_pair(
    actual: Sequence[float],
    predictions: Sequence[float],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if len(actual) != len(predictions):
        raise ValueError(
            "actual values and predictions must have equal length"
        )
    if len(actual) == 0:
        raise ValueError("at least one observation is required")
    return (
        _validated_values(actual, "actual"),
        _validated_values(predictions, "prediction"),
    )


def _validated_values(
    values: Sequence[float],
    label: str,
) -> tuple[float, ...]:
    result = []
    for index, value in enumerate(values):
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{label} value at index {index} is not numeric"
            ) from error
        if not math.isfinite(number):
            raise ValueError(f"{label} value at index {index} is not finite")
        result.append(number)
    return tuple(result)


def _relative_errors(
    errors: tuple[float, ...],
    denominators: tuple[float, ...],
) -> tuple[float, ...]:
    return tuple(
        math.nan if denominator == 0 else abs(error) / abs(denominator)
        for error, denominator in zip(errors, denominators, strict=True)
    )


def _is_within(relative_error: float) -> bool:
    return (
        not math.isnan(relative_error)
        and relative_error <= CORRIDOR_FRACTION
    )


def _coverage(relative_errors: tuple[float, ...]) -> float:
    hits = sum(_is_within(value) for value in relative_errors)
    return hits / len(relative_errors)


def _undefined_count(relative_errors: tuple[float, ...]) -> int:
    return sum(math.isnan(value) for value in relative_errors)
