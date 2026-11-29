"""Explicit causal feature construction for chronological observations."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType

from symbolic_regression.data import Observation


@dataclass(frozen=True, slots=True)
class ElapsedTimeFeature:
    """Elapsed time from the first observation divided by unit_seconds."""

    name: str
    unit_seconds: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.unit_seconds) or self.unit_seconds <= 0:
            raise ValueError("elapsed time unit must be finite and positive")


@dataclass(frozen=True, slots=True)
class TargetLagFeature:
    """An actual target value from at least one observation in the past."""

    name: str
    lag: int

    def __post_init__(self) -> None:
        if not isinstance(self.lag, int) or isinstance(self.lag, bool):
            raise ValueError("target lag must be an integer")
        if self.lag < 1:
            raise ValueError("target lag must be at least one")


@dataclass(frozen=True, slots=True)
class CurrentColumnFeature:
    """A numeric CSV column declared available at the forecast origin."""

    name: str
    column: str

    def __post_init__(self) -> None:
        if not self.column:
            raise ValueError("source column must not be empty")


FeatureConfig = ElapsedTimeFeature | TargetLagFeature | CurrentColumnFeature


@dataclass(frozen=True, slots=True)
class FeatureProviderConfig:
    """Complete mapping of feature names to expression variables."""

    features: tuple[FeatureConfig, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "features", tuple(self.features))
        if not self.features:
            raise ValueError("at least one feature is required")
        supported = (
            ElapsedTimeFeature,
            TargetLagFeature,
            CurrentColumnFeature,
        )
        if any(
            not isinstance(feature, supported) for feature in self.features
        ):
            raise TypeError("unsupported feature configuration")
        names = [feature.name for feature in self.features]
        if any(not name for name in names):
            raise ValueError("feature names must not be empty")
        if len(set(names)) != len(names):
            raise ValueError("feature names must be unique")


@dataclass(frozen=True, slots=True)
class FeatureObservation:
    timestamp: datetime
    variables: Mapping[str, float]
    target: float
    source_index: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "variables",
            MappingProxyType(dict(self.variables)),
        )


@dataclass(frozen=True, slots=True)
class FeatureDataset:
    observations: tuple[FeatureObservation, ...]
    dropped_initial_rows: int
    history_mode: str

    @property
    def variables(self) -> tuple[Mapping[str, float], ...]:
        return tuple(item.variables for item in self.observations)

    @property
    def targets(self) -> tuple[float, ...]:
        return tuple(item.target for item in self.observations)

    @property
    def timestamps(self) -> tuple[datetime, ...]:
        return tuple(item.timestamp for item in self.observations)


class FeatureProvider:
    """Build features without current or future target leakage."""

    def __init__(
        self,
        config: FeatureProviderConfig,
        target_column: str,
    ) -> None:
        if not target_column:
            raise ValueError("target column must not be empty")
        for feature in config.features:
            if (
                isinstance(feature, CurrentColumnFeature)
                and feature.column == target_column
            ):
                raise ValueError(
                    "current target column is forbidden; use TargetLagFeature"
                )
        self.config = config
        self.target_column = target_column

    def transform(self, observations: Sequence[Observation]) -> FeatureDataset:
        if not observations:
            raise ValueError("at least one observation is required")
        _validate_chronology(observations)
        lag = max(
            (
                feature.lag
                for feature in self.config.features
                if isinstance(feature, TargetLagFeature)
            ),
            default=0,
        )
        rows = []
        for index in range(lag, len(observations)):
            observation = observations[index]
            variables = {
                feature.name: self._feature_value(feature, observations, index)
                for feature in self.config.features
            }
            rows.append(
                FeatureObservation(
                    timestamp=observation.timestamp,
                    variables=variables,
                    target=observation.target,
                    source_index=index,
                )
            )
        if not rows:
            raise ValueError("lag history consumes all observations")
        return FeatureDataset(
            observations=tuple(rows),
            dropped_initial_rows=lag,
            history_mode="actual" if lag else "none",
        )

    def _feature_value(
        self,
        feature: FeatureConfig,
        observations: Sequence[Observation],
        index: int,
    ) -> float:
        if isinstance(feature, ElapsedTimeFeature):
            elapsed = observations[index].timestamp - observations[0].timestamp
            return elapsed.total_seconds() / feature.unit_seconds
        if isinstance(feature, TargetLagFeature):
            return observations[index - feature.lag].target
        value = observations[index].source.get(feature.column)
        if value is None:
            raise ValueError(
                f"missing source column {feature.column!r} at row {index}"
            )
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"source column {feature.column!r} at row {index} "
                "is not numeric"
            ) from error
        if not math.isfinite(number):
            raise ValueError(
                f"source column {feature.column!r} at row {index} "
                "is not finite"
            )
        return number


def _validate_chronology(observations: Sequence[Observation]) -> None:
    try:
        invalid = any(
            current.timestamp <= previous.timestamp
            for previous, current in zip(
                observations,
                observations[1:],
                strict=False,
            )
        )
    except TypeError as error:
        raise ValueError(
            "observations have incompatible timestamps"
        ) from error
    if invalid:
        raise ValueError(
            "observations must have strictly increasing timestamps"
        )
