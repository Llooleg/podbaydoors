"""Strict CSV loading and chronological observation validation."""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class DataLoaderConfig:
    """Required CSV schema and an optional explicit strptime format."""

    timestamp_column: str
    target_column: str
    timestamp_format: str | None = None

    def __post_init__(self) -> None:
        if not self.timestamp_column or not self.target_column:
            raise ValueError("timestamp and target columns must not be empty")
        if self.timestamp_column == self.target_column:
            raise ValueError("timestamp and target columns must differ")
        if self.timestamp_format == "":
            raise ValueError("timestamp format must not be empty")


@dataclass(frozen=True, slots=True)
class Observation:
    """One immutable source observation with a numeric target."""

    timestamp: datetime
    target: float
    source: Mapping[str, str]

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, datetime):
            raise TypeError("observation timestamp must be a datetime")
        if not math.isfinite(self.target):
            raise ValueError("observation target must be finite")
        object.__setattr__(
            self,
            "source",
            MappingProxyType(dict(self.source)),
        )


class DataLoader:
    """Load, validate, and chronologically sort a CSV file."""

    def __init__(self, config: DataLoaderConfig) -> None:
        self.config = config

    def load(self, path: str | Path) -> tuple[Observation, ...]:
        observations = []
        with Path(path).open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            self._validate_header(reader.fieldnames)
            for row_number, row in enumerate(reader, start=2):
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"malformed CSV row {row_number}")
                timestamp = self._parse_timestamp(
                    row[self.config.timestamp_column],
                    row_number,
                )
                target = _parse_finite_float(
                    row[self.config.target_column],
                    "target",
                    row_number,
                )
                observations.append(Observation(timestamp, target, row))

        if not observations:
            raise ValueError("CSV contains no observations")
        _validate_timezone_consistency(observations)
        observations.sort(key=lambda observation: observation.timestamp)
        _reject_duplicate_timestamps(observations)
        return tuple(observations)

    def _validate_header(self, fieldnames: list[str] | None) -> None:
        if not fieldnames:
            raise ValueError("CSV header is missing")
        if any(not name for name in fieldnames):
            raise ValueError("CSV column names must not be empty")
        if len(set(fieldnames)) != len(fieldnames):
            raise ValueError("CSV column names must be unique")
        required = {self.config.timestamp_column, self.config.target_column}
        missing = required.difference(fieldnames)
        if missing:
            names = ", ".join(sorted(missing))
            raise ValueError(f"CSV is missing required columns: {names}")

    def _parse_timestamp(self, value: str, row_number: int) -> datetime:
        text = value.strip()
        try:
            if self.config.timestamp_format is not None:
                return datetime.strptime(text, self.config.timestamp_format)
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            return datetime.fromisoformat(text)
        except ValueError as error:
            raise ValueError(
                f"invalid timestamp at CSV row {row_number}"
            ) from error


def _parse_finite_float(value: str, label: str, row_number: int) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{label} at CSV row {row_number} is not numeric"
        ) from error
    if not math.isfinite(number):
        raise ValueError(f"{label} at CSV row {row_number} is not finite")
    return number


def _validate_timezone_consistency(
    observations: list[Observation],
) -> None:
    awareness = {
        observation.timestamp.utcoffset() is not None
        for observation in observations
    }
    if len(awareness) != 1:
        raise ValueError("CSV mixes naive and timezone-aware timestamps")


def _reject_duplicate_timestamps(observations: list[Observation]) -> None:
    for previous, current in zip(observations, observations[1:], strict=False):
        if previous.timestamp == current.timestamp:
            raise ValueError("CSV contains duplicate timestamps")
