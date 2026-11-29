"""Strict JSON configuration loading for the complete experiment runner."""

from __future__ import annotations

import argparse
import copy
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from symbolic_regression.features import (
    CurrentColumnFeature,
    ElapsedTimeFeature,
    FeatureProviderConfig,
    TargetLagFeature,
)


_SECTION_FIELDS = {
    "data": {
        "csv": "csv",
        "timestamp_column": "timestamp_column",
        "target_column": "target_column",
        "timestamp_format": "timestamp_format",
    },
    "partition": {
        "holdout_size": "holdout_size",
        "folds": "folds",
        "validation_size": "validation_size",
    },
    "generator": {
        "min_depth": "min_depth",
        "max_depth": "max_depth",
        "max_nodes": "max_nodes",
        "unary_functions": "unary_functions",
        "binary_operators": "binary_operators",
        "include_power": "include_power",
        "variable_probability": "variable_probability",
        "parameter_probability": "parameter_probability",
        "leaf_probability": "leaf_probability",
        "constant_lower": "constant_lower",
        "constant_upper": "constant_upper",
        "exponent_lower": "exponent_lower",
        "exponent_upper": "exponent_upper",
    },
    "gp": {
        "population_size": "population_size",
        "generations": "generations",
        "seed": "seed",
        "elite_size": "elite_size",
        "max_parameters": "max_parameters",
        "crossover_probability": "crossover_probability",
        "point_mutation_probability": "point_mutation_probability",
        "subtree_mutation_probability": "subtree_mutation_probability",
        "parameter_mutation_probability": "parameter_mutation_probability",
        "tournament_size": "tournament_size",
        "max_initialization_attempts": "max_initialization_attempts",
        "max_generation_attempts": "max_generation_attempts",
        "parameter_mutation_scale": "parameter_mutation_scale",
        "max_operator_attempts": "max_operator_attempts",
        "node_weight": "node_weight",
        "parameter_weight": "parameter_weight",
        "nonlinear_parameter_weight": "nonlinear_parameter_weight",
        "minimum_relative_rmse_improvement": (
            "minimum_relative_rmse_improvement"
        ),
        "rmse_tolerance": "rmse_tolerance",
    },
    "optimization": {
        "max_evaluations": "max_evaluations",
        "tolerance": "optimization_tolerance",
    },
    "corridor": {
        "reference": "corridor_reference",
        "minimum_coverage": "minimum_coverage",
    },
    "output": {
        "output_dir": "output_dir",
        "report": "report",
        "run_id": "run_id",
        "no_animation": "no_animation",
        "animation_fps": "animation_fps",
    },
}

_PATH_FIELDS = {
    ("data", "csv"),
    ("output", "output_dir"),
    ("output", "report"),
}

_FEATURE_TYPES = {
    "ElapsedTimeFeature": ElapsedTimeFeature,
    "elapsed_time": ElapsedTimeFeature,
    "TargetLagFeature": TargetLagFeature,
    "target_lag": TargetLagFeature,
    "CurrentColumnFeature": CurrentColumnFeature,
    "current_column": CurrentColumnFeature,
}

_FEATURE_FIELDS = {
    ElapsedTimeFeature: {"type", "name", "unit_seconds"},
    TargetLagFeature: {"type", "name", "lag"},
    CurrentColumnFeature: {"type", "name", "column"},
}


def apply_config_file(arguments: argparse.Namespace) -> argparse.Namespace:
    """Merge a JSON file over CLI defaults without mutating the input."""

    result = copy.copy(arguments)
    config_name = getattr(arguments, "config", None)
    if config_name is None:
        return result

    path = Path(config_name).resolve()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"invalid JSON config at line {error.lineno}: {error.msg}"
        ) from error
    if not isinstance(payload, Mapping):
        raise ValueError("experiment config root must be a JSON object")

    allowed = {"data", "features", *_SECTION_FIELDS}
    _reject_unknown(payload, allowed, "root")
    result.config = str(path)
    result.feature_definitions = None

    for section, fields in _SECTION_FIELDS.items():
        if section not in payload:
            continue
        values = payload[section]
        if not isinstance(values, Mapping):
            raise ValueError(f"config section {section!r} must be an object")
        _reject_unknown(values, set(fields), section)
        for key, value in values.items():
            if (section, key) in _PATH_FIELDS and value is not None:
                value = _resolve_path(path.parent, value)
            setattr(result, fields[key], value)

    if "features" in payload:
        features = payload["features"]
        if isinstance(features, str):
            result.features = features
        else:
            if not isinstance(features, Sequence) or isinstance(
                features,
                (bytes, bytearray),
            ):
                raise ValueError("features must be a preset name or an array")
            result.features = "custom"
            result.feature_definitions = tuple(features)
    return result


def custom_feature_config(
    arguments: argparse.Namespace,
) -> FeatureProviderConfig | None:
    """Build custom features, or return None when a preset was requested."""

    definitions = getattr(arguments, "feature_definitions", None)
    if definitions is None:
        return None
    features = tuple(_feature_from_dict(item) for item in definitions)
    return FeatureProviderConfig(features=features)


def _feature_from_dict(value: Any):
    if not isinstance(value, Mapping):
        raise ValueError("each feature must be a JSON object")
    feature_type = value.get("type")
    if feature_type not in _FEATURE_TYPES:
        raise ValueError(f"unknown feature type: {feature_type!r}")
    cls = _FEATURE_TYPES[feature_type]
    _reject_unknown(value, _FEATURE_FIELDS[cls], f"feature {feature_type}")
    expected = _FEATURE_FIELDS[cls]
    missing = expected.difference(value)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"feature {feature_type} is missing: {names}")
    arguments = {
        key: item
        for key, item in value.items()
        if key != "type"
    }
    try:
        return cls(**arguments)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid feature {feature_type}: {error}") from error


def _reject_unknown(
    values: Mapping,
    allowed: set[str],
    label: str,
) -> None:
    unknown = set(values).difference(allowed)
    if unknown:
        names = ", ".join(sorted(str(item) for item in unknown))
        raise ValueError(f"unknown config keys in {label}: {names}")


def _resolve_path(base: Path, value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("configured paths must be non-empty strings")
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    return str(path.resolve())
