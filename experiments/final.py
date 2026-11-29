"""Run the complete frozen-holdout symbolic-regression experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any, Mapping, Sequence

from symbolic_regression import (
    CorridorConfig,
    DataLoader,
    DataLoaderConfig,
    ElapsedTimeFeature,
    Expr,
    FeatureDataset,
    FeatureProvider,
    FeatureProviderConfig,
    GPConfig,
    GPExecutionError,
    MetricsEvaluator,
    MetricsResult,
    OptimizationConfig,
    ParameterOptimizer,
    SearchResult,
    TargetLagFeature,
    TemporalSearch,
    TemporalSearchResult,
    TreeGeneratorConfig,
    expression_from_dict,
    make_time_splits,
)
from symbolic_regression.experiment_config import (
    apply_config_file,
    custom_feature_config,
)
from symbolic_regression.visualization import (
    save_result_plots,
    save_search_animation,
)


@dataclass(frozen=True, slots=True)
class ExperimentArtifacts:
    """Verified outputs and frozen results from one experiment run."""

    output_dir: Path
    final_expression: Expr
    development_metrics: MetricsResult
    control_metrics: MetricsResult
    search: TemporalSearchResult
    plot_paths: Mapping[str, Path]
    animation_path: Path | None


def feature_config(name: str) -> FeatureProviderConfig:
    """Build an explicitly named causal feature preset."""

    if name == "time_lag":
        features = (
            ElapsedTimeFeature(name="x", unit_seconds=30.0),
            TargetLagFeature(name="lag_1", lag=1),
        )
    elif name == "time":
        features = (ElapsedTimeFeature(name="x", unit_seconds=30.0),)
    elif name == "lag":
        features = (TargetLagFeature(name="lag_1", lag=1),)
    else:
        raise ValueError(f"unknown feature preset: {name}")
    return FeatureProviderConfig(features=features)


def search_configs(
    variables: tuple[str, ...],
    arguments: argparse.Namespace,
) -> tuple[
    TreeGeneratorConfig,
    GPConfig,
    OptimizationConfig,
    CorridorConfig,
]:
    """Return the complete, visible search configuration."""

    generator_options = {
        "min_depth": getattr(arguments, "min_depth", 1),
        "max_depth": getattr(arguments, "max_depth", 4),
        "max_nodes": getattr(arguments, "max_nodes", 15),
        "variable_probability": getattr(
            arguments,
            "variable_probability",
            0.65,
        ),
        "parameter_probability": getattr(
            arguments,
            "parameter_probability",
            0.65,
        ),
        "leaf_probability": getattr(arguments, "leaf_probability", 0.3),
        "constant_lower": getattr(arguments, "constant_lower", -30.0),
        "constant_upper": getattr(arguments, "constant_upper", 30.0),
        "exponent_lower": getattr(arguments, "exponent_lower", -2.0),
        "exponent_upper": getattr(arguments, "exponent_upper", 2.0),
        "include_power": getattr(arguments, "include_power", True),
    }
    for name in ("unary_functions", "binary_operators"):
        value = getattr(arguments, name, None)
        if value is not None:
            generator_options[name] = value
    generator = TreeGeneratorConfig(
        variables=variables,
        **generator_options,
    )
    gp = GPConfig(
        population_size=arguments.population_size,
        generations=arguments.generations,
        seed=arguments.seed,
        elite_size=getattr(arguments, "elite_size", 2),
        max_parameters=getattr(arguments, "max_parameters", 6),
        crossover_probability=getattr(
            arguments,
            "crossover_probability",
            0.45,
        ),
        point_mutation_probability=getattr(
            arguments,
            "point_mutation_probability",
            0.2,
        ),
        subtree_mutation_probability=getattr(
            arguments,
            "subtree_mutation_probability",
            0.25,
        ),
        parameter_mutation_probability=getattr(
            arguments,
            "parameter_mutation_probability",
            0.1,
        ),
        tournament_size=getattr(arguments, "tournament_size", 3),
        max_initialization_attempts=getattr(
            arguments,
            "max_initialization_attempts",
            400,
        ),
        max_generation_attempts=getattr(
            arguments,
            "max_generation_attempts",
            400,
        ),
        parameter_mutation_scale=getattr(
            arguments,
            "parameter_mutation_scale",
            0.15,
        ),
        max_operator_attempts=getattr(
            arguments,
            "max_operator_attempts",
            50,
        ),
        node_weight=getattr(arguments, "node_weight", 1.0),
        parameter_weight=getattr(arguments, "parameter_weight", 0.5),
        nonlinear_parameter_weight=getattr(
            arguments,
            "nonlinear_parameter_weight",
            0.5,
        ),
        minimum_relative_rmse_improvement=getattr(
            arguments,
            "minimum_relative_rmse_improvement",
            0.05,
        ),
        rmse_tolerance=getattr(arguments, "rmse_tolerance", 1e-9),
    )
    optimization = OptimizationConfig(
        max_evaluations=arguments.max_evaluations,
        tolerance=getattr(arguments, "optimization_tolerance", 1e-9),
    )
    corridor = CorridorConfig(
        reference=arguments.corridor_reference,
        minimum_coverage=arguments.minimum_coverage,
    )
    return generator, gp, optimization, corridor


def run_experiment(arguments: argparse.Namespace) -> ExperimentArtifacts:
    """Execute search, freeze a refit model, and evaluate control once."""

    arguments = apply_config_file(arguments)
    csv_path = Path(arguments.csv).resolve()
    observations = DataLoader(
        DataLoaderConfig(
            timestamp_column=arguments.timestamp_column,
            target_column=arguments.target_column,
            timestamp_format=arguments.timestamp_format,
        )
    ).load(csv_path)
    features = custom_feature_config(arguments)
    if features is None:
        features = feature_config(arguments.features)
    dataset = FeatureProvider(
        features,
        target_column=arguments.target_column,
    ).transform(observations)
    variables = tuple(item.name for item in features.features)
    development_size, splits = _partition(dataset, arguments)
    generator, gp, optimization, corridor = search_configs(
        variables,
        arguments,
    )

    created_at = datetime.now().astimezone()
    run_id = arguments.run_id or (
        created_at.strftime("%Y%m%dT%H%M%S%z") + f"_seed{arguments.seed}"
    )
    output_dir = Path(arguments.output_dir).resolve() / run_id
    if output_dir.exists():
        raise FileExistsError(f"run directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    configuration = _configuration(
        arguments,
        run_id,
        created_at,
        csv_path,
        dataset,
        features,
        development_size,
        splits,
        generator,
        gp,
        optimization,
        corridor,
    )
    configuration["config_hash"] = _hash_payload(configuration)
    _write_json(output_dir / "config.json", configuration)
    _print_configuration(
        dataset,
        development_size,
        splits,
        gp,
        corridor,
    )

    report_path = Path(arguments.report).resolve()
    try:
        development_rows = dataset.variables[:development_size]
        development_targets = dataset.targets[:development_size]
        search = TemporalSearch(
            splits=splits,
            generator_config=generator,
            config=gp,
            optimization_config=optimization,
            corridor_config=corridor,
        ).run(development_rows, development_targets)
        selected = search.selected_candidate
        if selected is None:
            raise RuntimeError(
                f"no final structure: {search.selection_status}"
            )

        refit = ParameterOptimizer(optimization).optimize(
            selected.source.expression,
            development_rows,
            development_targets,
        )
        if refit.status not in ("converged", "evaluation_limit"):
            raise RuntimeError(
                f"final refit failed with status {refit.status}: "
                f"{refit.message}"
            )

        # Serialization round-trip freezes the selected structure and values.
        final_expression = expression_from_dict(refit.expression.to_dict())
        formula_hash = _hash_payload(final_expression.to_dict())
        evaluator = MetricsEvaluator(corridor)
        development_metrics = evaluator.evaluate(
            development_targets,
            refit.predictions,
        )

        control_targets = dataset.targets[development_size:]
        control_predictions = tuple(
            final_expression.evaluate(row)
            for row in dataset.variables[development_size:]
        )
        control_metrics = evaluator.evaluate(
            control_targets,
            control_predictions,
        )
        all_predictions = refit.predictions + control_predictions

        _write_json(
            output_dir / "formula.json",
            {
                "formula_hash": formula_hash,
                "config_hash": configuration["config_hash"],
                "selection_status": search.selection_status,
                "selection_rule": search.selection_rule,
                "expression": final_expression.to_dict(),
                "readable": final_expression.format(),
                "resolved": final_expression.format(resolve_parameters=True),
                "parameters": [
                    parameter.to_dict()
                    for parameter in final_expression.parameters().values()
                ],
                "complexity": asdict(final_expression.complexity()),
                "refit": _optimization_dict(refit),
            },
        )
        _write_json(
            output_dir / "metrics.json",
            {
                "run_id": run_id,
                "development": _metrics_dict(development_metrics),
                "control": _metrics_dict(control_metrics),
                "control_evaluated_after_freeze": True,
                "selected_cross_validation": _selected_metrics(selected),
            },
        )
        _write_json(output_dir / "search.json", _search_dict(search))
        _write_predictions(
            output_dir / "predictions.csv",
            dataset,
            development_size,
            all_predictions,
            development_metrics,
            control_metrics,
        )
        _write_validation_predictions(
            output_dir / "validation_predictions.csv",
            dataset,
            search,
        )
        plot_paths = save_result_plots(
            output_dir,
            dataset.targets,
            all_predictions,
            development_size,
            search,
            corridor,
        )
        animation_path = None
        if not arguments.no_animation:
            animation_path = save_search_animation(
                search,
                output_dir / "search_process.gif",
                fps=arguments.animation_fps,
            )
        _append_report(
            report_path,
            output_dir,
            configuration,
            search,
            final_expression,
            formula_hash,
            refit,
            development_metrics,
            control_metrics,
            plot_paths,
            animation_path,
        )
    except (
        ArithmeticError,
        GPExecutionError,
        RuntimeError,
        ValueError,
    ) as error:
        _append_failure_report(
            report_path,
            output_dir,
            configuration,
            error,
        )
        raise

    return ExperimentArtifacts(
        output_dir=output_dir,
        final_expression=final_expression,
        development_metrics=development_metrics,
        control_metrics=control_metrics,
        search=search,
        plot_paths=plot_paths,
        animation_path=animation_path,
    )


def _partition(dataset: FeatureDataset, arguments: argparse.Namespace):
    count = len(dataset.observations)
    if arguments.holdout_size < 1:
        raise ValueError("holdout size must be at least one")
    development_size = count - arguments.holdout_size
    if development_size < 1:
        raise ValueError("holdout consumes all feature observations")
    initial_train_size = (
        development_size
        - arguments.folds * arguments.validation_size
    )
    if initial_train_size < 4:
        raise ValueError(
            "initial training window must contain at least four rows; "
            "reduce folds, validation size, or holdout size"
        )
    splits = make_time_splits(
        development_size,
        initial_train_size=initial_train_size,
        validation_size=arguments.validation_size,
        step_size=arguments.validation_size,
    )
    if len(splits) != arguments.folds:
        raise ValueError("requested folds do not fit the development data")
    return development_size, splits


def _configuration(
    arguments: argparse.Namespace,
    run_id: str,
    created_at: datetime,
    csv_path: Path,
    dataset: FeatureDataset,
    features: FeatureProviderConfig,
    development_size: int,
    splits,
    generator: TreeGeneratorConfig,
    gp: GPConfig,
    optimization: OptimizationConfig,
    corridor: CorridorConfig,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "created_at": created_at.isoformat(),
        "source_config": getattr(arguments, "config", None),
        "data": {
            "csv_path": str(csv_path),
            "timestamp_column": arguments.timestamp_column,
            "target_column": arguments.target_column,
            "timestamp_format": arguments.timestamp_format,
            "source_observation_count": len(observations_from(dataset)),
            "feature_observation_count": len(dataset.observations),
            "dropped_initial_rows": dataset.dropped_initial_rows,
            "history_mode": dataset.history_mode,
        },
        "features": [
            {"type": type(item).__name__, **asdict(item)}
            for item in features.features
        ],
        "partition": {
            "development_size": development_size,
            "control_size": len(dataset.observations) - development_size,
            "mode": "expanding_train_actual_history",
            "splits": [asdict(split) for split in splits],
        },
        "generator": asdict(generator),
        "gp": asdict(gp),
        "optimization": asdict(optimization),
        "corridor": asdict(corridor),
        "output": {
            "output_dir": str(Path(arguments.output_dir).resolve()),
            "report": str(Path(arguments.report).resolve()),
            "no_animation": arguments.no_animation,
            "animation_fps": arguments.animation_fps,
        },
        "dependency_versions": {
            name: version(name)
            for name in ("numpy", "scipy", "matplotlib", "Pillow")
        },
    }


def observations_from(dataset: FeatureDataset):
    """Recover source count without exposing any observation values."""

    last_source_index = dataset.observations[-1].source_index
    return range(last_source_index + 1)


def _metrics_dict(metrics: MetricsResult) -> dict[str, Any]:
    return {
        "count": metrics.count,
        "mae": metrics.mae,
        "mse": metrics.mse,
        "mape": metrics.mape,
        "rmse": metrics.rmse,
        "error_variance": metrics.error_variance,
        "coverage_5_actual": metrics.coverage_5_actual,
        "coverage_5_prediction": metrics.coverage_5_prediction,
        "corridor_fraction": metrics.corridor_fraction,
        "corridor_reference": metrics.corridor_reference,
        "minimum_coverage": metrics.minimum_coverage,
        "corridor_coverage": metrics.corridor_coverage,
        "corridor_satisfied": metrics.corridor_satisfied,
        "undefined_actual_count": metrics.undefined_actual_count,
        "undefined_prediction_count": metrics.undefined_prediction_count,
        "mape_reason": metrics.mape_reason,
        "error_variance_reason": metrics.error_variance_reason,
    }


def _optimization_dict(result) -> dict[str, Any]:
    return {
        "status": result.status,
        "method": result.method,
        "mse": result.mse,
        "rmse": result.rmse,
        "objective_evaluations": result.objective_evaluations,
        "iterations": result.iterations,
        "elapsed_seconds": result.elapsed_seconds,
        "message": result.message,
    }


def _candidate_dict(candidate) -> dict[str, Any]:
    return {
        "structural_key": candidate.structural_key,
        "expression": candidate.expression.to_dict(),
        "formula": candidate.expression.format(),
        "resolved_formula": candidate.expression.format(
            resolve_parameters=True
        ),
        "complexity": asdict(candidate.complexity),
        "weighted_complexity": candidate.weighted_complexity,
        "train_metrics": _metrics_dict(candidate.train_metrics),
        "validation_metrics": _metrics_dict(candidate.validation_metrics),
        "optimization": _optimization_dict(candidate.optimization),
    }


def _selected_metrics(selected) -> dict[str, Any]:
    return {
        "structural_key": selected.structural_key,
        "complexity": asdict(selected.complexity),
        "weighted_complexity": selected.weighted_complexity,
        "aggregate_metrics": asdict(selected.metrics),
        "folds": [
            {
                "split_index": evaluation.split_index,
                "rejection_reasons": dict(evaluation.rejection_reasons),
                "candidate": (
                    _candidate_dict(evaluation.candidate)
                    if evaluation.candidate is not None
                    else None
                ),
            }
            for evaluation in selected.evaluations
        ],
    }


def _generation_dict(summary) -> dict[str, Any]:
    return {
        "generation": summary.generation,
        "population_size": summary.population_size,
        "best_candidate": _candidate_dict(summary.best_candidate),
        "corridor_satisfied_count": summary.corridor_satisfied_count,
        "minimum_corridor_violation": summary.minimum_corridor_violation,
        "pareto_front_size": summary.pareto_front_size,
        "attempts": summary.attempts,
        "offspring_count": summary.offspring_count,
        "population": [
            _candidate_dict(candidate) for candidate in summary.population
        ],
    }


def _single_search_dict(result: SearchResult) -> dict[str, Any]:
    return {
        "stop_reason": result.stop_reason,
        "initial_population_size": result.initial_population_size,
        "final_population_size": result.final_population_size,
        "optimization_count": result.optimization_count,
        "cache_hits": result.cache_hits,
        "rejection_reasons": dict(result.rejection_reasons),
        "elapsed_seconds": result.elapsed_seconds,
        "history": [_generation_dict(item) for item in result.history],
        "pareto_front": [
            _candidate_dict(candidate) for candidate in result.pareto_front
        ],
        "selected_candidate": _candidate_dict(result.selected_candidate),
    }


def _search_dict(search: TemporalSearchResult) -> dict[str, Any]:
    return {
        "selection_status": search.selection_status,
        "selection_rule": search.selection_rule,
        "cross_evaluation_count": search.cross_evaluation_count,
        "cross_evaluation_failure_count": (
            search.cross_evaluation_failure_count
        ),
        "elapsed_seconds": search.elapsed_seconds,
        "splits": [
            {
                "split": asdict(item.split),
                "search": _single_search_dict(item.search),
            }
            for item in search.split_results
        ],
        "pareto_front": [
            {
                "structural_key": candidate.structural_key,
                "source": _candidate_dict(candidate.source),
                "selection": _selected_metrics(candidate),
            }
            for candidate in search.pareto_front
        ],
        "selected": (
            _selected_metrics(search.selected_candidate)
            if search.selected_candidate is not None
            else None
        ),
    }


def _write_predictions(
    path: Path,
    dataset: FeatureDataset,
    development_size: int,
    predictions: tuple[float, ...],
    development_metrics: MetricsResult,
    control_metrics: MetricsResult,
) -> None:
    rows = []
    for index, prediction in enumerate(predictions):
        if index < development_size:
            partition = "train"
            metrics = development_metrics
            metric_index = index
        else:
            partition = "test"
            metrics = control_metrics
            metric_index = index - development_size
        rows.append(
            _prediction_row(
                dataset,
                index,
                partition,
                prediction,
                metrics,
                metric_index,
            )
        )
    _write_csv(path, rows)


def _write_validation_predictions(
    path: Path,
    dataset: FeatureDataset,
    search: TemporalSearchResult,
) -> None:
    selected = search.selected_candidate
    if selected is None:
        raise ValueError("cannot export validation without a selection")
    rows = []
    for evaluation in selected.evaluations:
        candidate = evaluation.candidate
        if candidate is None:
            continue
        split = search.split_results[evaluation.split_index].split
        for index in range(split.validation_start, split.validation_end):
            prediction = candidate.expression.evaluate(
                dataset.variables[index]
            )
            metric_index = index - split.validation_start
            row = _prediction_row(
                dataset,
                index,
                "validation",
                prediction,
                candidate.validation_metrics,
                metric_index,
            )
            row["fold"] = evaluation.split_index
            rows.append(row)
    _write_csv(path, rows, extra_fields=("fold",))


def _prediction_row(
    dataset: FeatureDataset,
    index: int,
    partition: str,
    prediction: float,
    metrics: MetricsResult,
    metric_index: int,
) -> dict[str, Any]:
    observation = dataset.observations[index]
    actual = observation.target
    error = actual - prediction
    return {
        "timestamp": observation.timestamp.isoformat(),
        "source_index": observation.source_index,
        "partition": partition,
        "actual": actual,
        "prediction": prediction,
        "error": error,
        "absolute_error": abs(error),
        "squared_error": error * error,
        "relative_error_actual": metrics.relative_errors_actual[metric_index],
        "relative_error_prediction": (
            metrics.relative_errors_prediction[metric_index]
        ),
        "within_corridor": int(metrics.within_corridor[metric_index]),
    }


def _write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    extra_fields: tuple[str, ...] = (),
) -> None:
    fields = [
        "timestamp",
        "source_index",
        *extra_fields,
        "partition",
        "actual",
        "prediction",
        "error",
        "absolute_error",
        "squared_error",
        "relative_error_actual",
        "relative_error_prediction",
        "within_corridor",
    ]
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    name: _csv_value(row[name])
                    for name in fields
                }
            )


def _csv_value(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    return value


def _append_report(
    path: Path,
    output_dir: Path,
    configuration: Mapping[str, Any],
    search: TemporalSearchResult,
    expression: Expr,
    formula_hash: str,
    refit,
    development: MetricsResult,
    control: MetricsResult,
    plots: Mapping[str, Path],
    animation_path: Path | None,
) -> None:
    root = path.parent.resolve()
    corridor = configuration["corridor"]
    partition = configuration["partition"]
    gp = configuration["gp"]
    optimization = configuration["optimization"]
    lines = [
        "",
        f"## {configuration['created_at']} — эксперимент "
        f"{configuration['run_id']}",
        "",
        "### Данные, переменные и разбиение",
        "",
        f"- CSV: `{configuration['data']['csv_path']}`.",
        f"- Признаки: `{configuration['features']}`.",
        f"- Development: {partition['development_size']}; контроль: "
        f"{partition['control_size']}; режим: {partition['mode']}.",
        f"- Временные окна: `{partition['splits']}`.",
        f"- Config hash: `{configuration['config_hash']}`.",
        "",
        "### Поиск и коридор",
        "",
        f"- Seed: {gp['seed']}; популяция: {gp['population_size']}; "
        f"поколения: {gp['generations']}.",
        f"- Каталог: `{configuration['generator']['unary_functions']}`, "
        f"`{configuration['generator']['binary_operators']}`, power="
        f"{configuration['generator']['include_power']}.",
        f"- Диапазоны констант: "
        f"[{configuration['generator']['constant_lower']}, "
        f"{configuration['generator']['constant_upper']}]; степеней: "
        f"[{configuration['generator']['exponent_lower']}, "
        f"{configuration['generator']['exponent_upper']}].",
        f"- Вероятности операторов: crossover={gp['crossover_probability']}, "
        f"point={gp['point_mutation_probability']}, "
        f"subtree={gp['subtree_mutation_probability']}, "
        f"parameter={gp['parameter_mutation_probability']}.",
        f"- Оптимизатор: max_evaluations="
        f"{optimization['max_evaluations']}, tolerance="
        f"{optimization['tolerance']}; итоговый статус {refit.status}, "
        f"метод {refit.method}.",
        f"- Коридор: reference={corridor['reference']}, "
        f"minimum_coverage={corridor['minimum_coverage']}.",
        f"- Правило выбора: {search.selection_rule}; статус: "
        f"{search.selection_status}.",
        "",
        "### Валидационный Pareto-фронт",
        "",
        "| Сложность | Средняя RMSE | Худшее нарушение | Формула |",
        "|---:|---:|---:|---|",
    ]
    for candidate in search.pareto_front:
        formula = candidate.source.expression.format()
        if len(formula) > 100:
            formula = formula[:97] + "..."
        lines.append(
            f"| {candidate.weighted_complexity:.6g} | "
            f"{candidate.selection_rmse:.6g} | "
            f"{candidate.corridor_violation:.6g} | `{formula}` |"
        )
    lines.extend(
        [
            "",
            "### Замороженная формула и метрики",
            "",
            f"- Структура: `{expression.format()}`.",
            f"- Параметры: `{expression.format(resolve_parameters=True)}`.",
            f"- Formula hash: `{formula_hash}`.",
            f"- Development: {_report_metrics(development)}.",
            f"- Контроль: {_report_metrics(control)}.",
            f"- Коридор на контроле: "
            f"{'выполнен' if control.corridor_satisfied else 'не выполнен'}.",
            "- Контрольные метрики рассчитаны после сериализационной "
            "заморозки; дальнейшая настройка по контролю не выполнялась.",
            "- Ограничение: интервальное доказательство непрерывности "
            "между наблюдениями не выполнялось.",
            "",
            "### Остановка и артефакты",
            "",
            f"- Причины остановки окон: "
            f"{[item.search.stop_reason for item in search.split_results]}.",
            f"- Общее время поиска: {search.elapsed_seconds:.3f} с.",
            f"- Каталог: `{_relative(output_dir, root)}`.",
            "- Конфигурация: "
            f"`{_relative(output_dir / 'config.json', root)}`.",
            f"- Формула: `{_relative(output_dir / 'formula.json', root)}`.",
            f"- Метрики: `{_relative(output_dir / 'metrics.json', root)}`.",
            f"- Поиск: `{_relative(output_dir / 'search.json', root)}`.",
            "- Прогнозы: "
            f"`{_relative(output_dir / 'predictions.csv', root)}`.",
            f"- Валидационные прогнозы: "
            f"`{_relative(output_dir / 'validation_predictions.csv', root)}`.",
        ]
    )
    for name, plot in plots.items():
        lines.append(f"- График {name}: `{_relative(plot, root)}`.")
    if animation_path is not None:
        lines.append(
            f"- Анимация поиска: `{_relative(animation_path, root)}`."
        )
    with path.open("a", encoding="utf-8") as report:
        report.write("\n".join(lines) + "\n")


def _report_metrics(metrics: MetricsResult) -> str:
    return (
        f"MAE={metrics.mae:.6g}, MSE={metrics.mse:.6g}, "
        f"RMSE={metrics.rmse:.6g}, MAPE={metrics.mape:.6g}, "
        f"Var={metrics.error_variance:.6g}, "
        f"coverage={metrics.corridor_coverage:.6g}"
    )


def _append_failure_report(
    path: Path,
    output_dir: Path,
    configuration: Mapping[str, Any],
    error: Exception,
) -> None:
    with path.open("a", encoding="utf-8") as report:
        report.write(
            f"\n## {configuration['created_at']} — эксперимент "
            f"{configuration['run_id']} — ОШИБКА\n\n"
            f"- Config hash: `{configuration['config_hash']}`.\n"
            f"- Артефакты: `{_relative(output_dir, path.parent)}`.\n"
            f"- Ошибка: `{type(error).__name__}: {error}`.\n"
            "- Контрольный результат не заявляется.\n"
        )


def _print_configuration(
    dataset: FeatureDataset,
    development_size: int,
    splits,
    gp: GPConfig,
    corridor: CorridorConfig,
) -> None:
    names = tuple(dataset.observations[0].variables)
    print("=== Конфигурация эксперимента ===")
    print(f"Признаки: {names}; режим истории: {dataset.history_mode}")
    print(
        f"Development/контроль: {development_size}/"
        f"{len(dataset.observations) - development_size}"
    )
    print(f"Временные окна: {len(splits)}; seed: {gp.seed}")
    print(f"Популяция: {gp.population_size}; поколения: {gp.generations}")
    print(
        f"Коридор 5 %: {corridor.reference}, минимум "
        f"{corridor.minimum_coverage:.1%}"
    )


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(
            _json_safe(payload),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _hash_payload(payload: Any) -> str:
    serialized = json.dumps(
        _json_safe(payload),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Полный эксперимент: CSV, временной ГП, заморозка, контроль, "
            "артефакты и GIF поиска."
        )
    )
    parser.add_argument(
        "--config",
        help="JSON-конфигурация; её значения имеют приоритет над CLI",
    )
    parser.add_argument("--csv", default="total_incidents.csv")
    parser.add_argument("--timestamp-column", default="Дата")
    parser.add_argument("--target-column", default="Кол. инцидентов")
    parser.add_argument("--timestamp-format")
    parser.add_argument(
        "--features",
        choices=("time_lag", "time", "lag"),
        default="time_lag",
    )
    parser.add_argument(
        "--corridor-reference",
        choices=("actual", "prediction"),
        default="actual",
    )
    parser.add_argument("--minimum-coverage", type=float, default=0.95)
    parser.add_argument("--holdout-size", type=int, default=20)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--validation-size", type=int, default=10)
    parser.add_argument("--population-size", type=int, default=16)
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--max-evaluations", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--report", default="REPORT.md")
    parser.add_argument("--run-id")
    parser.add_argument("--animation-fps", type=int, default=2)
    parser.add_argument("--no-animation", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        artifacts = run_experiment(arguments)
    except (
        ArithmeticError,
        FileExistsError,
        FileNotFoundError,
        GPExecutionError,
        RuntimeError,
        ValueError,
    ) as error:
        parser.exit(1, f"Ошибка эксперимента: {error}\n")

    control = artifacts.control_metrics
    print("\n=== Итог ===")
    print(f"Формула: {artifacts.final_expression.format()}")
    print(
        "Параметры: "
        f"{artifacts.final_expression.format(resolve_parameters=True)}"
    )
    print(f"Development RMSE: {artifacts.development_metrics.rmse:.6g}")
    print(f"Контроль RMSE: {control.rmse:.6g}")
    print(f"Контроль MAE: {control.mae:.6g}")
    print(f"Контроль MAPE: {control.mape:.6g}")
    print(f"Покрытие коридора: {control.corridor_coverage:.1%}")
    print(
        "Критерий коридора: "
        f"{'выполнен' if control.corridor_satisfied else 'не выполнен'}"
    )
    print(f"Артефакты: {artifacts.output_dir}")
    if artifacts.animation_path is not None:
        print(f"Анимация: {artifacts.animation_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
