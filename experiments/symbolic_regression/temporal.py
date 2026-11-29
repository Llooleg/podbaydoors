"""Sequential temporal splits and cross-split candidate evaluation."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from symbolic_regression.expressions import Complexity
from symbolic_regression.generator import TreeGeneratorConfig
from symbolic_regression.gp import (
    GPConfig,
    GPExecutionError,
    GPEngine,
    SearchResult,
)
from symbolic_regression.metrics import (
    CorridorConfig,
    MetricsResult,
)
from symbolic_regression.optimizer import OptimizationConfig
from symbolic_regression.selection import (
    SELECTION_RULE,
    Candidate,
    select_from_pareto_front,
    validation_pareto_front,
)


TEMPORAL_DIAGNOSTIC_RULE = "minimum-worst-split-corridor-violation"


@dataclass(frozen=True, slots=True)
class TimeSplit:
    """Half-open index windows with training preceding validation."""

    train_start: int
    train_end: int
    validation_start: int
    validation_end: int

    def __post_init__(self) -> None:
        values = (
            self.train_start,
            self.train_end,
            self.validation_start,
            self.validation_end,
        )
        if any(not isinstance(value, int) for value in values):
            raise ValueError("time split indices must be integers")
        if self.train_start < 0:
            raise ValueError("training start must not be negative")
        if self.train_start >= self.train_end:
            raise ValueError("training window must not be empty")
        if self.train_end > self.validation_start:
            raise ValueError(
                "training must precede validation without overlap"
            )
        if self.validation_start >= self.validation_end:
            raise ValueError("validation window must not be empty")

    @property
    def train_size(self) -> int:
        return self.train_end - self.train_start

    @property
    def validation_size(self) -> int:
        return self.validation_end - self.validation_start

    def validate_total(self, observation_count: int) -> None:
        if self.validation_end > observation_count:
            raise ValueError("time split exceeds the available observations")


@dataclass(frozen=True, slots=True)
class MetricSummary:
    """Mean and sample standard deviation across sequential splits."""

    mean: float
    standard_deviation: float
    split_count: int
    reason: str | None


@dataclass(frozen=True, slots=True)
class AggregateMetrics:
    """Aggregates of metrics already calculated on separate partitions."""

    mae: MetricSummary
    mse: MetricSummary
    rmse: MetricSummary
    mape: MetricSummary
    error_variance: MetricSummary
    corridor_coverage: MetricSummary
    coverage_5_actual: MetricSummary
    coverage_5_prediction: MetricSummary


@dataclass(frozen=True, slots=True)
class SplitSearchResult:
    """One independent GP run on one sequential temporal split."""

    split: TimeSplit
    search: SearchResult


@dataclass(frozen=True, slots=True)
class FoldEvaluation:
    """A fold-specific candidate or its explicit rejection diagnostics."""

    split_index: int
    candidate: Candidate | None
    rejection_reasons: Mapping[str, int]


@dataclass(frozen=True, slots=True)
class TemporalCandidate:
    """One structure with fold-specific parameters and aggregate metrics."""

    source: Candidate
    evaluations: tuple[FoldEvaluation, ...]
    metrics: AggregateMetrics | None

    @property
    def structural_key(self) -> str:
        return self.source.structural_key

    @property
    def complexity(self) -> Complexity:
        return self.source.complexity

    @property
    def weighted_complexity(self) -> float:
        return self.source.weighted_complexity

    @property
    def selection_rmse(self) -> float:
        """Return mean validation RMSE across all complete folds."""

        if self.metrics is None:
            return math.inf
        return self.metrics.rmse.mean

    @property
    def valid_on_all_splits(self) -> bool:
        return bool(self.evaluations) and all(
            evaluation.candidate is not None
            for evaluation in self.evaluations
        )

    @property
    def all_splits_corridor_satisfied(self) -> bool:
        return self.valid_on_all_splits and all(
            evaluation.candidate.corridor_satisfied
            for evaluation in self.evaluations
            if evaluation.candidate is not None
        )

    @property
    def corridor_satisfied(self) -> bool:
        return self.all_splits_corridor_satisfied

    @property
    def corridor_violation(self) -> float:
        """Return the worst fold violation without averaging it away."""

        if not self.valid_on_all_splits:
            return math.inf
        return max(
            evaluation.candidate.corridor_violation
            for evaluation in self.evaluations
            if evaluation.candidate is not None
        )


@dataclass(frozen=True, slots=True)
class TemporalSelection:
    """Cross-split Pareto front and its explicitly classified selection."""

    pareto_front: tuple[TemporalCandidate, ...]
    selected_candidate: TemporalCandidate | None
    selection_rule: str | None
    selection_status: str


@dataclass(frozen=True, slots=True)
class TemporalSearchResult:
    """Sequential searches and cross-split diagnostics without a test set."""

    split_results: tuple[SplitSearchResult, ...]
    candidates: tuple[TemporalCandidate, ...]
    pareto_front: tuple[TemporalCandidate, ...]
    selected_candidate: TemporalCandidate | None
    selection_rule: str | None
    selection_status: str
    config: GPConfig
    generator_config: TreeGeneratorConfig
    optimization_config: OptimizationConfig
    corridor_config: CorridorConfig
    cross_evaluation_count: int
    cross_evaluation_failure_count: int
    elapsed_seconds: float

    @property
    def seed(self) -> int:
        return self.config.seed

    @property
    def best_candidate(self) -> TemporalCandidate | None:
        return self.selected_candidate

    @property
    def valid_candidates(self) -> tuple[TemporalCandidate, ...]:
        return tuple(
            candidate
            for candidate in self.candidates
            if candidate.valid_on_all_splits
        )


def make_time_splits(
    observation_count: int,
    initial_train_size: int,
    validation_size: int,
    step_size: int,
    train_window_size: int | None = None,
) -> tuple[TimeSplit, ...]:
    """Create expanding or fixed-window splits in chronological order."""

    if observation_count < 1:
        raise ValueError("observation count must be positive")
    if initial_train_size < 1:
        raise ValueError("initial training size must be at least one")
    if validation_size < 1 or step_size < 1:
        raise ValueError("validation and step sizes must be at least one")
    if train_window_size is not None and train_window_size < 1:
        raise ValueError("training window size must be at least one")

    splits = []
    train_end = initial_train_size
    while train_end + validation_size <= observation_count:
        train_start = 0
        if train_window_size is not None:
            train_start = max(0, train_end - train_window_size)
        splits.append(
            TimeSplit(
                train_start=train_start,
                train_end=train_end,
                validation_start=train_end,
                validation_end=train_end + validation_size,
            )
        )
        train_end += step_size
    if len(splits) < 2:
        raise ValueError("at least two complete temporal splits are required")
    return tuple(splits)


def aggregate_metrics(
    metrics: Sequence[MetricsResult],
) -> AggregateMetrics:
    """Aggregate per-split metrics without hiding undefined values."""

    if len(metrics) < 2:
        raise ValueError("at least two metric partitions are required")
    return AggregateMetrics(
        mae=_metric_summary(tuple(item.mae for item in metrics)),
        mse=_metric_summary(tuple(item.mse for item in metrics)),
        rmse=_metric_summary(tuple(item.rmse for item in metrics)),
        mape=_metric_summary(tuple(item.mape for item in metrics)),
        error_variance=_metric_summary(
            tuple(item.error_variance for item in metrics)
        ),
        corridor_coverage=_metric_summary(
            tuple(item.corridor_coverage for item in metrics)
        ),
        coverage_5_actual=_metric_summary(
            tuple(item.coverage_5_actual for item in metrics)
        ),
        coverage_5_prediction=_metric_summary(
            tuple(item.coverage_5_prediction for item in metrics)
        ),
    )


def select_temporal_candidate(
    candidates: Sequence[TemporalCandidate],
    minimum_relative_improvement: float,
    rmse_tolerance: float,
) -> TemporalSelection:
    """Select one structure using only aggregated internal validation."""

    selectable = tuple(
        candidate
        for candidate in candidates
        if candidate.valid_on_all_splits
        and candidate.metrics is not None
        and math.isfinite(candidate.selection_rmse)
        and math.isfinite(candidate.corridor_violation)
    )
    if not selectable:
        return TemporalSelection(
            pareto_front=(),
            selected_candidate=None,
            selection_rule=None,
            selection_status="no_selectable_candidate",
        )

    front = validation_pareto_front(selectable)
    rmse_selected = select_from_pareto_front(
        front,
        minimum_relative_improvement,
        rmse_tolerance,
    )
    if any(candidate.corridor_satisfied for candidate in front):
        return TemporalSelection(
            pareto_front=front,
            selected_candidate=rmse_selected,
            selection_rule=SELECTION_RULE,
            selection_status="selected",
        )

    diagnostic = min(front, key=_diagnostic_selection_key)
    return TemporalSelection(
        pareto_front=front,
        selected_candidate=diagnostic,
        selection_rule=TEMPORAL_DIAGNOSTIC_RULE,
        selection_status="diagnostic_no_corridor_candidate",
    )


def _diagnostic_selection_key(
    candidate: TemporalCandidate,
) -> tuple[float, float, float, int, int, str]:
    return (
        candidate.corridor_violation,
        candidate.selection_rmse,
        candidate.weighted_complexity,
        candidate.complexity.node_count,
        candidate.complexity.free_parameters,
        candidate.structural_key,
    )


class TemporalSearch:
    """Run identical GP searches and reevaluate their fronts on every split."""

    def __init__(
        self,
        splits: Sequence[TimeSplit],
        generator_config: TreeGeneratorConfig,
        config: GPConfig,
        optimization_config: OptimizationConfig,
        corridor_config: CorridorConfig,
    ) -> None:
        if len(splits) < 2:
            raise ValueError("at least two temporal splits are required")
        self.splits = tuple(splits)
        previous: TimeSplit | None = None
        for split in self.splits:
            if previous is not None and (
                split.train_end <= previous.train_end
                or split.validation_start <= previous.validation_start
            ):
                raise ValueError(
                    "temporal splits must advance chronologically"
                )
            previous = split
        self.generator_config = generator_config
        self.config = config
        self.optimization_config = optimization_config
        self.corridor_config = corridor_config

    def run(
        self,
        rows: Sequence[Mapping[str, float]],
        targets: Sequence[float],
    ) -> TemporalSearchResult:
        """Search and cross-evaluate the union of validation fronts."""

        started = time.perf_counter()
        if len(rows) == 0 or len(rows) != len(targets):
            raise ValueError(
                "rows and targets must be non-empty and equal length"
            )
        for split in self.splits:
            split.validate_total(len(rows))

        split_results = []
        partitions = []
        for split in self.splits:
            partition = (
                rows[split.train_start : split.train_end],
                targets[split.train_start : split.train_end],
                rows[split.validation_start : split.validation_end],
                targets[split.validation_start : split.validation_end],
            )
            partitions.append(partition)
            engine = self._new_engine()
            search = engine.run(*partition)
            split_results.append(SplitSearchResult(split, search))

        sources: dict[str, Candidate] = {}
        for split_result in split_results:
            for candidate in split_result.search.pareto_front:
                sources.setdefault(candidate.structural_key, candidate)

        population_maps = [
            {
                candidate.structural_key: candidate
                for candidate in split_result.search.population
            }
            for split_result in split_results
        ]
        evaluators = [self._new_engine() for _ in self.splits]
        cross_evaluation_count = 0
        failure_count = 0
        candidates = []
        for source in sources.values():
            evaluations = []
            for index in range(len(split_results)):
                existing = population_maps[index].get(source.structural_key)
                if existing is not None:
                    evaluations.append(
                        FoldEvaluation(
                            split_index=index,
                            candidate=existing,
                            rejection_reasons=MappingProxyType({}),
                        )
                    )
                    continue

                cross_evaluation_count += 1
                try:
                    candidate = evaluators[index].evaluate_candidate(
                        source.expression,
                        *partitions[index],
                    )
                except GPExecutionError as error:
                    failure_count += 1
                    evaluations.append(
                        FoldEvaluation(
                            split_index=index,
                            candidate=None,
                            rejection_reasons=MappingProxyType(
                                dict(error.rejection_reasons)
                            ),
                        )
                    )
                else:
                    evaluations.append(
                        FoldEvaluation(
                            split_index=index,
                            candidate=candidate,
                            rejection_reasons=MappingProxyType({}),
                        )
                    )

            fold_metrics = tuple(
                evaluation.candidate.validation_metrics
                for evaluation in evaluations
                if evaluation.candidate is not None
            )
            metrics = (
                aggregate_metrics(fold_metrics)
                if len(fold_metrics) == len(self.splits)
                else None
            )
            candidates.append(
                TemporalCandidate(
                    source=source,
                    evaluations=tuple(evaluations),
                    metrics=metrics,
                )
            )

        candidates.sort(
            key=lambda item: (
                item.source.weighted_complexity,
                item.source.complexity.node_count,
                item.source.complexity.free_parameters,
                item.structural_key,
            )
        )
        selection = select_temporal_candidate(
            candidates,
            self.config.minimum_relative_rmse_improvement,
            self.config.rmse_tolerance,
        )
        return TemporalSearchResult(
            split_results=tuple(split_results),
            candidates=tuple(candidates),
            pareto_front=selection.pareto_front,
            selected_candidate=selection.selected_candidate,
            selection_rule=selection.selection_rule,
            selection_status=selection.selection_status,
            config=self.config,
            generator_config=self.generator_config,
            optimization_config=self.optimization_config,
            corridor_config=self.corridor_config,
            cross_evaluation_count=cross_evaluation_count,
            cross_evaluation_failure_count=failure_count,
            elapsed_seconds=time.perf_counter() - started,
        )

    def _new_engine(self) -> GPEngine:
        return GPEngine(
            self.generator_config,
            self.config,
            self.optimization_config,
            self.corridor_config,
        )


def _metric_summary(values: tuple[float, ...]) -> MetricSummary:
    if not all(math.isfinite(value) for value in values):
        return MetricSummary(
            mean=math.nan,
            standard_deviation=math.nan,
            split_count=len(values),
            reason="undefined on at least one split",
        )
    try:
        mean = math.fsum(values) / len(values)
        variance = math.fsum(
            (value - mean) ** 2 for value in values
        ) / (len(values) - 1)
        standard_deviation = math.sqrt(variance)
    except (OverflowError, ValueError):
        return MetricSummary(
            mean=math.nan,
            standard_deviation=math.nan,
            split_count=len(values),
            reason="aggregate is not finite",
        )
    if not math.isfinite(mean) or not math.isfinite(standard_deviation):
        return MetricSummary(
            mean=math.nan,
            standard_deviation=math.nan,
            split_count=len(values),
            reason="aggregate is not finite",
        )
    return MetricSummary(
        mean=mean,
        standard_deviation=standard_deviation,
        split_count=len(values),
        reason=None,
    )
