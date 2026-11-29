"""Population-based evolutionary search with isolated data partitions."""

from __future__ import annotations

import math
import random
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from symbolic_regression.expressions import (
    Binary,
    Expr,
    ExpressionEvaluationError,
    Parameter,
    ParameterNode,
    Variable,
)
from symbolic_regression.generator import TreeGenerator, TreeGeneratorConfig
from symbolic_regression.metrics import (
    CorridorConfig,
    MetricsEvaluator,
    MetricsResult,
)
from symbolic_regression.operators import (
    GeneticOperationError,
    GeneticOperators,
)
from symbolic_regression.optimizer import (
    OptimizationConfig,
    ParameterOptimizer,
)
from symbolic_regression.selection import (
    SELECTION_METHOD,
    SELECTION_RULE,
    Candidate,
    RankedCandidate,
    nsga_order,
    ranked_candidates,
    select_from_pareto_front,
    validation_pareto_front,
)
from symbolic_regression.transforms import canonicalize


@dataclass(frozen=True, slots=True)
class GPConfig:
    """Explicit evolutionary settings; experiment values have no defaults."""

    population_size: int
    generations: int
    seed: int
    elite_size: int
    max_parameters: int
    crossover_probability: float
    point_mutation_probability: float
    subtree_mutation_probability: float
    parameter_mutation_probability: float
    tournament_size: int
    max_initialization_attempts: int
    max_generation_attempts: int
    parameter_mutation_scale: float
    max_operator_attempts: int
    node_weight: float
    parameter_weight: float
    nonlinear_parameter_weight: float
    minimum_relative_rmse_improvement: float
    rmse_tolerance: float

    def __post_init__(self) -> None:
        if self.population_size < 2:
            raise ValueError("population size must be at least two")
        if self.generations < 0:
            raise ValueError("generations must not be negative")
        if not 1 <= self.elite_size < self.population_size:
            raise ValueError(
                "elite size must be positive and below population"
            )
        if self.max_parameters < 1:
            raise ValueError("max_parameters must be at least one")
        if not 1 <= self.tournament_size <= self.population_size:
            raise ValueError("tournament size must fit within the population")
        if self.max_initialization_attempts < 1:
            raise ValueError("initialization attempts must be at least one")
        if self.max_generation_attempts < 1:
            raise ValueError("generation attempts must be at least one")
        if self.max_operator_attempts < 1:
            raise ValueError("operator attempts must be at least one")
        if (
            not math.isfinite(self.parameter_mutation_scale)
            or self.parameter_mutation_scale <= 0
        ):
            raise ValueError(
                "parameter mutation scale must be finite and positive"
            )

        probabilities = (
            self.crossover_probability,
            self.point_mutation_probability,
            self.subtree_mutation_probability,
            self.parameter_mutation_probability,
        )
        if not all(math.isfinite(value) for value in probabilities):
            raise ValueError("operator probabilities must be finite")
        if any(not 0 <= value <= 1 for value in probabilities):
            raise ValueError(
                "operator probabilities must be between zero and one"
            )
        if not math.isclose(
            math.fsum(probabilities),
            1.0,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("operator probabilities must sum to one")

        weights = (
            self.node_weight,
            self.parameter_weight,
            self.nonlinear_parameter_weight,
        )
        if not all(math.isfinite(value) and value >= 0 for value in weights):
            raise ValueError(
                "complexity weights must be finite and non-negative"
            )
        if (
            not math.isfinite(self.minimum_relative_rmse_improvement)
            or self.minimum_relative_rmse_improvement < 0
        ):
            raise ValueError(
                "minimum relative RMSE improvement must be non-negative"
            )
        if not math.isfinite(self.rmse_tolerance) or self.rmse_tolerance < 0:
            raise ValueError("RMSE tolerance must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class GenerationSummary:
    """Diagnostics for the initial population or one completed generation."""

    generation: int
    population_size: int
    best_candidate: Candidate
    corridor_satisfied_count: int
    minimum_corridor_violation: float
    pareto_front_size: int
    attempts: int
    offspring_count: int
    population: tuple[Candidate, ...]


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Reproducible search output without a final-test partition."""

    initial_population: tuple[Candidate, ...]
    population: tuple[Candidate, ...]
    history: tuple[GenerationSummary, ...]
    pareto_front: tuple[Candidate, ...]
    selected_candidate: Candidate
    initial_population_size: int
    final_population_size: int
    stop_reason: str
    selection_method: str
    selection_rule: str
    seed: int
    config: GPConfig
    generator_config: TreeGeneratorConfig
    optimization_config: OptimizationConfig
    corridor_config: CorridorConfig
    optimization_count: int
    cache_hits: int
    rejection_reasons: Mapping[str, int]
    elapsed_seconds: float

    @property
    def best_candidate(self) -> Candidate:
        return self.selected_candidate

    @property
    def rejected_candidate_count(self) -> int:
        return sum(self.rejection_reasons.values())


class GPExecutionError(RuntimeError):
    """Raised when a valid population cannot be produced within its budget."""

    def __init__(
        self,
        message: str,
        rejection_reasons: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__(message)
        self.rejection_reasons = MappingProxyType(
            dict(rejection_reasons or {})
        )


class GPEngine:
    """Run a basic evolutionary cycle without accessing a final-test set."""

    def __init__(
        self,
        generator_config: TreeGeneratorConfig,
        config: GPConfig,
        optimization_config: OptimizationConfig,
        corridor_config: CorridorConfig,
    ) -> None:
        self.generator_config = generator_config
        self.config = config
        self.optimization_config = optimization_config
        self.corridor_config = corridor_config
        self.optimizer = ParameterOptimizer(optimization_config)
        self.metrics = MetricsEvaluator(corridor_config)
        self._reset_state()

    def run(
        self,
        train_rows: Sequence[Mapping[str, float]],
        train_targets: Sequence[float],
        validation_rows: Sequence[Mapping[str, float]],
        validation_targets: Sequence[float],
    ) -> SearchResult:
        """Optimize on train and select on validation, preserving row order."""

        started = time.perf_counter()
        self._reset_state()
        self._set_partitions(
            train_rows,
            train_targets,
            validation_rows,
            validation_targets,
        )

        initial, initialization_attempts = self._initialize_population()
        history = [
            self._summarize(
                generation=0,
                population=initial,
                attempts=initialization_attempts,
                offspring_count=0,
            )
        ]
        population = initial
        for generation in range(1, self.config.generations + 1):
            population, attempts, offspring_count = self._next_generation(
                population
            )
            history.append(
                self._summarize(
                    generation=generation,
                    population=population,
                    attempts=attempts,
                    offspring_count=offspring_count,
                )
            )

        pareto_front = validation_pareto_front(population)
        selected = select_from_pareto_front(
            pareto_front,
            self.config.minimum_relative_rmse_improvement,
            self.config.rmse_tolerance,
        )
        return SearchResult(
            initial_population=initial,
            population=population,
            history=tuple(history),
            pareto_front=pareto_front,
            selected_candidate=selected,
            initial_population_size=len(initial),
            final_population_size=len(population),
            stop_reason="generation_limit",
            selection_method=SELECTION_METHOD,
            selection_rule=SELECTION_RULE,
            seed=self.config.seed,
            config=self.config,
            generator_config=self.generator_config,
            optimization_config=self.optimization_config,
            corridor_config=self.corridor_config,
            optimization_count=self._optimization_count,
            cache_hits=self._cache_hits,
            rejection_reasons=MappingProxyType(
                dict(self._rejection_reasons)
            ),
            elapsed_seconds=time.perf_counter() - started,
        )

    def evaluate_candidate(
        self,
        expression: Expr,
        train_rows: Sequence[Mapping[str, float]],
        train_targets: Sequence[float],
        validation_rows: Sequence[Mapping[str, float]],
        validation_targets: Sequence[float],
    ) -> Candidate:
        """Reoptimize one structure on train and evaluate it on validation."""

        self._reset_state()
        self._set_partitions(
            train_rows,
            train_targets,
            validation_rows,
            validation_targets,
        )
        candidate = self._evaluate_candidate(expression)
        if candidate is None:
            raise self._execution_error("candidate evaluation was rejected")
        return candidate

    def _set_partitions(
        self,
        train_rows: Sequence[Mapping[str, float]],
        train_targets: Sequence[float],
        validation_rows: Sequence[Mapping[str, float]],
        validation_targets: Sequence[float],
    ) -> None:
        train_rows, train_targets = _validated_partition(
            train_rows,
            train_targets,
            self.generator_config.variables,
            "training",
        )
        validation_rows, validation_targets = _validated_partition(
            validation_rows,
            validation_targets,
            self.generator_config.variables,
            "validation",
        )
        self._train_rows = train_rows
        self._train_targets = train_targets
        self._validation_rows = validation_rows
        self._validation_targets = validation_targets

    def _reset_state(self) -> None:
        self._random = random.Random(self.config.seed)
        self._generator = TreeGenerator(
            self.generator_config,
            self.config.seed,
        )
        self._operators = GeneticOperators(
            self.generator_config,
            self.config.seed,
            parameter_mutation_scale=self.config.parameter_mutation_scale,
            max_attempts=self.config.max_operator_attempts,
        )
        self._candidate_cache: dict[str, Candidate] = {}
        self._rejected_structures: dict[str, str] = {}
        self._rejection_reasons: Counter[str] = Counter()
        self._optimization_count = 0
        self._cache_hits = 0
        self._train_rows: tuple[Mapping[str, float], ...] = ()
        self._train_targets: tuple[float, ...] = ()
        self._validation_rows: tuple[Mapping[str, float], ...] = ()
        self._validation_targets: tuple[float, ...] = ()

    def _initialize_population(
        self,
    ) -> tuple[tuple[Candidate, ...], int]:
        population: list[Candidate] = []
        keys: set[str] = set()
        for expression in self._required_expressions():
            candidate = self._evaluate_candidate(expression)
            _append_unique(population, keys, candidate)

        attempts = 0
        while (
            len(population) < self.config.population_size
            and attempts < self.config.max_initialization_attempts
        ):
            method = "grow" if attempts % 2 == 0 else "full"
            try:
                expression = self._generator.generate(method)
            except (ValueError, ExpressionEvaluationError):
                self._record_rejection("generation_error")
            else:
                candidate = self._evaluate_candidate(expression)
                _append_unique(population, keys, candidate)
            attempts += 1

        if len(population) < self.config.population_size:
            raise self._execution_error(
                "initialization could not fill the population within "
                f"{self.config.max_initialization_attempts} attempts"
            )
        return nsga_order(population), attempts

    def _required_expressions(self) -> tuple[Expr, Expr]:
        lower = self.generator_config.constant_lower
        upper = self.generator_config.constant_upper
        initial = lower / 2 + upper / 2
        constant = ParameterNode(
            Parameter(
                "baseline_constant",
                initial,
                lower=lower,
                upper=upper,
            )
        )
        terms: list[Expr] = [
            ParameterNode(
                Parameter(
                    "baseline_intercept",
                    initial,
                    lower=lower,
                    upper=upper,
                )
            )
        ]
        for index, name in enumerate(self.generator_config.variables):
            coefficient = ParameterNode(
                Parameter(
                    f"baseline_coefficient_{index}",
                    initial,
                    lower=lower,
                    upper=upper,
                )
            )
            terms.append(Binary("mul", coefficient, Variable(name)))
        return constant, _balanced_sum(terms)

    def _evaluate_candidate(self, expression: Expr) -> Candidate | None:
        try:
            expression = canonicalize(expression)
            complexity = expression.complexity()
        except (ValueError, ExpressionEvaluationError, ArithmeticError):
            self._record_rejection("invalid_expression")
            return None

        if complexity.depth > self.generator_config.max_depth:
            self._record_rejection("depth_limit")
            return None
        if complexity.node_count > self.generator_config.max_nodes:
            self._record_rejection("node_limit")
            return None
        if complexity.free_parameters > self.config.max_parameters:
            self._record_rejection("parameter_limit")
            return None

        key = expression.structural_key()
        if key in self._candidate_cache:
            self._cache_hits += 1
            self._record_rejection("duplicate_structure")
            return self._candidate_cache[key]
        if key in self._rejected_structures:
            self._cache_hits += 1
            self._record_rejection("duplicate_structure")
            return None

        self._optimization_count += 1
        result = self.optimizer.optimize(
            expression,
            self._train_rows,
            self._train_targets,
        )
        if result.status not in ("converged", "evaluation_limit"):
            return self._reject_structure(
                key,
                f"optimization_{result.status}",
            )
        try:
            train_metrics = self.metrics.evaluate(
                self._train_targets,
                result.predictions,
            )
        except (ValueError, OverflowError):
            return self._reject_structure(key, "invalid_training_metrics")
        if not _finite_core_metrics(train_metrics):
            return self._reject_structure(key, "invalid_training_metrics")

        try:
            predictions = tuple(
                result.expression.evaluate(row)
                for row in self._validation_rows
            )
            validation_metrics = self.metrics.evaluate(
                self._validation_targets,
                predictions,
            )
        except (ValueError, ExpressionEvaluationError, ArithmeticError):
            return self._reject_structure(key, "invalid_validation")
        if not _finite_core_metrics(validation_metrics):
            return self._reject_structure(key, "invalid_validation_metrics")

        candidate = Candidate(
            expression=result.expression,
            optimization=result,
            train_metrics=train_metrics,
            validation_metrics=validation_metrics,
            complexity=result.expression.complexity(),
            weighted_complexity=result.expression.complexity().weighted(
                self.config.node_weight,
                self.config.parameter_weight,
                self.config.nonlinear_parameter_weight,
            ),
            structural_key=key,
        )
        self._candidate_cache[key] = candidate
        return candidate

    def _reject_structure(self, key: str, reason: str) -> None:
        self._rejected_structures[key] = reason
        self._record_rejection(reason)
        return None

    def _next_generation(
        self,
        population: tuple[Candidate, ...],
    ) -> tuple[tuple[Candidate, ...], int, int]:
        ranked_parents = ranked_candidates(population)
        parents = tuple(ranked.candidate for ranked in ranked_parents)
        elites = parents[: self.config.elite_size]
        offspring: list[Candidate] = []
        offspring_keys: set[str] = set()
        attempts = 0

        while (
            len(offspring) < self.config.population_size
            and attempts < self.config.max_generation_attempts
        ):
            operation = self._choose_operation()
            try:
                expressions = self._apply_operation(
                    operation,
                    ranked_parents,
                )
            except (GeneticOperationError, ValueError):
                self._record_rejection(f"{operation}_error")
            else:
                for expression in expressions:
                    candidate = self._evaluate_candidate(expression)
                    _append_unique(offspring, offspring_keys, candidate)
            attempts += 1

        pool: list[Candidate] = []
        pool_keys: set[str] = set()
        for candidate in (*parents, *offspring):
            _append_unique(pool, pool_keys, candidate)
        ordered_pool = nsga_order(pool)

        survivors = list(elites)
        survivor_keys = {candidate.structural_key for candidate in elites}
        for candidate in ordered_pool:
            if len(survivors) >= self.config.population_size:
                break
            _append_unique(survivors, survivor_keys, candidate)

        if len(survivors) < self.config.population_size:
            raise self._execution_error(
                "generation could not preserve a complete unique population"
            )
        return tuple(survivors), attempts, len(offspring)

    def _choose_operation(self) -> str:
        draw = self._random.random()
        cumulative = 0.0
        operations = (
            ("crossover", self.config.crossover_probability),
            ("point_mutation", self.config.point_mutation_probability),
            ("subtree_mutation", self.config.subtree_mutation_probability),
            ("parameter_mutation", self.config.parameter_mutation_probability),
        )
        for name, probability in operations:
            cumulative += probability
            if draw < cumulative:
                return name
        return operations[-1][0]

    def _apply_operation(
        self,
        operation: str,
        population: tuple[RankedCandidate[Candidate], ...],
    ) -> tuple[Expr, ...]:
        if operation == "crossover":
            first = self._tournament(population)
            second = self._tournament(population)
            return self._operators.crossover(
                first.expression,
                second.expression,
            )
        parent = self._tournament(population).expression
        if operation == "point_mutation":
            return (self._operators.point_mutation(parent),)
        if operation == "subtree_mutation":
            return (self._operators.subtree_mutation(parent),)
        if operation == "parameter_mutation":
            return (self._operators.parameter_mutation(parent),)
        raise ValueError(f"unknown genetic operation: {operation}")

    def _tournament(
        self,
        population: tuple[RankedCandidate[Candidate], ...],
    ) -> Candidate:
        contenders = tuple(
            self._random.choice(population)
            for _ in range(self.config.tournament_size)
        )
        best = min(
            contenders,
            key=lambda item: (
                item.rank,
                -item.crowding_distance,
                item.candidate.structural_key,
            ),
        )
        return best.candidate

    def _summarize(
        self,
        generation: int,
        population: tuple[Candidate, ...],
        attempts: int,
        offspring_count: int,
    ) -> GenerationSummary:
        front = validation_pareto_front(population)
        selected = select_from_pareto_front(
            front,
            self.config.minimum_relative_rmse_improvement,
            self.config.rmse_tolerance,
        )
        return GenerationSummary(
            generation=generation,
            population_size=len(population),
            best_candidate=selected,
            corridor_satisfied_count=sum(
                candidate.corridor_satisfied for candidate in population
            ),
            minimum_corridor_violation=min(
                candidate.corridor_violation for candidate in population
            ),
            pareto_front_size=len(front),
            attempts=attempts,
            offspring_count=offspring_count,
            population=population,
        )

    def _record_rejection(self, reason: str) -> None:
        self._rejection_reasons[reason] += 1

    def _execution_error(self, message: str) -> GPExecutionError:
        return GPExecutionError(message, self._rejection_reasons)


def _validated_partition(
    rows: Sequence[Mapping[str, float]],
    targets: Sequence[float],
    variables: tuple[str, ...],
    label: str,
) -> tuple[tuple[Mapping[str, float], ...], tuple[float, ...]]:
    if len(rows) == 0:
        raise ValueError(f"at least one {label} observation is required")
    if len(rows) != len(targets):
        raise ValueError(f"{label} rows and targets must have equal length")

    expected = set(variables)
    validated_rows = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"{label} row at index {index} is not a mapping")
        if set(row) != expected:
            raise ValueError(
                f"{label} row at index {index} has unexpected variables"
            )
        for name in variables:
            try:
                value = float(row[name])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{label} variable {name!r} at index {index} "
                    "is not numeric"
                ) from error
            if not math.isfinite(value):
                raise ValueError(
                    f"{label} variable {name!r} at index {index} "
                    "is not finite"
                )
        validated_rows.append(row)

    validated_targets = []
    for index, value in enumerate(targets):
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{label} target at index {index} is not numeric"
            ) from error
        if not math.isfinite(number):
            raise ValueError(
                f"{label} target at index {index} is not finite"
            )
        validated_targets.append(number)
    return tuple(validated_rows), tuple(validated_targets)


def _balanced_sum(terms: list[Expr]) -> Expr:
    level = terms
    while len(level) > 1:
        next_level = []
        for index in range(0, len(level) - 1, 2):
            next_level.append(
                Binary("add", level[index], level[index + 1])
            )
        if len(level) % 2:
            next_level.append(level[-1])
        level = next_level
    return level[0]


def _append_unique(
    population: list[Candidate],
    keys: set[str],
    candidate: Candidate | None,
) -> None:
    if candidate is None or candidate.structural_key in keys:
        return
    population.append(candidate)
    keys.add(candidate.structural_key)


def _finite_core_metrics(metrics: MetricsResult) -> bool:
    return all(
        math.isfinite(value)
        for value in (metrics.mae, metrics.mse, metrics.rmse)
    )
