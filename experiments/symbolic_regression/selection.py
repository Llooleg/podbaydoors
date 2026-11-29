"""Constrained NSGA-II ranking and Pareto-based candidate selection."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from symbolic_regression.expressions import Complexity, Expr
from symbolic_regression.metrics import MetricsResult
from symbolic_regression.optimizer import OptimizationResult


SELECTION_METHOD = "constrained-nsga-ii-feasibility-first"
SELECTION_RULE = "minimum-relative-rmse-improvement-with-tolerance"


@dataclass(frozen=True, slots=True)
class Candidate:
    """One optimized structure evaluated separately on train and validation."""

    expression: Expr
    optimization: OptimizationResult
    train_metrics: MetricsResult
    validation_metrics: MetricsResult
    complexity: Complexity
    weighted_complexity: float
    structural_key: str

    @property
    def selection_rmse(self) -> float:
        """Return the single-partition RMSE used by selection."""

        return self.validation_metrics.rmse

    @property
    def corridor_satisfied(self) -> bool:
        return self.validation_metrics.corridor_satisfied

    @property
    def corridor_violation(self) -> float:
        required = self.validation_metrics.minimum_coverage
        return max(0.0, required - self.validation_metrics.corridor_coverage)


class CandidateProtocol(Protocol):
    """Structural interface used by the generic selection algorithms."""

    complexity: Complexity
    weighted_complexity: float
    structural_key: str

    @property
    def selection_rmse(self) -> float:
        raise NotImplementedError

    @property
    def corridor_satisfied(self) -> bool:
        raise NotImplementedError

    @property
    def corridor_violation(self) -> float:
        raise NotImplementedError


CandidateT = TypeVar("CandidateT", bound=CandidateProtocol)
Objectives = Callable[[CandidateT], tuple[float, ...]]


@dataclass(frozen=True, slots=True)
class RankedCandidate(Generic[CandidateT]):
    """A candidate with its NSGA-II rank and within-front distance."""

    candidate: CandidateT
    rank: int
    crowding_distance: float


def ranked_candidates(
    candidates: Sequence[CandidateT],
) -> tuple[RankedCandidate[CandidateT], ...]:
    """Rank candidates and order them for NSGA-II tournaments and survival.

    Feasible candidates are ranked first with RMSE and weighted complexity.
    Infeasible candidates follow in diagnostic fronts with corridor violation
    as a third objective, available when feasible candidates cannot fill the
    requested population.
    """

    feasible = tuple(
        candidate for candidate in candidates if candidate.corridor_satisfied
    )
    infeasible = tuple(
        candidate
        for candidate in candidates
        if not candidate.corridor_satisfied
    )
    ranked: list[RankedCandidate[CandidateT]] = []
    next_rank = 0
    if feasible:
        next_rank = _append_ranked(
            feasible,
            _accuracy_objectives,
            next_rank,
            ranked,
        )
    if infeasible:
        next_rank = _append_ranked(
            infeasible,
            _diagnostic_objectives,
            next_rank,
            ranked,
        )
    return tuple(sorted(ranked, key=_ranked_order_key))


def nsga_order(candidates: Sequence[CandidateT]) -> tuple[CandidateT, ...]:
    """Return candidates in constrained NSGA-II survival order."""

    return tuple(
        ranked.candidate for ranked in ranked_candidates(candidates)
    )


def validation_pareto_front(
    candidates: Sequence[CandidateT],
) -> tuple[CandidateT, ...]:
    """Build the internal-validation front without using a test partition."""

    if not candidates:
        return ()
    feasible = tuple(
        candidate for candidate in candidates if candidate.corridor_satisfied
    )
    if feasible:
        front = _first_front(feasible, _accuracy_objectives)
    else:
        front = _first_front(candidates, _diagnostic_objectives)
    return tuple(sorted(front, key=_complexity_order_key))


def select_from_pareto_front(
    candidates: Sequence[CandidateT],
    minimum_relative_improvement: float,
    rmse_tolerance: float,
) -> CandidateT:
    """Select the elbow using explicit relative-improvement and tie rules.

    Starting with the simplest front member, each successive complexity level
    must reduce RMSE by more than ``rmse_tolerance`` and by at least the given
    fraction of the currently selected RMSE. The first insufficient improvement
    stops advancement. Finally, RMSE ties prefer fewer nodes, then fewer free
    parameters, then lower weighted complexity.
    """

    if not candidates:
        raise ValueError("at least one Pareto candidate is required")
    if (
        not math.isfinite(minimum_relative_improvement)
        or minimum_relative_improvement < 0
    ):
        raise ValueError(
            "minimum relative improvement must be finite and non-negative"
        )
    if not math.isfinite(rmse_tolerance) or rmse_tolerance < 0:
        raise ValueError("RMSE tolerance must be finite and non-negative")

    ordered = tuple(sorted(candidates, key=_complexity_order_key))
    selected = ordered[0]
    for candidate in ordered[1:]:
        previous_rmse = selected.selection_rmse
        if previous_rmse == 0:
            break
        candidate_rmse = candidate.selection_rmse
        reduction = previous_rmse - candidate_rmse
        relative_improvement = reduction / previous_rmse
        if reduction <= rmse_tolerance:
            break
        if relative_improvement < minimum_relative_improvement:
            break
        selected = candidate

    selected_rmse = selected.selection_rmse
    ties = tuple(
        candidate
        for candidate in ordered
        if abs(candidate.selection_rmse - selected_rmse) <= rmse_tolerance
    )
    return min(ties, key=_rmse_tie_key)


def _append_ranked(
    candidates: Sequence[CandidateT],
    objectives: Objectives[CandidateT],
    first_rank: int,
    output: list[RankedCandidate[CandidateT]],
) -> int:
    values = tuple(objectives(candidate) for candidate in candidates)
    fronts = _non_dominated_fronts(values)
    for local_rank, front in enumerate(fronts):
        distances = _crowding_distances(front, values)
        for index in front:
            output.append(
                RankedCandidate(
                    candidate=candidates[index],
                    rank=first_rank + local_rank,
                    crowding_distance=distances[index],
                )
            )
    return first_rank + len(fronts)


def _first_front(
    candidates: Sequence[CandidateT],
    objectives: Objectives[CandidateT],
) -> tuple[CandidateT, ...]:
    values = tuple(objectives(candidate) for candidate in candidates)
    indices = _non_dominated_fronts(values)[0]
    return tuple(candidates[index] for index in indices)


def _non_dominated_fronts(
    objectives: tuple[tuple[float, ...], ...],
) -> list[list[int]]:
    """Return indices of successive non-dominated fronts."""

    count = len(objectives)
    dominated: list[set[int]] = [set() for _ in range(count)]
    dominator_counts = [0] * count
    for first in range(count):
        for second in range(first + 1, count):
            if _dominates(objectives[first], objectives[second]):
                dominated[first].add(second)
                dominator_counts[second] += 1
            elif _dominates(objectives[second], objectives[first]):
                dominated[second].add(first)
                dominator_counts[first] += 1

    current = [
        index for index, value in enumerate(dominator_counts) if value == 0
    ]
    fronts = []
    while current:
        fronts.append(current)
        following = []
        for index in current:
            for dominated_index in dominated[index]:
                dominator_counts[dominated_index] -= 1
                if dominator_counts[dominated_index] == 0:
                    following.append(dominated_index)
        current = following
    return fronts


def _dominates(first: tuple[float, ...], second: tuple[float, ...]) -> bool:
    return (
        all(
            left <= right
            for left, right in zip(first, second, strict=True)
        )
        and any(
            left < right
            for left, right in zip(first, second, strict=True)
        )
    )


def _crowding_distances(
    front: Sequence[int],
    objectives: tuple[tuple[float, ...], ...],
) -> dict[int, float]:
    distances = {index: 0.0 for index in front}
    if len(front) <= 2:
        return {index: math.inf for index in front}

    objective_count = len(objectives[front[0]])
    for objective_index in range(objective_count):
        ordered = sorted(
            front,
            key=lambda index: objectives[index][objective_index],
        )
        minimum = objectives[ordered[0]][objective_index]
        maximum = objectives[ordered[-1]][objective_index]
        if maximum == minimum:
            continue
        distances[ordered[0]] = math.inf
        distances[ordered[-1]] = math.inf
        scale = maximum - minimum
        for position in range(1, len(ordered) - 1):
            index = ordered[position]
            if math.isinf(distances[index]):
                continue
            previous_value = objectives[ordered[position - 1]][objective_index]
            next_value = objectives[ordered[position + 1]][objective_index]
            distances[index] += (next_value - previous_value) / scale
    return distances


def _accuracy_objectives(candidate: CandidateT) -> tuple[float, float]:
    return candidate.selection_rmse, candidate.weighted_complexity


def _diagnostic_objectives(
    candidate: CandidateT,
) -> tuple[float, float, float]:
    return (
        candidate.corridor_violation,
        candidate.selection_rmse,
        candidate.weighted_complexity,
    )


def _ranked_order_key(
    ranked: RankedCandidate[CandidateT],
) -> tuple[int, float, float, int, int, str]:
    return (
        ranked.rank,
        -ranked.crowding_distance,
        ranked.candidate.weighted_complexity,
        ranked.candidate.complexity.node_count,
        ranked.candidate.complexity.free_parameters,
        ranked.candidate.structural_key,
    )


def _complexity_order_key(
    candidate: CandidateT,
) -> tuple[float, int, int, str]:
    return (
        candidate.weighted_complexity,
        candidate.complexity.node_count,
        candidate.complexity.free_parameters,
        candidate.structural_key,
    )


def _rmse_tie_key(candidate: CandidateT) -> tuple[int, int, float, str]:
    return (
        candidate.complexity.node_count,
        candidate.complexity.free_parameters,
        candidate.weighted_complexity,
        candidate.structural_key,
    )
