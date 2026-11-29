"""Headless plots and a real generation-by-generation search animation."""

from __future__ import annotations

import math
import textwrap
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

from matplotlib import animation, pyplot as plt

from symbolic_regression.metrics import (
    CORRIDOR_FRACTION,
    CorridorConfig,
)
from symbolic_regression.selection import validation_pareto_front
from symbolic_regression.temporal import TemporalSearchResult


def save_result_plots(
    output_dir: Path,
    actual: Sequence[float],
    predictions: Sequence[float],
    development_size: int,
    search: TemporalSearchResult,
    corridor: CorridorConfig,
) -> dict[str, Path]:
    """Save fit, error, corridor, and cross-validation Pareto plots."""

    output_dir.mkdir(parents=True, exist_ok=True)
    indices = list(range(len(actual)))
    errors = [
        target - prediction
        for target, prediction in zip(actual, predictions, strict=True)
    ]
    paths = {
        "fit": output_dir / "fit.png",
        "errors": output_dir / "errors.png",
        "corridor": output_dir / "corridor.png",
        "pareto": output_dir / "pareto.png",
    }

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(indices, actual, label="Факт", color="#17233c", linewidth=2)
    ax.plot(
        indices,
        predictions,
        label="Аппроксимация",
        color="#007f73",
        linewidth=1.8,
    )
    _mark_partitions(ax, development_size, search)
    ax.set_title("Факт и замороженная итоговая формула")
    ax.set_xlabel("Номер наблюдения после построения признаков")
    ax.set_ylabel("Количество инцидентов")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(paths["fit"], dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.8))
    colors = [
        "#7f8c9f" if index < development_size else "#d97b29"
        for index in indices
    ]
    ax.bar(indices, errors, color=colors, width=0.85)
    ax.axhline(0, color="#17233c", linewidth=1)
    _mark_partitions(ax, development_size, search, show_validation=False)
    ax.set_title("Ошибки y − ŷ итоговой модели")
    ax.set_xlabel("Номер наблюдения")
    ax.set_ylabel("Ошибка")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(paths["errors"], dpi=150)
    plt.close(fig)

    relative_errors = []
    for target, prediction in zip(actual, predictions, strict=True):
        denominator = target if corridor.reference == "actual" else prediction
        if denominator == 0:
            relative_errors.append(math.nan)
        else:
            relative_errors.append(
                100 * abs(target - prediction) / abs(denominator)
            )
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.scatter(
        indices,
        relative_errors,
        c=colors,
        s=28,
        label="Относительная ошибка",
    )
    ax.axhline(
        100 * CORRIDOR_FRACTION,
        color="#bd2d42",
        linestyle="--",
        label="Граница 5 %",
    )
    _mark_partitions(ax, development_size, search, show_validation=False)
    ax.set_title(
        f"Коридор относительно {corridor.reference}; "
        f"минимум покрытия {corridor.minimum_coverage:.1%}"
    )
    ax.set_xlabel("Номер наблюдения")
    ax.set_ylabel("Относительная ошибка, %")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(paths["corridor"], dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    front = search.pareto_front
    ax.plot(
        [candidate.weighted_complexity for candidate in front],
        [candidate.selection_rmse for candidate in front],
        marker="o",
        color="#007f73",
    )
    selected = search.selected_candidate
    if selected is not None:
        ax.scatter(
            [selected.weighted_complexity],
            [selected.selection_rmse],
            marker="*",
            s=260,
            color="#bd2d42",
            label="Выбранная структура",
            zorder=3,
        )
        ax.legend()
    ax.set_title("Межоконный Pareto-фронт")
    ax.set_xlabel("Взвешенная сложность")
    ax.set_ylabel("Средняя валидационная RMSE")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(paths["pareto"], dpi=150)
    plt.close(fig)
    return paths


def save_search_animation(
    search: TemporalSearchResult,
    path: Path,
    fps: int = 2,
) -> Path:
    """Animate the recorded populations and their validation Pareto fronts."""

    if fps < 1:
        raise ValueError("animation fps must be at least one")
    frames = [
        (split_index, split_result, summary)
        for split_index, split_result in enumerate(search.split_results)
        for summary in split_result.search.history
    ]
    if not frames:
        raise ValueError("search history is empty")

    candidates = [
        candidate
        for _, _, summary in frames
        for candidate in summary.population
    ]
    x_limits = _limits([item.weighted_complexity for item in candidates])
    y_limits = _limits([item.validation_metrics.rmse for item in candidates])
    path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(11, 6.4), dpi=90)

    def draw(frame) -> None:
        split_index, split_result, summary = frame
        fig.clear()
        grid = fig.add_gridspec(2, 2, width_ratios=(1.65, 1))
        scatter_ax = fig.add_subplot(grid[:, 0])
        rmse_ax = fig.add_subplot(grid[0, 1])
        corridor_ax = fig.add_subplot(grid[1, 1])

        population = summary.population
        feasible = [item for item in population if item.corridor_satisfied]
        infeasible = [
            item for item in population if not item.corridor_satisfied
        ]
        _scatter_candidates(
            scatter_ax,
            infeasible,
            "#d97b29",
            "Коридор не выполнен",
        )
        _scatter_candidates(
            scatter_ax,
            feasible,
            "#007f73",
            "Коридор выполнен",
        )
        front = validation_pareto_front(population)
        if len(front) > 1:
            scatter_ax.plot(
                [item.weighted_complexity for item in front],
                [item.selection_rmse for item in front],
                color="#17233c",
                alpha=0.65,
                linewidth=1.3,
            )
        best = summary.best_candidate
        scatter_ax.scatter(
            [best.weighted_complexity],
            [best.selection_rmse],
            marker="*",
            s=240,
            color="#bd2d42",
            label="Выбрано в поколении",
            zorder=4,
        )
        scatter_ax.set_xlim(*x_limits)
        scatter_ax.set_ylim(max(0.0, y_limits[0]), y_limits[1])
        scatter_ax.set_yscale("symlog", linthresh=1.0, linscale=0.5)
        scatter_ax.set_xlabel("Взвешенная сложность")
        scatter_ax.set_ylabel("Валидационная RMSE (symlog)")
        scatter_ax.set_title("Популяция и Pareto-фронт")
        scatter_ax.grid(alpha=0.2)
        scatter_ax.legend(fontsize=8, loc="upper right")

        history = split_result.search.history[: summary.generation + 1]
        generations = [item.generation for item in history]
        rmse_ax.plot(
            generations,
            [item.best_candidate.selection_rmse for item in history],
            marker="o",
            color="#007f73",
        )
        rmse_ax.set_title("RMSE выбранного кандидата")
        rmse_ax.set_xlabel("Поколение")
        rmse_ax.set_ylabel("RMSE")
        rmse_ax.grid(alpha=0.2)

        corridor_ax.plot(
            generations,
            [
                item.best_candidate.validation_metrics.corridor_coverage
                for item in history
            ],
            marker="o",
            color="#536dfe",
        )
        corridor_ax.axhline(
            search.corridor_config.minimum_coverage,
            color="#bd2d42",
            linestyle="--",
            linewidth=1,
        )
        corridor_ax.set_ylim(-0.03, 1.03)
        corridor_ax.set_title("Покрытие коридора")
        corridor_ax.set_xlabel("Поколение")
        corridor_ax.set_ylabel("Доля точек")
        corridor_ax.grid(alpha=0.2)

        formula = best.expression.format(resolve_parameters=True)
        formula = textwrap.shorten(formula, width=135, placeholder=" …")
        fig.suptitle(
            f"Окно {split_index + 1}/{len(search.split_results)} · "
            f"поколение {summary.generation}/{search.config.generations} · "
            f"кандидатов: {len(population)}",
            fontsize=14,
        )
        fig.text(0.06, 0.025, f"Лучшая по правилу: {formula}", fontsize=9)
        fig.tight_layout(rect=(0, 0.065, 1, 0.93))

    movie = animation.FuncAnimation(
        fig,
        draw,
        frames=frames,
        interval=1000 / fps,
        repeat=False,
    )
    movie.save(str(path), writer=animation.PillowWriter(fps=fps), dpi=90)
    plt.close(fig)
    return path


def _scatter_candidates(ax, candidates, color: str, label: str) -> None:
    if not candidates:
        return
    ax.scatter(
        [item.weighted_complexity for item in candidates],
        [item.validation_metrics.rmse for item in candidates],
        color=color,
        alpha=0.72,
        s=48,
        label=label,
    )


def _limits(values: Sequence[float]) -> tuple[float, float]:
    lower = min(values)
    upper = max(values)
    margin = (upper - lower) * 0.08
    if margin == 0:
        margin = max(1.0, abs(lower) * 0.08)
    return lower - margin, upper + margin


def _mark_partitions(
    ax,
    development_size: int,
    search: TemporalSearchResult,
    show_validation: bool = True,
) -> None:
    if show_validation:
        for split in search.split_results:
            ax.axvspan(
                split.split.validation_start - 0.5,
                split.split.validation_end - 0.5,
                color="#536dfe",
                alpha=0.06,
            )
    ax.axvline(
        development_size - 0.5,
        color="#bd2d42",
        linestyle="--",
        linewidth=1.5,
        label="Начало контроля",
    )
