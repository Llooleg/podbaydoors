"""Deterministic synthetic demonstration of the symbolic regression core."""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence

from symbolic_regression import (
    Binary,
    Constant,
    Expr,
    ExpressionEvaluationError,
    GeneticOperationError,
    GeneticOperators,
    OptimizationConfig,
    Parameter,
    ParameterNode,
    ParameterOptimizer,
    TreeGenerator,
    TreeGeneratorConfig,
    Unary,
    Variable,
)


SAMPLE_X = (0.5, 1.0, 1.5, 2.0)
OPTIMIZATION_X = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2)


def generator_config() -> TreeGeneratorConfig:
    """Return an explicit, small configuration suitable for a short demo."""

    return TreeGeneratorConfig(
        variables=("x",),
        min_depth=1,
        max_depth=3,
        max_nodes=9,
        unary_functions=("sin", "cos", "neg", "abs"),
        binary_operators=("add", "sub", "mul"),
        include_power=True,
        variable_probability=0.65,
        parameter_probability=0.7,
        leaf_probability=0.25,
        constant_lower=-3,
        constant_upper=3,
        exponent_lower=1,
        exponent_upper=3,
    )


def mixed_expression() -> Expr:
    """Build a structure with both linear and nonlinear parameters."""

    period_parameter = Parameter(
        "p",
        1,
        lower=0.5,
        upper=3,
        nonlinear=True,
    )
    basis = Unary(
        "sin",
        Binary("mul", ParameterNode(period_parameter), Variable("x")),
    )
    return Binary(
        "add",
        Binary(
            "mul",
            ParameterNode(Parameter("a", 0, lower=-6, upper=6)),
            basis,
        ),
        ParameterNode(Parameter("b", 0, lower=-3, upper=3)),
    )


def print_generated_trees(expressions: Sequence[Expr]) -> None:
    print("\n=== Случайные деревья ===")
    for index, expression in enumerate(expressions, start=1):
        method = "grow" if index % 2 else "full"
        complexity = expression.complexity()
        print(f"\n[{index}] метод: {method}")
        print(f"Формула: {expression}")
        print(
            "Узлы/глубина/параметры: "
            f"{complexity.node_count}/{complexity.depth}/"
            f"{complexity.free_parameters}"
        )
        try:
            values = tuple(
                expression.evaluate({"x": value}) for value in SAMPLE_X
            )
        except ExpressionEvaluationError as error:
            print(f"Значения: invalid ({error})")
        else:
            formatted = ", ".join(f"{value:.6g}" for value in values)
            print(f"x = {SAMPLE_X}")
            print(f"f(x) = ({formatted})")


def print_genetic_operations(
    expressions: Sequence[Expr],
    config: TreeGeneratorConfig,
    seed: int,
) -> None:
    print("\n=== Генетические операторы ===")
    operators = GeneticOperators(config, seed=seed + 1)
    first, second = expressions[:2]
    parameter_parent = next(
        (
            expression
            for expression in expressions
            if any(
                isinstance(node, (Constant, ParameterNode))
                for node in expression.walk()
            )
        ),
        first,
    )

    try:
        children = operators.crossover(first, second)
    except GeneticOperationError as error:
        print(f"Скрещивание: недоступно ({error})")
    else:
        for index, child in enumerate(children, start=1):
            print(f"Потомок {index}: {child}")

    operations = (
        ("Точечная мутация", operators.point_mutation, first),
        (
            "Мутация поддерева",
            operators.subtree_mutation,
            first,
        ),
        (
            "Мутация параметра",
            operators.parameter_mutation,
            parameter_parent,
        ),
    )
    for label, operation, source in operations:
        try:
            mutated = operation(source)
        except GeneticOperationError as error:
            print(f"{label}: недоступно ({error})")
        else:
            formatted = mutated.format(resolve_parameters=True)
            print(f"{label}: {formatted}")


def print_optimization() -> bool:
    print("\n=== Оптимизация параметров ===")
    expression = mixed_expression()
    rows = tuple({"x": value} for value in OPTIMIZATION_X)
    targets = tuple(
        2.5 * math.sin(2 * value) - 0.7 for value in OPTIMIZATION_X
    )
    optimizer = ParameterOptimizer(
        OptimizationConfig(max_evaluations=400, tolerance=1e-10)
    )
    result = optimizer.optimize(expression, rows, targets)

    print("Эталон: 2.5·sin(2·x)−0.7")
    print(f"Исходная структура: {expression}")
    print(f"Метод: {result.method}")
    print(f"Статус: {result.status}")
    for name, parameter in result.expression.parameters().items():
        print(f"Параметр {name}: {parameter.value:.8f}")
    print(f"MSE: {result.mse:.6g}")
    print(f"RMSE: {result.rmse:.6g}")
    print(
        "Оценок целевой функции: "
        f"{result.objective_evaluations}"
    )
    return result.converged


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Синтетическая демонстрация: "
            "деревья, генетические операторы, "
            "оптимизация."
        )
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=6)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    if arguments.count < 2:
        parser.error("--count must be at least 2")

    config = generator_config()
    generator = TreeGenerator(config, seed=arguments.seed)
    expressions = [
        generator.generate("grow" if index % 2 == 0 else "full")
        for index in range(arguments.count)
    ]

    print(
        "Синтетическая демонстрация; "
        "total_incidents.csv не используется."
    )
    print(f"Seed: {arguments.seed}")
    print_generated_trees(expressions)
    print_genetic_operations(expressions, config, arguments.seed)
    return 0 if print_optimization() else 1


if __name__ == "__main__":
    raise SystemExit(main())
