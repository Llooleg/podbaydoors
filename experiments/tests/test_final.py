import csv
import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import final
from symbolic_regression import (
    DataLoader,
    DataLoaderConfig,
    FeatureProvider,
    expression_from_dict,
)


class FinalExperimentTests(unittest.TestCase):
    def make_csv(self, directory: Path) -> Path:
        path = directory / "synthetic.csv"
        targets = []
        with path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("Дата", "Кол. инцидентов", "Доступно"))
            started = datetime(2026, 1, 1)
            for index in range(44):
                previous = targets[-1] if targets else 5.0
                target = 4.0 + 1.8 * index + 0.2 * previous
                targets.append(target)
                writer.writerow(
                    (
                        (started + timedelta(seconds=30 * index)).isoformat(),
                        target,
                        index % 5 - 2,
                    )
                )
        return path

    def arguments(self, directory: Path, csv_path: Path):
        return final.build_parser().parse_args(
            (
                "--csv",
                str(csv_path),
                "--output-dir",
                str(directory / "results"),
                "--report",
                str(directory / "REPORT.md"),
                "--run-id",
                "integration",
                "--holdout-size",
                "5",
                "--folds",
                "2",
                "--validation-size",
                "4",
                "--population-size",
                "6",
                "--generations",
                "1",
                "--max-evaluations",
                "100",
                "--animation-fps",
                "4",
            )
        )

    def test_complete_pipeline_and_animation(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            csv_path = self.make_csv(directory)
            artifacts = final.run_experiment(
                self.arguments(directory, csv_path)
            )

            self.assertEqual(artifacts.control_metrics.count, 5)
            self.assertEqual(len(artifacts.search.split_results), 2)
            self.assertTrue(
                all(
                    item.split.validation_end <= 38
                    for item in artifacts.search.split_results
                )
            )
            for split in artifacts.search.split_results:
                for summary in split.search.history:
                    self.assertEqual(len(summary.population), 6)

            output = artifacts.output_dir
            expected = {
                "config.json",
                "formula.json",
                "metrics.json",
                "search.json",
                "predictions.csv",
                "validation_predictions.csv",
                "fit.png",
                "errors.png",
                "corridor.png",
                "pareto.png",
                "search_process.gif",
            }
            self.assertTrue(
                expected.issubset({item.name for item in output.iterdir()})
            )
            for plot in artifacts.plot_paths.values():
                self.assertEqual(plot.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            animation = artifacts.animation_path
            self.assertIsNotNone(animation)
            self.assertEqual(animation.read_bytes()[:6], b"GIF89a")
            self.assertGreater(animation.stat().st_size, 1000)

            configuration = json.loads(
                (output / "config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(configuration["corridor"]["reference"], "actual")
            self.assertEqual(
                configuration["corridor"]["minimum_coverage"],
                0.95,
            )
            self.assertEqual(len(configuration["config_hash"]), 64)

            formula = json.loads(
                (output / "formula.json").read_text(encoding="utf-8")
            )
            restored = expression_from_dict(formula["expression"])
            self.assertEqual(
                restored.to_dict(),
                artifacts.final_expression.to_dict(),
            )

            dataset = FeatureProvider(
                final.feature_config("time_lag"),
                target_column="Кол. инцидентов",
            ).transform(
                DataLoader(
                    DataLoaderConfig(
                        timestamp_column="Дата",
                        target_column="Кол. инцидентов",
                    )
                ).load(csv_path)
            )
            with (output / "predictions.csv").open(
                encoding="utf-8",
                newline="",
            ) as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), len(dataset.observations))
            for index, row in enumerate(rows):
                expected_prediction = restored.evaluate(
                    dataset.variables[index]
                )
                self.assertAlmostEqual(
                    float(row["prediction"]),
                    expected_prediction,
                    places=12,
                )
            self.assertEqual(
                {row["partition"] for row in rows},
                {"train", "test"},
            )
            with (output / "validation_predictions.csv").open(
                encoding="utf-8",
                newline="",
            ) as source:
                validation_rows = list(csv.DictReader(source))
            self.assertEqual(len(validation_rows), 8)
            self.assertIn(
                "эксперимент integration",
                (directory / "REPORT.md").read_text(encoding="utf-8"),
            )

    def test_custom_json_config_runs_and_overrides_cli(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.make_csv(directory)
            payload = {
                "data": {"csv": "synthetic.csv"},
                "features": [
                    {
                        "type": "ElapsedTimeFeature",
                        "name": "time",
                        "unit_seconds": 60.0,
                    },
                    {
                        "type": "TargetLagFeature",
                        "name": "previous",
                        "lag": 1,
                    },
                    {
                        "type": "CurrentColumnFeature",
                        "name": "available",
                        "column": "Доступно",
                    },
                ],
                "partition": {
                    "holdout_size": 5,
                    "folds": 2,
                    "validation_size": 4,
                },
                "generator": {
                    "max_depth": 3,
                    "max_nodes": 9,
                    "unary_functions": ["neg"],
                    "binary_operators": ["add", "sub", "mul"],
                    "include_power": False,
                },
                "gp": {
                    "population_size": 6,
                    "generations": 0,
                    "seed": 9,
                    "elite_size": 1,
                    "tournament_size": 2,
                },
                "optimization": {
                    "max_evaluations": 80,
                    "tolerance": 1e-8,
                },
                "corridor": {
                    "reference": "prediction",
                    "minimum_coverage": 0.8,
                },
                "output": {
                    "output_dir": "custom-results",
                    "report": "CUSTOM_REPORT.md",
                    "run_id": "custom",
                    "no_animation": True,
                },
            }
            config_path = directory / "custom.json"
            config_path.write_text(
                json.dumps(payload, ensure_ascii=False),
                encoding="utf-8",
            )
            arguments = final.build_parser().parse_args(
                ("--config", str(config_path), "--seed", "999")
            )

            artifacts = final.run_experiment(arguments)

            self.assertEqual(
                artifacts.output_dir,
                (directory / "custom-results" / "custom").resolve(),
            )
            self.assertEqual(artifacts.search.config.seed, 9)
            self.assertIsNone(artifacts.animation_path)
            self.assertEqual(artifacts.control_metrics.count, 5)
            saved = json.loads(
                (artifacts.output_dir / "config.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                saved["source_config"],
                str(config_path.resolve()),
            )
            self.assertEqual(saved["generator"]["max_depth"], 3)
            self.assertEqual(saved["generator"]["max_nodes"], 9)
            self.assertEqual(saved["generator"]["unary_functions"], ["neg"])
            self.assertEqual(saved["optimization"]["tolerance"], 1e-8)
            self.assertEqual(saved["corridor"]["reference"], "prediction")
            self.assertEqual(saved["corridor"]["minimum_coverage"], 0.8)
            self.assertEqual(
                [item["name"] for item in saved["features"]],
                ["time", "previous", "available"],
            )
            self.assertIn(
                "эксперимент custom",
                (directory / "CUSTOM_REPORT.md").read_text(
                    encoding="utf-8"
                ),
            )

    def test_unknown_config_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "invalid.json"
            path.write_text(
                json.dumps({"gp": {"population": 10}}),
                encoding="utf-8",
            )
            arguments = final.build_parser().parse_args(
                ("--config", str(path))
            )
            with self.assertRaisesRegex(ValueError, "unknown config keys"):
                final.run_experiment(arguments)

    def test_shipped_example_config_is_valid(self):
        path = Path(final.__file__).with_name("experiment_config.json")
        arguments = final.build_parser().parse_args(
            ("--config", str(path))
        )
        merged = final.apply_config_file(arguments)
        features = final.custom_feature_config(merged)
        self.assertEqual(merged.seed, 42)
        self.assertEqual(merged.population_size, 16)
        self.assertEqual(len(features.features), 2)

    def test_invalid_holdout_fails_before_creating_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            csv_path = self.make_csv(directory)
            arguments = self.arguments(directory, csv_path)
            arguments.holdout_size = 1000

            with self.assertRaises(ValueError):
                final.run_experiment(arguments)
            self.assertFalse((directory / "results").exists())


if __name__ == "__main__":
    unittest.main()
