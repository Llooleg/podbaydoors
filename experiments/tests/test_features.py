import unittest
from datetime import datetime, timedelta

from symbolic_regression import (
    CurrentColumnFeature,
    ElapsedTimeFeature,
    FeatureProvider,
    FeatureProviderConfig,
    Observation,
    TargetLagFeature,
)


def make_observations(count=5):
    origin = datetime(2026, 1, 1)
    return tuple(
        Observation(
            timestamp=origin + timedelta(minutes=index),
            target=10 + index,
            source={"external": str(100 + index)},
        )
        for index in range(count)
    )


def make_provider(lag=1):
    return FeatureProvider(
        FeatureProviderConfig(
            (
                ElapsedTimeFeature("time", 60),
                TargetLagFeature("lagged", lag),
                CurrentColumnFeature("external", "external"),
            )
        ),
        target_column="target",
    )


class FeatureConfigurationTests(unittest.TestCase):
    def test_feature_configuration_is_validated(self):
        invalid_features = (
            (),
            (ElapsedTimeFeature("", 1),),
            (ElapsedTimeFeature("same", 1), TargetLagFeature("same", 1)),
        )
        for features in invalid_features:
            with self.subTest(features=features):
                with self.assertRaises(ValueError):
                    FeatureProviderConfig(features)
        with self.assertRaises(TypeError):
            FeatureProviderConfig(("time",))

    def test_time_units_and_lags_are_validated(self):
        for unit in (0, -1, float("nan"), float("inf")):
            with self.subTest(unit=unit):
                with self.assertRaises(ValueError):
                    ElapsedTimeFeature("time", unit)
        for lag in (0, -1, True, 1.5):
            with self.subTest(lag=lag):
                with self.assertRaises(ValueError):
                    TargetLagFeature("lag", lag)
        with self.assertRaises(ValueError):
            CurrentColumnFeature("feature", "")

    def test_current_target_column_is_forbidden(self):
        with self.assertRaisesRegex(ValueError, "current target"):
            FeatureProvider(
                FeatureProviderConfig(
                    (CurrentColumnFeature("leak", "target"),)
                ),
                target_column="target",
            )


class FeatureConstructionTests(unittest.TestCase):
    def test_time_lag_and_current_column_features_are_built(self):
        result = make_provider().transform(make_observations())

        self.assertEqual(result.dropped_initial_rows, 1)
        self.assertEqual(result.history_mode, "actual")
        self.assertEqual(len(result.observations), 4)
        first = result.observations[0]
        self.assertEqual(first.source_index, 1)
        self.assertEqual(first.target, 11)
        self.assertEqual(
            dict(first.variables),
            {"time": 1, "lagged": 10, "external": 101},
        )
        self.assertEqual(result.targets, (11, 12, 13, 14))
        self.assertEqual(result.variables[1]["lagged"], 11)

    def test_larger_lag_drops_exact_required_history(self):
        result = make_provider(lag=2).transform(make_observations())

        self.assertEqual(result.dropped_initial_rows, 2)
        self.assertEqual(result.observations[0].source_index, 2)
        self.assertEqual(result.observations[0].variables["lagged"], 10)
        self.assertEqual(result.observations[0].target, 12)

    def test_future_observations_do_not_change_existing_features(self):
        observations = make_observations(4)
        provider = make_provider()

        full = provider.transform(observations)
        prefix = provider.transform(observations[:3])

        self.assertEqual(full.observations[:2], prefix.observations)

    def test_feature_rows_without_lags_keep_all_observations(self):
        provider = FeatureProvider(
            FeatureProviderConfig((ElapsedTimeFeature("time", 60),)),
            target_column="target",
        )

        result = provider.transform(make_observations(3))

        self.assertEqual(result.dropped_initial_rows, 0)
        self.assertEqual(result.history_mode, "none")
        self.assertEqual(len(result.observations), 3)
        self.assertEqual(result.variables[-1]["time"], 2)

    def test_unsorted_or_duplicate_observations_are_rejected(self):
        observations = make_observations(3)
        cases = [
            (observations[1], observations[0], observations[2]),
            (observations[0], observations[0], observations[2]),
        ]
        for case in cases:
            with self.subTest(case=case):
                with self.assertRaisesRegex(ValueError, "strictly increasing"):
                    make_provider().transform(case)

    def test_lag_consuming_all_observations_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "consumes all"):
            make_provider(lag=3).transform(make_observations(3))

    def test_invalid_current_column_values_are_rejected(self):
        observations = list(make_observations(2))
        for value in ("missing", "invalid", "nan", "inf"):
            with self.subTest(value=value):
                source = {} if value == "missing" else {"external": value}
                observations[1] = Observation(
                    timestamp=observations[1].timestamp,
                    target=observations[1].target,
                    source=source,
                )
                provider = FeatureProvider(
                    FeatureProviderConfig(
                        (CurrentColumnFeature("external", "external"),)
                    ),
                    target_column="target",
                )
                with self.assertRaises(ValueError):
                    provider.transform(observations)

    def test_empty_observations_are_rejected(self):
        with self.assertRaises(ValueError):
            make_provider().transform(())

    def test_feature_mapping_is_immutable(self):
        result = make_provider().transform(make_observations())

        with self.assertRaises(TypeError):
            result.observations[0].variables["time"] = 100


if __name__ == "__main__":
    unittest.main()
