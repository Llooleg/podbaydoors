import tempfile
import unittest
from pathlib import Path

from symbolic_regression import DataLoader, DataLoaderConfig


class DataLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory(dir=".")
        self.directory = Path(self.temporary_directory.name)
        self.loader = DataLoader(DataLoaderConfig("timestamp", "target"))

    def tearDown(self):
        self.temporary_directory.cleanup()

    def write_csv(self, content):
        path = self.directory / "observations.csv"
        path.write_text(content, encoding="utf-8")
        return path

    def test_rows_are_sorted_and_numeric_targets_are_parsed(self):
        path = self.write_csv(
            "timestamp,target,external\n"
            "2026-01-01 00:01:00,2,20\n"
            "2026-01-01 00:00:00,1,10\n"
            "2026-01-01 00:02:00,3,30\n"
        )

        result = self.loader.load(path)

        self.assertEqual(tuple(item.target for item in result), (1, 2, 3))
        self.assertEqual(result[0].source["external"], "10")
        self.assertLess(result[0].timestamp, result[1].timestamp)

    def test_explicit_timestamp_format_is_supported(self):
        path = self.write_csv(
            "timestamp,target\n"
            "01/02/2026 03:04,5\n"
        )
        loader = DataLoader(
            DataLoaderConfig("timestamp", "target", "%d/%m/%Y %H:%M")
        )

        result = loader.load(path)

        self.assertEqual(result[0].timestamp.year, 2026)
        self.assertEqual(result[0].timestamp.month, 2)
        self.assertEqual(result[0].timestamp.day, 1)
        self.assertEqual(result[0].target, 5)

    def test_configuration_is_validated(self):
        cases = [
            ("", "target", None),
            ("timestamp", "", None),
            ("same", "same", None),
            ("timestamp", "target", ""),
        ]
        for arguments in cases:
            with self.subTest(arguments=arguments):
                with self.assertRaises(ValueError):
                    DataLoaderConfig(*arguments)

    def test_missing_and_duplicate_headers_are_rejected(self):
        cases = [
            "timestamp,value\n2026-01-01 00:00:00,1\n",
            "timestamp,timestamp,target\n2026-01-01 00:00:00,x,1\n",
        ]
        for content in cases:
            with self.subTest(content=content):
                with self.assertRaises(ValueError):
                    self.loader.load(self.write_csv(content))

    def test_duplicate_timestamps_are_rejected(self):
        path = self.write_csv(
            "timestamp,target\n"
            "2026-01-01 00:00:00,1\n"
            "2026-01-01 00:00:00,2\n"
        )

        with self.assertRaisesRegex(ValueError, "duplicate timestamps"):
            self.loader.load(path)

    def test_invalid_timestamps_are_rejected(self):
        path = self.write_csv("timestamp,target\nnot-a-date,1\n")

        with self.assertRaisesRegex(ValueError, "invalid timestamp"):
            self.loader.load(path)

    def test_invalid_targets_are_rejected(self):
        for target in ("value", "nan", "inf", "-inf"):
            with self.subTest(target=target):
                path = self.write_csv(
                    "timestamp,target\n"
                    f"2026-01-01 00:00:00,{target}\n"
                )
                with self.assertRaises(ValueError):
                    self.loader.load(path)

    def test_empty_and_malformed_csv_are_rejected(self):
        cases = [
            "",
            "timestamp,target\n",
            "timestamp,target\n2026-01-01 00:00:00\n",
        ]
        for content in cases:
            with self.subTest(content=content):
                with self.assertRaises(ValueError):
                    self.loader.load(self.write_csv(content))

    def test_mixed_timezone_awareness_is_rejected(self):
        path = self.write_csv(
            "timestamp,target\n"
            "2026-01-01 00:00:00,1\n"
            "2026-01-01T00:01:00Z,2\n"
        )

        with self.assertRaisesRegex(ValueError, "mixes naive"):
            self.loader.load(path)

    def test_source_mapping_is_immutable(self):
        path = self.write_csv(
            "timestamp,target\n2026-01-01 00:00:00,1\n"
        )
        result = self.loader.load(path)

        with self.assertRaises(TypeError):
            result[0].source["target"] = "changed"


if __name__ == "__main__":
    unittest.main()
