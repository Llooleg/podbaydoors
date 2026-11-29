import io
import unittest
from contextlib import redirect_stderr, redirect_stdout

import demo


class DemoTests(unittest.TestCase):
    def run_demo(self, *arguments):
        output = io.StringIO()
        with redirect_stdout(output):
            status = demo.main(arguments)
        return status, output.getvalue()

    def test_demo_runs_and_shows_all_core_stages(self):
        status, output = self.run_demo("--seed", "42", "--count", "4")

        self.assertEqual(status, 0)
        self.assertIn("Случайные деревья", output)
        self.assertIn("Генетические операторы", output)
        self.assertIn("Оптимизация параметров", output)
        self.assertIn("Статус: converged", output)
        self.assertIn("bounded-nelder-mead+least-squares", output)
        self.assertIn(
            "total_incidents.csv не используется",
            output,
        )

    def test_demo_output_is_reproducible(self):
        first = self.run_demo("--seed", "7", "--count", "4")
        second = self.run_demo("--seed", "7", "--count", "4")

        self.assertEqual(first, second)

    def test_demo_requires_two_trees_for_crossover(self):
        errors = io.StringIO()
        with redirect_stderr(errors):
            with self.assertRaises(SystemExit) as context:
                demo.main(("--count", "1"))

        self.assertEqual(context.exception.code, 2)
        self.assertIn("--count must be at least 2", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
