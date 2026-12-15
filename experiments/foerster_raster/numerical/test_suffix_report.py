import unittest
from unittest.mock import patch

import numpy as np
import suffix_report as report


class Audit(unittest.TestCase):
    def setUp(self):
        patcher = patch.multiple(report, COSTS=[0], CASES=[(2.0, 0.5)], METHODS=["partial"])
        patcher.start()
        self.addCleanup(patcher.stop)
        self.rows = []
        for seed in report.SEEDS:
            xs = np.random.default_rng(seed).normal(0.25, 0.5, report.DRAWS)
            self.rows.append(dict(n=0, seed=seed, precision=2, center=0.5, method="partial",
                                  step=0.18, starts=1, burn=250, calls=1751, seconds=1,
                                  draws=",".join(map(str, xs))))

    def test_reference(self):
        row, = report.summarize(report.read_runs(self.rows))
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["expected_mean"], 0.25)
        self.assertEqual(row["expected_sd"], 0.5)
        self.assertEqual(row["calls"], 7004)
        self.assertEqual(row["acceptance"], 1)
        self.assertAlmostEqual(row["ess_s"] * 4, row["bulk"])

    def test_invalid_diagnostics(self):
        for row in self.rows:
            row["draws"] = ",".join(str(float(x) + 1) for x in row["draws"].split(","))
        result, = report.summarize(report.read_runs(self.rows))
        self.assertEqual(result["status"], "check")

    def test_invalid_run(self):
        for key, value in dict(starts=2, calls=1750, seconds="NaN", step=0.05,
                               method="rhm", n=9, precision=1, center=1, seed=42,
                               draws=",".join(["0"] * report.DRAWS)).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                report.read_runs([dict(self.rows[0], **{key: value}), *self.rows[1:]])

    def test_missing_or_duplicate(self):
        for rows in (self.rows[1:], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                report.read_runs(rows)


if __name__ == "__main__":
    unittest.main()
