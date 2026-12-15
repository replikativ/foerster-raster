import unittest
from unittest.mock import patch

import numpy as np

from chain_report import expected, moments, report


class ChainAudit(unittest.TestCase):
    def test_references(self):
        for case in ["robust", "logistic32", "logistic512"]:
            mean, cov = moments(case)
            self.assertTrue(np.isfinite(mean).all())
            self.assertTrue((np.linalg.eigvalsh(cov) > 0).all())
        self.assertTrue(np.all(np.diag(moments("logistic32")[1]) >
                               np.diag(moments("logistic512")[1])))

    def test_invalid_rows(self):
        row = dict(model="robust", method="plate6", draws=",".join(["0"]*8000),
                   seconds=1, build=2, accepted=8600, seed=1501)
        rows = [dict(row, seed=seed, method=method)
                for _, method in expected("plate-long") for seed in range(1501, 1505)]
        with patch("chain_report.evaluate", return_value={"bulk": 600, "status": "ok"}):
            result = list(report("plate-long", rows))
            self.assertEqual(len(result), 2)
            self.assertEqual(result[0]["ess_s"], 150)
            self.assertAlmostEqual(result[0]["acceptance"], 8600/8800)
            for key, val in [("seconds", "nan"), ("build", 1), ("draws", "0"),
                             ("draws", "nan," + row["draws"][2:]), ("accepted", 8801),
                             ("seed", 1401), ("method", "hmc"), ("calls", 1)]:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    list(report("plate-long", [dict(row, **{key: val}), *rows[1:]]))
            for bad in [rows[:-1], rows+[row]]:
                with self.assertRaises(ValueError):
                    list(report("plate-long", bad))


if __name__ == "__main__":
    unittest.main()
