import unittest
from unittest.mock import patch

import numpy as np
import warmup_report as report
import shortlist_report as shortlist


class Audit(unittest.TestCase):
    def test_linear_posterior(self):
        for case in ("weak", "ridge", "shift"):
            _, b, c, y, sd = report.CASES[case]
            h = np.array([b, c])
            cov = np.linalg.inv(2 * np.eye(2) + np.outer(h, h)/sd**2)
            m = (cov @ h) * y/sd**2
            raw = cov + np.outer(m, m)
            np.testing.assert_allclose(report.reference(case)[:5],
                                       [*m, raw[0, 0], raw[1, 1], raw[0, 1]], atol=1e-10)

    def test_nonlinear_symmetry(self):
        for case in ("curved", "wells"):
            moments = report.reference(case)
            np.testing.assert_allclose(moments[[0, 4, 5]], [0, 0, 0.5], atol=1e-10)

    def test_shortlist(self):
        rows = [dict(model="weak", seed=seed, method=m, screen=i,
                     confirm=6-i if i >= 4 else "", selected=str(i == 4).lower(),
                     cost=1, seconds=2, calls=1201 if m == "joint" else 2401,
                     x=",".join(map(str, np.random.default_rng(seed).normal(size=1000))),
                     z=",".join(map(str, np.random.default_rng(seed+9).normal(size=1000))))
                for i, m in enumerate(shortlist.ARMS, 1) for seed in shortlist.SEEDS]
        with patch.dict(report.CASES, {"weak": report.CASES["weak"]}, clear=True):
            self.assertEqual(len(list(shortlist.report(rows))), 5)
            for change in (dict(calls=2401), dict(confirm=""), dict(selected="true"),
                           dict(screen=0), dict(cost=2), dict(seconds="nan")):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    list(shortlist.report([dict(r, **change) if r["method"] == "joint" else r
                                           for r in rows]))

    def test_audit(self):
        rows = [dict(model="weak", seed=seed, method=method, pilot_score=score,
                     pilot_seconds=0.5, seconds=2, calls=2401, selected=str(score == 4).lower(),
                     x=",".join(map(str, np.random.default_rng(seed).normal(size=1000))),
                     z=",".join(map(str, np.random.default_rng(seed+9).normal(size=1000))))
                for score, method in enumerate(report.METHODS, 1) for seed in report.SEEDS]
        with patch.dict(report.CASES, {"weak": report.CASES["weak"]}, clear=True):
            self.assertEqual(len(list(report.summarize(report.read_runs(rows)))), 4)
            for key, value in (("seed", 31), ("seconds", "nan"), ("calls", 1),
                               ("x", "0"), ("selected", "true"), ("pilot_score", 42)):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    list(report.summarize(report.read_runs([dict(rows[0], **{key: value}), *rows[1:]])))
            with self.assertRaises(ValueError):
                report.read_runs(rows[:-1])


if __name__ == "__main__":
    unittest.main()
