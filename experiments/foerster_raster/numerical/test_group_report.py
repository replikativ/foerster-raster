import unittest

import numpy as np

import group_report as report


class GroupAudit(unittest.TestCase):
    def test_hierarchy_precision(self):
        # Build the posterior from the observation and conditional residuals.
        design = np.eye(5)
        design[1:, 0] = -1
        design[1:] /= 0.35
        h = np.array([0, 1, 1, 1, 1])/4
        precision = design.T @ design + np.outer(h, h)/0.7**2
        m, cov = report.reference("hierarchy")
        np.testing.assert_allclose(precision @ cov, np.eye(5), atol=1e-12)
        np.testing.assert_allclose(precision @ m, h/0.7**2, atol=1e-12)

    def test_shell(self):
        # An independent grid in r, including the spherical Jacobian.
        r = np.linspace(0, 8, 10001)
        w = r**7 * np.exp(-r*r/2 - (r*r-8)**2/8)
        m, cov = report.reference("shell")
        np.testing.assert_allclose(m, np.zeros(8))
        np.testing.assert_allclose(cov, np.eye(8) * (w @ (r*r))/w.sum()/8, atol=1e-10)

    def test_audit(self):
        row = dict(model="hierarchy", method="joint", seed=1201, seconds=2, fit=1,
                   calls=2301, draws=",".join(["0"]*10000))
        for rows in ([row], [row, row], [dict(row, calls=1)], [dict(row, fit="nan")]):
            with self.assertRaises(ValueError):
                list(report.report(rows))
        with self.assertRaises(ValueError):
            report.evaluate(np.zeros((4, 2000, 5)), *report.reference("hierarchy"))


if __name__ == "__main__":
    unittest.main()
