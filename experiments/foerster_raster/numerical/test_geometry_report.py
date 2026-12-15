import unittest

from geometry_report import read


class GeometryAudit(unittest.TestCase):
    def test_validation(self):
        rows = [dict(model=case, seed=seed, method=arm, seconds=1, build=2,
                     calls=0 if arm == "reduced" else 2301, draws=",".join(["0"]*(2000*d)))
                for case, d in (("hierarchy", 5), ("shell", 8))
                for seed in range(1401, 1405) for arm in ("reduced", "local", "full")]
        self.assertEqual(len(read("snapshot", rows)[0]), 24)
        for key, value in (("calls", 2301), ("draws", "0"), ("seconds", "inf"), ("build", 3),
                           ("method", "unknown"), ("seed", 999)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                read("snapshot", [dict(rows[0], **{key: value}), *rows[1:]])
        with self.assertRaises(ValueError):
            read("snapshot", rows[:-1])


if __name__ == "__main__":
    unittest.main()
