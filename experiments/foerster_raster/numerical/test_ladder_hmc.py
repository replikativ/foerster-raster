import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from ladder_hmc_report import LEVELS, load, summarize


class Validation(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "models": {"case": [[0.1, 2]] * 3},
            "seeds": [1, 2, 3, 4],
            "draws": 800,
            "burn": 200,
        }
        rng = np.random.default_rng(341)
        self.rows = [
            {
                "name": "case",
                "level": level,
                "fixture_sha256": "sample",
                "build": 0.2,
                "warm": 0.1,
                "seconds": 1,
                "seed": seed,
                "accepted": 950,
                "grad": [1.0],
                "score": -1,
                "bytes": 49000,
                "eps": 0.1,
                "steps": 2,
                "draws": rng.normal(size=800).tolist(),
            }
            for level in LEVELS
            for seed in self.cfg["seeds"]
        ]

    def test_input_contract(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "rows"

            def read(rows):
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
                return load(path, self.cfg, "sample", "f")

            self.assertEqual(len(read(self.rows)[0]), 3)
            for changes in [
                {"seed": 2},
                {"steps": 1},
                {"eps": 0.2},
                {"fixture_sha256": "stale"},
                {"grad": [0]},
                {"seconds": -1},
                {"bytes": 0},
            ]:
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    read([self.rows[0] | changes] + self.rows[1:])
            with self.assertRaises(ValueError):
                read(self.rows[:-1])

    def test_moments_even_when_chains_agree(self):
        stats = summarize(self.rows[:4], {"reference": [0, 1]}, self.cfg, None)
        self.assertEqual(stats["status"], "ok")
        self.assertAlmostEqual(stats["total_s"], 4.3)
        bad = summarize(self.rows[:4], {"reference": [1, 1]}, self.cfg, None)
        self.assertIn("moments", bad["status"])

    def test_width_and_divergence(self):
        rows = self.rows[:4]
        rows[0]["divergences"] = 1
        self.assertIn("divergent", summarize(rows, {"reference": [0, 1]}, self.cfg, None)["status"])
        with self.assertRaises(ValueError):
            summarize(rows, {"reference": [0, 1]}, self.cfg | {"draws": 801}, None)


if __name__ == "__main__":
    unittest.main()
