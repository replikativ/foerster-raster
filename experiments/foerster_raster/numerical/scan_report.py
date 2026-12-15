"""Check the full score and two sensitivities before comparing warm times."""
import csv
import math
import sys
from pathlib import Path

SIZES = (32, 512, 4096)


def reference(n):
    a, b = 0.78, 0.55
    pos, vel, pa, pb, vb = 0.0, 0.5, 0.0, 0.0, 0.0
    score = -math.log(2 * math.pi) - (a*a + b*b) / 2
    da, db = -a, -b
    for i in range(n):
        pos, vel, pa, pb, vb = (
            a * pos + vel, b * vel + math.sin(i * 0.05),
            pos + a * pa, a * pb + vb, vel + b * vb,
        )
        delta = math.cos(i * 0.02) - pos
        score -= math.log(0.5 * math.sqrt(2 * math.pi)) + 2 * delta**2
        da += 4 * delta * pa
        db += 4 * delta * pb
    return score, da, db


def validated(path, label):
    system = label
    found = set()
    for line in Path(path).read_text().splitlines():
        if not line.startswith(system + ","):
            continue
        _, size, micros, score, da, db, *extra = line.split(",")
        n, elapsed = int(size), float(micros)
        actual = tuple(map(float, (score, da, db)))
        if n not in SIZES or n in found or not 0 < elapsed < math.inf:
            raise ValueError(f"Invalid measurement in {path}: {line}")
        if not all(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-9)
                   for a, b in zip(actual, reference(n))):
            raise ValueError(f"Score or gradient mismatch in {path}: {line}")
        if len(extra) != int(system == "raster") or (extra and int(extra[0]) < 0):
            raise ValueError(f"Invalid allocation data in {path}: {line}")
        yield [label, n, elapsed, *actual, extra[0] if extra else ""]
        found.add(n)
    if found != set(SIZES):
        raise ValueError(f"Incomplete run in {path}")


if __name__ == "__main__":
    labels = ["raster", "gen", "pymc", "pymc-numba"]
    if len(sys.argv) != 5:
        raise SystemExit("Pass Raster, Gen, PyMC and PyMC-Numba logs in order")
    rows = [row for path, label in zip(sys.argv[1:], labels)
            for row in validated(path, label)]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["system", "steps", "median_us", "joint", "da", "db", "thread_bytes"])
    out.writerows(rows)
