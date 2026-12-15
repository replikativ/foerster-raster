"""Run from the output directory. Reject missing or unequal evaluations."""

import csv
import json
import math
from pathlib import Path
import sys


def read(path, name, variant):
    text = Path(path).read_text()
    if path == "score.log":
        text = text.split(":measured\n")[1]
    results = {}
    for line in text.splitlines():
        if "ROW {" not in line:
            continue
        row = json.loads(line.split("ROW ", 1)[1])
        if row.get("name", name) != name or row.get("variant", variant) != variant:
            continue
        n = row["n"]
        if n in results:
            raise ValueError(f"Duplicate {n} in {path}")
        results[n] = row
    return results


def values(row):
    if "results" in row:
        return row["results"]
    return [[row["score"], row["grad"]]]


def check(name, sizes, dim, points, path, reference, variants):
    ref = read(reference, name, "pymc")
    for variant in variants:
        rows = read(path, name, variant)
        if set(ref) != set(sizes) or set(rows) != set(sizes):
            raise ValueError(f"Missing or unexpected sizes for {name}, {variant}")
        for n in sizes:
            errors = []
            actual, expected = values(rows[n]), values(ref[n])
            if len(actual) != points or len(expected) != points:
                raise ValueError(f"Missing points for {name}")
            for (s, g), (v, h) in zip(actual, expected, strict=True):
                if len(g) != dim or len(h) != dim:
                    raise ValueError(f"Wrong gradient dimension for {name}")
                for x, y in zip([s, *g], [v, *h], strict=True):
                    if not (
                        math.isfinite(x)
                        and math.isfinite(y)
                        and math.isclose(x, y, rel_tol=1e-7, abs_tol=1e-6)
                    ):
                        raise ValueError((name, variant, n, x, y))
                    errors.append(abs(x - y))
            us, allocated = rows[n]["measure"]
            [py] = ref[n]["measure"]
            if not all(math.isfinite(t) and t > 0 for t in [us, py]):
                raise ValueError("Invalid time")
            yield [
                name,
                variant,
                n,
                round(us, 3),
                allocated,
                round(py, 3),
                round(us / py, 2),
                max(errors),
            ]


def report():
    for name, dim in [("linear", 2), ("decay", 1), ("golf", 2)]:
        yield from check(
            name,
            [100, 608, 1000, 10000, 100000],
            dim,
            1,
            "score.log",
            "p.log",
            ["baseline", "probe"],
        )
    yield from check(
        "marketing",
        [100, 130, 1000, 10000, 100000],
        15,
        3,
        "marketing.log",
        "pm.log",
        ["array"],
    )
    yield from check(
        "geo", [1040, 10000, 100000], 41, 2, "geo.log", "pg.log", ["array"]
    )


if __name__ == "__main__":
    rows = list(report())
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "model",
            "variant",
            "rows",
            "jvm_us",
            "caller_bytes",
            "pymc_us",
            "ratio",
            "max_abs_error",
        ]
    )
    writer.writerows(rows)
