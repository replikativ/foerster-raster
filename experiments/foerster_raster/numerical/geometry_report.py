"""Compare full, reduced and auxiliary-force chains using one audit."""
import csv
import itertools
from pathlib import Path
import sys

import numpy as np

from group_report import DIMS, evaluate, reference

ARMS = {"gen": ["hmc"], "pymc": ["nuts"], "snapshot": ["local", "full", "reduced"],
        "foerster": ["local", "full"]}


def read(system, rows):
    seeds = range(4) if system == "pymc" else range(1401, 1405)
    data = {}
    builds = {}
    for row in rows:
        case, arm, seed = row["model"], row["method"], int(row["seed"])
        key = case, arm, seed
        if key in data or case not in DIMS or arm not in ARMS[system]:
            raise ValueError("Duplicate or unknown run")
        values = np.array(row["draws"].split(","), dtype=float).reshape(2000, DIMS[case])
        build, seconds = float(row["build"]), float(row["seconds"])
        if not (0 < seconds < np.inf and 0 < build < np.inf and np.isfinite(values).all()):
            raise ValueError("Nonfinite values or invalid times")
        calls = 2301 if arm in ("local", "full") else 0
        if int(row["calls"]) != calls or builds.setdefault(case, build) != build:
            raise ValueError("Unexpected replay count or changed build")
        div = int(row["divergences"]) if system == "pymc" else 0
        if not 0 <= div <= 2000:
            raise ValueError("Invalid divergence count")
        data[key] = seconds, div, values
    if set(data) != set(itertools.product(DIMS, ARMS[system], seeds)):
        raise ValueError("Incomplete experiment")
    return data, builds, seeds


def summarize(system, rows):
    data, builds, seeds = read(system, rows)
    for case, arm in itertools.product(DIMS, ARMS[system]):
        chains = [data[case, arm, i] for i in seeds]
        seconds = sum(t for t, _, _ in chains)
        divergences = sum(d for _, d, _ in chains)
        stats = evaluate(np.stack([v for _, _, v in chains]), *reference(case))
        if divergences:
            stats["status"] = "check"
        yield dict(model=case, system=system, method=arm, setup=builds[case], seconds=seconds,
                   **stats, divergences=divergences if system == "pymc" else "",
                   ess_s=stats["bulk"]/seconds)


if __name__ == "__main__":
    csv.field_size_limit(1024 * 1024)
    results = []
    for file in sys.argv[1:]:
        with open(file, newline="") as f:
            results.extend(summarize(Path(file).stem, csv.DictReader(f, delimiter="\t")))
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    for result in results:
        writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in result.items()})
