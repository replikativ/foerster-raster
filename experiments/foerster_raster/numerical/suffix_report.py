"""Audit the complete default suffix experiment, then emit one CSV row per cell."""

import csv
import itertools
import math
import sys

import arviz as az
import numpy as np

COSTS = [0, 1024, 32768, 131072]
CASES = [(0.125, 0.5), (2.0, 0.5), (18.0, 0.5), (2.0, 2.0)]
METHODS = ["mh", "partial", "short"]
SEEDS = range(704, 708)
DRAWS = 1500
BURN = 250


def read_runs(rows):
    runs = {}
    for row in rows:
        n, seed = int(row["n"]), int(row["seed"])
        w, center = float(row["precision"]), float(row["center"])
        method = row["method"]
        key = (n, (w, center), method, seed)
        if key in runs or n not in COSTS or (w, center) not in CASES or seed not in SEEDS:
            raise ValueError(f"Unexpected or duplicate run {key}")
        step = {"mh": 2.4 / math.sqrt(2 + w), "partial": 0.18, "short": 0.05}
        if method not in step or not math.isclose(float(row["step"]), step[method]):
            raise ValueError(f"Unexpected kernel configuration {key}")
        seconds = float(row["seconds"])
        counts = tuple(int(row[k]) for k in ("starts", "calls", "burn"))
        if counts != (1, DRAWS + BURN + 1, BURN) or not 0 < seconds < math.inf:
            raise ValueError(f"Invalid replay counters or timing {key}")
        values = np.array(row["draws"].split(","), dtype=float)
        if values.size != DRAWS or not np.isfinite(values).all() or np.ptp(values) == 0:
            raise ValueError(f"Invalid or stuck chain {key}")
        runs[key] = (seconds, counts[1], values)
    expected = set(itertools.product(COSTS, CASES, METHODS, SEEDS))
    if runs.keys() != expected:
        raise ValueError(f"Missing {len(expected - runs.keys())} chains")
    return runs


def summarize(runs):
    for n, case, method in itertools.product(COSTS, CASES, METHODS):
        w, center = case
        mu, variance = w * center / (2 + w), 1 / (2 + w)
        times, counts, chains = zip(*(runs[n, case, method, seed] for seed in SEEDS))
        x = np.stack(chains)
        # A continuous proposal changes x almost surely on acceptance.
        accept = np.mean(np.diff(x, axis=1) != 0)
        bulk = float(az.ess(x))
        tail = float(az.ess(x, method="tail"))
        rhat = float(az.rhat(x))
        mean_error = (x.mean() - mu) / np.asarray(az.mcse(x)).item()
        squared = (x - mu) ** 2
        variance_error = (squared.mean() - variance) / np.asarray(az.mcse(squared)).item()
        if not np.isfinite([bulk, tail, rhat, mean_error, variance_error]).all():
            raise ValueError(f"Invalid diagnostics for {n} {case} {method}")
        ok = (rhat < 1.01 and min(bulk, tail) >= 400
              and max(abs(mean_error), abs(variance_error)) <= 4)
        yield dict(n=n, precision=w, center=center, method=method,
                   seconds=sum(times), calls=sum(counts), acceptance=accept,
                   mean=x.mean(), expected_mean=mu, sd=x.std(ddof=1),
                   expected_sd=math.sqrt(variance), mean_z=mean_error, variance_z=variance_error,
                   rhat=rhat, bulk=bulk, tail=tail, ess_s=bulk / sum(times),
                   ess_1k_calls=1000 * bulk / sum(counts), status="ok" if ok else "check")


if __name__ == "__main__":
    with open(sys.argv[1], newline="") as f:
        results = list(summarize(read_runs(csv.DictReader(f, delimiter="\t"))))
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    for result in results:
        writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in result.items()})
