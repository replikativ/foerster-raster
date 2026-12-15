"""Held-out group comparisons against Gaussian and radial reference moments."""

import csv
import itertools
import sys

import arviz as az
import numpy as np
from scipy.integrate import quad_vec

DIMS = {"hierarchy": 5, "shell": 8}
METHODS = ["scalar", "diag", "joint"]
SEEDS = range(1201, 1205)


def reference(case):
    d = DIMS[case]
    if case == "hierarchy":
        prior = np.ones((d, d)) + np.diag([0] + [0.35**2]*(d-1))
        h = np.array([0] + [0.25]*(d-1))
        u = prior @ h
        var = h @ u + 0.7**2
        return u / var, prior - np.outer(u, u) / var

    def density(s):
        weight = s**(d/2-1) * np.exp(-s/2 - (s-8)**2/8)
        return weight * np.array([1, s])

    integrals, error = quad_vec(density, 0, np.inf)
    if not np.isfinite(integrals).all() or error > 1e-7 * integrals[0]:
        raise ValueError("Uncertain radial integral")
    return np.zeros(d), np.eye(d) * integrals[1] / (d * integrals[0])


def evaluate(x, mean, cov):
    centered = x - mean
    dims = range(len(mean))
    series = [centered[:, :, i] for i in dims]
    products = [(series[i] * series[j], cov[i, j]) for i in dims for j in range(i+1)]
    monitored = series + [v*v for v in series] + [np.sum(centered**2, axis=2)]
    if any(np.ptp(v) == 0 for v in monitored):
        raise ValueError("Constant monitored statistic")
    errors = []
    for v, expected in [(v, 0) for v in series] + products:
        se = np.asarray(az.mcse(v)).item()
        errors.append(abs(v.mean() - expected)/se if se > 0 else np.inf)
    bulk, tail, rhats = ([float(f(v)) for v in monitored] for f in
                         (az.ess, lambda v: az.ess(v, method="tail"), az.rhat))
    ok = (np.isfinite([*bulk, *tail, *rhats, *errors]).all() and min(bulk + tail) >= 400
          and max(rhats) < 1.01 and max(errors) <= 4)
    return dict(bulk=min(bulk), tail=min(tail), rhat=max(rhats),
                max_mcse_error=max(errors), status="ok" if ok else "check")


def report(rows, followup=False):
    methods = ["joint"] if followup else METHODS
    seeds = range(1301, 1305) if followup else SEEDS
    burn, n = (800, 8000) if followup else (300, 2000)
    runs, costs = {}, {}
    for row in rows:
        case, arm = row["model"], row["method"]
        key = case, arm, int(row["seed"])
        d = DIMS[case]
        fit, seconds = float(row["fit"]), float(row["seconds"])
        calls = 1 + (burn + n) * (d if arm == "scalar" else 1)
        if key in runs or int(row["calls"]) != calls or costs.setdefault(case, fit) != fit:
            raise ValueError("Duplicate row, changed fit or replay count")
        draws = np.array(row["draws"].split(","), dtype=float).reshape(n, d)
        if not (0 < seconds < np.inf and 0 < fit < np.inf and np.isfinite(draws).all()):
            raise ValueError("Invalid time or draws")
        runs[key] = seconds, draws
    if set(runs) != set(itertools.product(DIMS, methods, seeds)):
        raise ValueError("Incomplete or unexpected grid")
    for case in DIMS:
        mean, cov = reference(case)
        for arm in methods:
            chains = [runs[case, arm, seed] for seed in seeds]
            stats = evaluate(np.stack([v for _, v in chains]), mean, cov)
            seconds = sum(t for t, _ in chains)
            fit = 0 if arm == "scalar" else costs[case]
            yield dict(model=case, method=arm, seconds=seconds, fit=fit, **stats,
                       ess_s=stats["bulk"]/seconds, including_fit=stats["bulk"]/(seconds+fit))


if __name__ == "__main__":
    csv.field_size_limit(4 * 1024 * 1024)
    with open(sys.argv[1], newline="") as f:
        results = list(report(csv.DictReader(f, delimiter="\t"), sys.argv[2:] == ["followup"]))
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    for result in results:
        writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in result.items()})
