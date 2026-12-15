"""Compare whole numerical chains. All diagnostics use decoded model coordinates."""
import csv
import itertools
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.integrate import quad_vec

from group_report import DIMS, evaluate, reference

SIZES = {**DIMS, "robust": 1, "logistic32": 2, "logistic512": 2}


def logistic_reference(n, resolution):
    # Group equal predictors only for quadrature, independent of all runners.
    i = np.arange(n)
    count = np.bincount(i % 17)
    positive = np.bincount(i % 17, weights=(i*37) % 101 < 25+3*(i % 17))
    x = np.linspace(-10, 10, resolution)
    a, b = x[:, None], x[None, :]
    score = -0.5*(a*a + b*b)
    for j in range(17):
        eta = a + b*(j/8-1)
        score += positive[j]*eta - count[j]*np.logaddexp(0, eta)
    w = np.exp(score - score.max())
    w /= w.sum()
    m = np.array([(w*a).sum(), (w*b).sum()])
    ab = (w*a*b).sum()
    return m, np.array([[(w*a*a).sum(), ab], [ab, (w*b*b).sum()]]) - np.outer(m, m)


@lru_cache(None)
def moments(case):
    if case in DIMS:
        return reference(case)
    if case == "robust":
        ys = np.array([-0.4, 0, 0.4, 0.55, 0.65, 1.1, 9.0])

        def integrand(x):
            lp = -0.5*x*x - np.log1p(((ys-x)/0.75)**2).sum()
            return np.exp(lp)*np.array([1, x, x*x])

        v, error = quad_vec(integrand, -np.inf, np.inf, epsrel=1e-11)
        if error > v[0]*1e-8:
            raise ValueError("Uncertain reference")
        m = v[1]/v[0]
        return np.array([m]), np.array([[v[2]/v[0]-m*m]])
    n = int(case[8:])
    result = logistic_reference(n, 601)
    for a, b in zip(result, logistic_reference(n, 401)):
        np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-10)
    return result


def expected(system):
    if system in ("gen-long", "plate-long"):
        method = "hmc" if system == "gen-long" else "plate"
        return [("robust", method + str(n)) for n in (6, 3)]
    if system == "dense":
        return [(m, "centered") for m in SIZES] + [("hierarchy", "noncentered")]
    if system == "plate":
        return [(m, "plate") for m in SIZES if m not in DIMS]
    return [(m, {"gen": "hmc", "pymc": "nuts"}[system]) for m in SIZES]


def report(system, rows):
    long = system.endswith("-long")
    burn, n = (800, 8000) if long else (300, 2000)
    foerster = system in ("plate", "dense", "plate-long")
    seeds = range(1501, 1505) if long else range(4) if system == "pymc" else range(1401, 1405)
    runs, builds = {}, {}
    for r in rows:
        case, method, seed = r["model"], r["method"], int(r["seed"])
        key = ((case, method), seed)
        if key in runs or (case, method) not in expected(system):
            raise ValueError("Unknown or duplicate run")
        seconds, setup = float(r["seconds"]), float(r["build"])
        if not (0 < seconds < np.inf and 0 < setup < np.inf and builds.setdefault(key[0], setup) == setup):
            raise ValueError("Invalid timings")
        x = np.array(r["draws"].split(","), dtype=float).reshape(n, SIZES[case])
        if not np.isfinite(x).all() or int(r.get("calls", 0)) != 0:
            raise ValueError("Invalid reduced chain")
        div = int(r["divergences"]) if system == "pymc" else 0
        accepted = int(r["accepted"]) if foerster else 0
        if not (0 <= div <= n and 0 <= accepted <= n + burn):
            raise ValueError("Bad diagnostic count")
        runs[key] = seconds, x, div, accepted
    if set(runs) != set(itertools.product(expected(system), seeds)):
        raise ValueError("Incomplete grid")
    for case, method in expected(system):
        times, draws, div, accepted = zip(*(runs[(case, method), seed] for seed in seeds))
        stats = evaluate(np.stack(draws), *moments(case))
        if sum(div):
            stats["status"] = "check"
        yield dict(model=case, system=system, method=method, setup=builds[case, method],
                   seconds=sum(times), **stats, ess_s=stats["bulk"]/sum(times),
                   acceptance=sum(accepted)/(4*(n+burn)) if foerster else "",
                   divergences=sum(div) if system == "pymc" else "")


if __name__ == "__main__":
    csv.field_size_limit(1024*1024)
    results = []
    for system in ("dense", "plate", "gen", "pymc", "plate-long", "gen-long"):
        with (Path(sys.argv[1])/f"{system}.tsv").open(newline="") as f:
            results.extend(report(system, csv.DictReader(f, delimiter="\t")))
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    for row in results:
        writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
