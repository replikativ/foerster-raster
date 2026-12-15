"""Evaluate frozen choices on fresh chains. Never used for selecting a kernel."""

import csv
import itertools
import sys

import arviz as az
import numpy as np
from scipy.integrate import quad_vec

CASES = {
    "weak": (0, 1, 1, 0.5, 3),
    "ridge": (0, 1, 1, 0.5, 0.35),
    "shift": (0, 1, 0.2, 2, 0.7),
    "curved": (0.8, 0, 1, 0.5, 0.45),
    "wells": (1, 0, 0.15, 1, 0.35),
}
METHODS = ["long", "mh", "short", "small"]
SEEDS = range(801, 805)


def reference(case):
    # Independent local N(0, 1/2) terms. Integrate z analytically conditional
    # on x, then integrate x, including the mass in the positive half-line.
    a, b, c, y, sd = CASES[case]
    variance = sd**2 + c**2 / 2

    def moments(x):
        residue = y - a * x**2 - b * x
        w = np.exp(-x**2 - 0.5 * residue**2 / variance)
        m = c * residue / (2 * variance)
        v = sd**2 / (2 * variance)
        return w * np.array([1, x, m, x*x, v + m*m, x*m, float(x > 0)])

    integrals, err = quad_vec(moments, -np.inf, np.inf, points=[0], epsrel=1e-11)
    if err > 1e-8 * integrals[0] or not np.isfinite(integrals).all():
        raise ValueError("Uncertain reference")
    return integrals[1:] / integrals[0]


def read_runs(rows):
    runs = {}
    for row in rows:
        key = row["model"], row["method"], int(row["seed"])
        if key in runs or row["selected"] not in ("true", "false"):
            raise ValueError(f"Duplicate run or invalid decision {key}")
        times = [float(row[k]) for k in ("pilot_score", "pilot_seconds", "seconds")]
        if min(times) < 0 or min(times[1:]) <= 0 or not np.isfinite(times).all():
            raise ValueError(f"Invalid timings {key}")
        values = np.array([row[k].split(",") for k in ("x", "z")], dtype=float)
        if int(row["calls"]) != 2401 or values.shape != (2, 1000) or not np.isfinite(values).all():
            raise ValueError(f"Invalid draws or work count {key}")
        runs[key] = (*times, row["selected"] == "true", values)
    if set(runs) != set(itertools.product(CASES, METHODS, SEEDS)):
        raise ValueError("Unexpected or incomplete experiment grid")
    return runs


def diagnostics(x, z, ref, seconds):
    series = [x, z, x*x, z*z, x*z, (x > 0).astype(float)]
    errors = []
    for draws, expected in zip(series, ref):
        se = np.asarray(az.mcse(draws)).item()
        errors.append(abs(draws.mean() - expected) / se if se > 0 else np.inf)
    monitored = [x, z, (x - ref[0])**2, (z - ref[1])**2]
    bulk = min(float(az.ess(v)) for v in monitored)
    tail = min(float(az.ess(v, method="tail")) for v in [x, z])
    rhat = max(float(az.rhat(v)) for v in monitored)
    ok = (np.isfinite([bulk, tail, rhat, *errors]).all() and
          min(bulk, tail) >= 400 and rhat < 1.01 and max(errors) <= 4)
    return dict(mean_x=x.mean(), ref_x=ref[0], mean_z=z.mean(), ref_z=ref[1],
                positive_x=series[-1].mean(), ref_positive=ref[-1],
                max_mcse_error=max(errors), rhat=rhat, bulk=bulk, tail=tail,
                ess_s=bulk/seconds, status="ok" if ok else "check")


def summarize(runs):
    for case in CASES:
        ref = reference(case)
        cells = []
        for method in METHODS:
            records = [runs[case, method, seed] for seed in SEEDS]
            if len({(score, cost, chosen) for score, cost, _, chosen, _ in records}) != 1:
                raise ValueError("Selection changed between chains")
            score, pilot, _, selected, _ = records[0]
            seconds = sum(r[2] for r in records)
            x, z = np.stack([r[-1] for r in records], axis=1)
            cells.append(dict(model=case, method=method, selected=selected,
                              pilot_score=score, pilot_seconds=pilot, seconds=seconds,
                              **diagnostics(x, z, ref, seconds)))
        winners = [r for r in cells if r["selected"]]
        if (len(winners) != 1 or winners[0]["pilot_score"] <= 0 or
                winners[0] != max(cells, key=lambda r: r["pilot_score"])):
            raise ValueError("Invalid frozen choice")
        overhead = sum(r["pilot_seconds"] for r in cells)
        for r in cells:
            r["pilot_total"] = overhead
            r["including_pilots"] = r["bulk"] / (r["seconds"] + overhead) if r["selected"] else ""
            yield r


def followup(rows, choices=None, seeds=range(901, 905)):
    if choices is None:
        choices = {"ridge": "small", "curved": "small"}
    data = {}
    for row in rows:
        key = row["model"], int(row["seed"])
        calls = 4501 if row["method"] == "joint" else 9001
        if key in data or row["method"] != choices.get(key[0]) or int(row["calls"]) != calls:
            raise ValueError("Invalid follow-up run")
        draws = np.array([row[k].split(",") for k in ("x", "z")], dtype=float)
        t = float(row["seconds"])
        if draws.shape != (2, 4000) or not np.isfinite(draws).all() or not 0 < t < np.inf:
            raise ValueError("Invalid follow-up draws or time")
        data[key] = t, draws
    cases = list(choices)
    if set(data) != set(itertools.product(cases, seeds)):
        raise ValueError("Missing or unexpected follow-up runs")
    for case in cases:
        runs = [data[case, i] for i in seeds]
        x, z = np.stack([r[1] for r in runs], axis=1)
        seconds = sum(t for t, _ in runs)
        yield dict(model=case, method=choices[case], seconds=seconds,
                   **diagnostics(x, z, reference(case), seconds))


if __name__ == "__main__":
    with open(sys.argv[1], newline="") as f:
        rows = csv.DictReader(f, delimiter="\t")
        results = list(followup(rows) if sys.argv[2:] == ["followup"] else summarize(read_runs(rows)))
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    for result in results:
        writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in result.items()})
