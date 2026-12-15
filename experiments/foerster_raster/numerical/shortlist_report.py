"""Audit both pilot stages and evaluate independent retained chains."""

import csv
import itertools
import sys

import numpy as np

from warmup_report import CASES, METHODS, diagnostics, reference, followup

ARMS = METHODS + ["joint"]
SEEDS = range(1001, 1005)


def report(rows):
    runs = {}
    decisions = {}
    for r in rows:
        case, method = r["model"], r["method"]
        key = case, method, int(r["seed"])
        if key in runs or r["selected"] not in ("true", "false"):
            raise ValueError("Repeated run or invalid decision")
        chosen = r["selected"] == "true"
        cost, elapsed, score = (float(r[k]) for k in ["cost", "seconds", "screen"])
        confirm = float(r["confirm"]) if r["confirm"] else None
        decision = chosen, score, confirm, cost
        if decisions.setdefault((case, method), decision) != decision:
            raise ValueError("Inconsistent decisions")
        if not (0 < cost < np.inf and 0 < elapsed < np.inf and 0 <= score < np.inf
                and (confirm is None or 0 <= confirm < np.inf)):
            raise ValueError("Invalid timing or score")
        values = np.array([r[k].split(",") for k in ("x", "z")], dtype=float)
        expected = 1201 if method == "joint" else 2401
        if int(r["calls"]) != expected or values.shape != (2, 1000) or not np.isfinite(values).all():
            raise ValueError("Invalid draws or replay count")
        runs[key] = elapsed, values
    if set(runs) != set(itertools.product(CASES, ARMS, SEEDS)):
        raise ValueError("Incomplete or unexpected runs")

    for case in CASES:
        d = {m: decisions[case, m] for m in ARMS}
        top = sorted((m for m in ARMS if d[m][1] > 0), key=lambda m: -d[m][1])[:2]
        if (not top or set(top) != {m for m in ARMS if d[m][2] is not None}
                or len({r[3] for r in d.values()}) != 1):
            raise ValueError("Invalid shortlist or cost")
        winner = max(top, key=lambda m: d[m][2])
        if d[winner][2] <= 0 or [m for m in ARMS if d[m][0]] != [winner]:
            raise ValueError("Invalid frozen choice")
        ref = reference(case)
        for m in ARMS:
            selected, screen, confirm, cost = d[m]
            chains = [runs[case, m, seed] for seed in SEEDS]
            seconds = sum(t for t, _ in chains)
            x, z = np.stack([v for _, v in chains], axis=1)
            stats = diagnostics(x, z, ref, seconds)
            yield dict(model=case, method=m, selected=selected, screen=screen, confirm=confirm,
                       pilot_total=cost, seconds=seconds, **stats,
                       including_pilots=stats["bulk"]/(cost + seconds) if selected else "")


if __name__ == "__main__":
    with open(sys.argv[1], newline="") as f:
        rows = csv.DictReader(f, delimiter="\t")
        choices = {"ridge": "joint", "curved": "joint", "wells": "mh"}
        results = list(followup(rows, choices, range(1101, 1105)) if sys.argv[2:] == ["followup"]
                       else report(rows))
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    for result in results:
        writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in result.items()})
