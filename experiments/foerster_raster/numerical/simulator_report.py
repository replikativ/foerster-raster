"""Common split R-hat, bulk ESS and mean MCSE for all three samplers."""
import json
import math
import sys
from itertools import product
from pathlib import Path

import arviz_stats as az
import numpy as np


def reference(name):
    agents = name == "agents"
    obs = np.array([0.4, -0.1, 0.5, 0.2] if agents else [-0.2, 0.3, 0.8, 0.5, -0.2, -0.5])
    n = len(obs)
    inv = np.linalg.inv(np.eye(n) + np.ones((n, n)))
    stats = []
    pref = np.sin(7.17 * np.arange(8192))
    for seq in product([0, 1, -1] if agents else [0, 1], repeat=n):
        state = np.zeros_like(pref) if agents else 0.0
        prob = 1.0
        ys = []
        for i, u in enumerate(seq):
            if agents:
                prob *= 0.225 if u else 0.55
                neighbors = np.roll(state, -1) + np.roll(state, 1)
                state = np.where(pref + 0.8 * u + 0.4 * neighbors + 0.3 * state > 0, 1.0, -1.0)
                ys.append(state.mean())
            else:
                prob *= 0.5 if not i else (0.65 if u == seq[i-1] else 0.35)
                for _ in range(2048):
                    state += ((2*u - 1) - state - 0.25 * np.tanh(state)) / 2048
                ys.append(state)
        r = obs - ys
        stats.append([prob * np.exp(-0.5 * r @ inv @ r), np.count_nonzero(seq), sum(inv @ r)])
    data = np.array(stats)
    return np.average(data[:, 1:], axis=0, weights=data[:, 0])


def summarize(row, truth, n):
    draws = np.asarray(row.pop("chains"), dtype=float)
    seconds = row["seconds"]
    if (draws.shape != (4, n - n // 4, 2) or not np.isfinite(draws).all()
            or not math.isfinite(seconds) or seconds <= 0):
        raise ValueError("Expected four finite chains of count and bias, and a positive time")
    counts = draws[:, :, 0]
    if (np.any(counts != counts.round()) or counts.min() < 0
            or counts.max() > (4 if row["case"] == "agents" else 6)):
        raise ValueError("Invalid active count")
    for i, key in enumerate(["count", "bias"]):
        values = draws[:, :, i]
        err = float(az.mcse(values))
        ess, rhat = float(az.ess(values)), float(az.rhat(values))
        if not all(math.isfinite(v) and v > 0 for v in (err, ess, rhat)):
            raise ValueError("Invalid chain diagnostics")
        row[key] = dict(mean=values.mean(), ess=ess, rhat=rhat, mcse=err,
                        error_in_mcse=abs(values.mean()-truth[i])/err)
    return row


def report(directory, n, reps):
    if n < 8 or reps < 1:
        raise ValueError("Expected at least eight iterations and one paired run")
    for case in ["agents", "state"]:
        truth = reference(case)
        for system, move in [("foerster", "anchored"), ("foerster", "joint"),
                             ("gen", "prior"), ("gen", "gibbs"), ("pymc", "binary")]:
            rows = []
            for seed in range(42, 42 + reps):
                path = directory / f"{system}-{case}-{move}-{seed}.json"
                row = json.loads(path.read_text())
                if (row["system"], row["case"], row["move"], row["seed"]) != (system, case, move, seed):
                    raise ValueError(f"Mismatched metadata in {path}")
                if system != "foerster" and row["workers"] != 4:
                    raise ValueError(f"Expected four workers in {path}")
                rows.append(summarize(row, truth, n))
            checks = [r[k] for r in rows for k in ("count", "bias")]
            seconds = sum(r["seconds"] for r in rows)
            worst = max(c["rhat"] for c in checks)
            error = max(c["error_in_mcse"] for c in checks)
            yield dict(case=case, system=system, move=move, seconds=seconds/reps,
                       min_bulk_per_s=sum(min(r["count"]["ess"], r["bias"]["ess"]) for r in rows)/seconds,
                       max_rhat=worst, max_error_in_mcse=error, reference=truth.tolist(),
                       warning=bool(worst >= 1.01 or error > 5 or any(r.get("divergences") for r in rows)),
                       runs=rows)


if __name__ == "__main__":
    print(json.dumps(list(report(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))),
                     indent=2, allow_nan=False))
