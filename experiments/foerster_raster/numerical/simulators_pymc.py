"""PyMC compound sampling with a compiled, deterministic simulator Op."""
import json
import math
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pymc as pm
import pytensor.tensor as pt
from numba import njit
from pytensor.compile.ops import wrap_py


@njit
def simulate(agents, switches, directions):
    forecast = np.empty(len(switches))
    x = 0.0
    state = np.zeros(8192 if agents else 0)
    for i, on in enumerate(switches):
        if agents:
            shift = (0.8 if directions[i] else -0.8) if on else 0.0
            after = np.empty_like(state)
            for j in range(len(state)):
                neighbors = state[j - 1] + state[(j + 1) % len(state)]
                utility = math.sin(7.17 * j) + shift + 0.4 * neighbors + 0.3 * state[j]
                after[j] = 1.0 if utility > 0 else -1.0
            state = after
            x = state.mean()
        else:
            u = 1.0 if on else -1.0
            for _ in range(2048):
                x += (u - x - 0.25 * math.tanh(x)) / 2048
        forecast[i] = x
    return forecast


def build(agents, y):
    # Keep the previous and proposed forecasts across bias logp evaluations.
    @lru_cache(maxsize=2)
    def cached(bits):
        z = np.array(bits, dtype=np.int64)
        return simulate(agents, z[:len(y)], z[len(y):])

    @wrap_py(itypes=[pt.lvector], otypes=[pt.dvector])
    def forecast(bits):
        return cached(tuple(bits)).copy()

    with pm.Model() as model:
        if agents:
            z = pm.Bernoulli("on", 0.45, shape=len(y))
            # Integrating out unused independent directions gives the dynamic law.
            u = pm.Bernoulli("direction", 0.5, shape=len(y))
            bits = pt.concatenate([z, u])
        else:
            path = [pm.Bernoulli("z0", 0.5)]
            for i in range(1, len(y)):
                path.append(pm.Bernoulli(f"z{i}", pt.switch(path[-1], 0.65, 0.35)))
            bits = z = pt.stack(path)
        pm.Deterministic("count", z.sum())
        bias = pm.Normal("bias")
        pm.Normal("y", forecast(pt.cast(bits, "int64")) + bias, 1.0, observed=y)
    return model, cached


def trial(model, cached, n, seed):
    workers = int(os.environ.get("SIM_CORES", "1"))
    with model:
        discrete = [v for v in model.free_RVs if v.name != "bias"]
        step = [pm.NUTS(vars=[model["bias"]]), pm.BinaryMetropolis(vars=discrete)]
        cached.cache_clear()
        start = time.perf_counter()
        trace = pm.sample(draws=n - n // 4, tune=n // 4, step=step, random_seed=seed,
                          chains=4, cores=workers, progressbar=False, compute_convergence_checks=False,
                          mp_ctx="fork" if workers > 1 else None)
        seconds = time.perf_counter() - start
    draws = np.stack([trace.posterior[k].values for k in ("count", "bias")], axis=-1)
    return dict(seconds=seconds, chains=draws.tolist(), workers=workers,
                calls=cached.cache_info().misses if workers == 1 else None,
                divergences=int(trace.sample_stats["diverging"].values.sum()))


def main(directory, n, reps):
    directory.mkdir(exist_ok=True, parents=True)
    for name, y in [("agents", [0.4, -0.1, 0.5, 0.2]), ("state", [-0.2, 0.3, 0.8, 0.5, -0.2, -0.5])]:
        model, cached = build(name == "agents", y)
        trial(model, cached, 200, 41)
        for seed in range(42, 42 + reps):
            row = trial(model, cached, n, seed)
            print(name, seed, row["seconds"], row["calls"], row["divergences"], flush=True)
            row.update(system="pymc", case=name, move="binary", seed=seed)
            (directory / f"pymc-{name}-binary-{seed}.json").write_text(json.dumps(row))


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
