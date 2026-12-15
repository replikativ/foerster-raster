"""Matched fixed-trajectory HMC smoke comparison. Run from the Foerster checkout."""

import json
import sys
from time import perf_counter

import arviz as az
import numpy as np


def benchmark(marginal):
    import pymc as pm
    import pytensor.tensor as pt

    y = np.array([(i % 7 - 3) * 0.25 + 0.5 for i in range(64)])
    n = len(y)
    eps = 0.20 if marginal else 0.10
    with pm.Model() as model:
        mu = pm.Normal("mu", 0, 10)
        if marginal:
            # Covariance I + 11'. Center to avoid subtracting two large sums.
            lp = -0.5 * (n * np.log(2 * np.pi) + np.log1p(n)
                         + np.sum((y - y.mean()) ** 2) + n / (1 + n) * (mu - y.mean()) ** 2)
            pm.Potential("y", lp)
        else:
            x = pm.Normal("x", mu, 1)
            pm.Normal("y", x, 1, observed=y)
        point = model.initial_point()
        variables = model.value_vars
        score = model.logp()
        vg = model.compile_fn([score, *pt.grad(score, variables)], inputs=variables)
        print("PyMC", pm.__version__, marginal, vg(point), flush=True)
        for _ in range(1000):
            vg(point)
        t = perf_counter()
        for _ in range(20000):
            vg(point)
        print("us/eval", (perf_counter()-t)*50, flush=True)
        step = pm.HamiltonianMC(step_scale=eps*len(point)**0.25, path_length=8.01*eps,
                                step_rand=None, adapt_step_size=False,
                                scaling=np.ones(len(point)), rng=77)
        step.stop_tuning()

        def chain(seed, count):
            step.set_rng(np.random.default_rng(seed))
            p = model.initial_point()
            result = []
            for i in range(count):
                p, stats = step.step(p)
                assert stats[0]["n_steps"] == 8
                if i >= 200:
                    result.append(float(p["mu"]))
            return result

        chain(76, 300)
        t = perf_counter()
        draws = [chain(seed, 1200) for seed in (77, 78)]
        return [perf_counter()-t, draws]


def report(name, record):
    seconds, draws = record
    draws = np.array(draws)
    print(name, draws.shape, "seconds", seconds, "mean", draws.mean(),
          "sd", draws.std(), "rhat", az.rhat(draws), "bulk ess/s", az.ess(draws)/seconds)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for marginal in [False, True]:
            result = benchmark(marginal)
            report("PyMC", result)
            with open(f"target/pymc-{int(marginal)}.json", "w") as f:
                json.dump(result, f)
    else:
        for path in sys.argv[1:]:
            with open(path) as f:
                report(path, json.load(f))
