"""Native PyMC NUTS on the analytically reduced observation."""
import csv
import time
import sys

import numpy as np
import pymc as pm


def sample(case):
    start = time.perf_counter()
    with pm.Model():
        if case == "hierarchy":
            m = pm.Normal("m", 0, 1)
            x = pm.Normal("x", m, 0.35, shape=4)
            pm.Normal("reading", x.mean(), 0.7, observed=1.0)
        elif case.startswith("logistic"):
            i = np.arange(int(case[8:]))
            xs = (i % 17)*0.125 - 1
            ys = ((i*37) % 101 < 25+3*(i % 17)).astype(int)
            x = pm.Normal("x", 0, 1, shape=2)
            pm.Bernoulli("reading", logit_p=x[0]+x[1]*xs, observed=ys)
        elif case == "robust":
            x = pm.Normal("x", 0, 1, shape=1)
            pm.Cauchy("reading", x[0], 0.75, observed=[-0.4, 0, 0.4, 0.55, 0.65, 1.1, 9.0])
        else:
            x = pm.Normal("x", 0, 1, shape=8)
            pm.Normal("reading", (x*x).sum(), 2, observed=8.0)
        step = pm.NUTS(target_accept=0.85)
        build = time.perf_counter() - start
        start = time.perf_counter()
        trace = pm.sample(step=step, chains=4, cores=1, tune=300, draws=2000,
                          random_seed=1401, compute_convergence_checks=False,
                          return_inferencedata=False, progressbar=False)
        seconds = time.perf_counter() - start
    for i in range(4):
        x = trace.get_values("x", chains=i)
        if case == "hierarchy":
            x = np.column_stack((trace.get_values("m", chains=i), x))
        divergences = int(trace.get_sampler_stats("diverging", chains=i).sum())
        yield [case, "nuts", i, build, seconds/4, 0, ",".join(map(str, x.ravel())), divergences]


if __name__ == "__main__":
    print(pm.__version__)
    extended = sys.argv[1:] == ["extended"]
    cases = ["hierarchy", "shell"]
    if extended:
        cases.extend(["robust", "logistic32", "logistic512"])
    with open("target/cost/pymc.tsv" if extended else "target/geometry/pymc.tsv", "w") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow("model method seed build seconds calls draws divergences".split())
        for model in cases:
            writer.writerows(sample(model))
