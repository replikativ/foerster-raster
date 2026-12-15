import numpy as np
import json
import statistics
import timeit
from pymc_runner import build, pm
from pymc.blocking import DictToArrayBijection

models = {
    r["name"]: r["args"]
    for r in json.load(open("target/ordered-inputs.json"))
    if r["level"] == ("large" if r["name"] == "golf" else "small")
}
models["linear"] = [[-2.0, -0.5, 0.0, 1.0, 3.0], [0.3, -0.1, 0.2, 0.7, 0.1]]
for name in ["golf", "linear", "decay"]:
    for n in [100, 608, 1000, 10000, 100000]:
        args = [np.resize(x, n) for x in models[name]]
        if name == "linear":
            with pm.Model() as m:
                a = pm.Normal("a")
                b = pm.Normal("b")
                pm.Normal("y", mu=a + b * args[0], sigma=1.0, observed=args[1])
        else:
            m = build(name, args)
        x = np.array([0.2] if name == "decay" else [0.2, -0.1])
        with m:
            step = pm.HamiltonianMC(
                step_rand=None, adapt_step_size=False, scaling=np.ones(len(x)), rng=42
            )
            mp = DictToArrayBijection.map(m.initial_point()).point_map_info

            def f():
                return step.integrator._logp_dlogp_func(x, mp)

            for _ in range(15):
                f()
            reps = max(1, 50000 // n)
            us = statistics.median(timeit.repeat(f, number=reps, repeat=45)) * 1e6 / reps
            score, g = f()
            print(
                "ROW",
                json.dumps(
                    dict(
                        name=name,
                        variant="pymc",
                        n=n,
                        score=float(score),
                        grad=g.tolist(),
                        measure=[us],
                    )
                ),
                flush=True,
            )
