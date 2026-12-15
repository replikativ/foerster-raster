"""Joint log density and reverse gradient on a deterministic two-state scan."""
import statistics
import timeit

import numpy as np
import pymc as pm
import pytensor as pt
import pytensor.tensor as tt


def bench(n):
    u = np.sin(0.05 * np.arange(n))
    y = np.cos(0.02 * np.arange(n))
    with pm.Model() as model:
        a = pm.Normal("a", np.float64(0), np.float64(1))
        b = pm.Normal("b", np.float64(0), np.float64(1))
        p, _ = pt.scan(
            lambda item, pos, vel, a, b: (a * pos + vel, b * vel + item),
            sequences=tt.as_tensor_variable(u),
            outputs_info=[np.float64(0), np.float64(0.5)],
            non_sequences=[a, b],
            return_updates=False,
        )
        pm.Normal("measurement", p, np.float64(0.5), observed=y)
        logp = model.logp()
        inputs = model.value_vars
        f = pt.function(inputs, [logp, *pt.grad(logp, inputs)])

    def evaluate():
        return f(0.78, 0.55)

    result = evaluate()
    for _ in range(5):
        evaluate()
    times = timeit.repeat(evaluate, number=5, repeat=15)
    label = "pymc-numba" if pt.config.mode == "NUMBA" else "pymc"
    print(label, n, statistics.median(times) * 2e5, *result, sep=",", flush=True)


if __name__ == "__main__":
    for size in (32, 512, 4096):
        bench(size)
