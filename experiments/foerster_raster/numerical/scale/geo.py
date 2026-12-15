"""Unconstrained PyMC counterpart to the 8-panel Marketing probe."""

import json
import statistics
import timeit
import numpy as np
import pymc as pm
import pytensor.tensor as pt

for n in [1040, 10000, 100000]:
    t = n // 8
    j = 3 * np.arange(8)[:, None] + np.arange(t)
    x = np.stack([(j % 7) / 10.0, (j % 11) / 30.0], axis=-1)
    lag = np.stack([np.pad(x[:, : t - k], ((0, 0), (k, 0), (0, 0))) for k in range(4)])
    with pm.Model() as m:
        a = pm.Beta("alpha", 2.0, 2.0, shape=2)
        lam = pm.Gamma("lam", 3.0, 1.0, shape=2)
        mu = pm.Normal("mu", np.log(0.5), 0.7, shape=2)
        tau = pm.HalfNormal("tau", 0.5, shape=2)
        z = pm.Normal("z", shape=(8, 2))
        base = pm.Normal("base", shape=8)
        sigma = pm.HalfNormal("sigma", 0.5, shape=8)
        c = pm.Normal("control")
        weights = a ** np.arange(4)[:, None]
        spend = pt.sum(lag * weights[:, None, None, :], axis=0) / weights.sum(axis=0)
        media = pt.sum(
            pt.exp(mu + tau * z)[:, None, :] * pt.tanh(0.5 * lam * spend), axis=-1
        )
        mean = base[:, None] + media + c * ((j % 5) / 10.0)
        pm.Normal("y", mean, sigma[:, None], observed=(0.5 + (j % 13) / 20.0) / 2.0)
        score = m.logp()
        vg = m.compile_fn([score, *pt.grad(score, m.value_vars)], inputs=m.value_vars)
    pts = [
        dict(
            alpha_logodds__=np.array([0.35, 0.65]),
            lam_log__=np.array([2.0, 1.3]),
            mu=np.array([-0.6, -0.9]),
            tau_log__=np.array([0.25, 0.35]),
            z=offset + (np.arange(16).reshape(8, 2) - 8) / 10.0,
            base=np.full(8, 0.5),
            sigma_log__=np.full(8, 0.15),
            control=0.15,
        )
        for offset in (0.0, 0.3)
    ]
    out = []
    for p in pts:
        s, *g = vg(p)
        out.append([float(s), np.concatenate([np.ravel(v) for v in g]).tolist()])
    for _ in range(10):
        vg(pts[0])
    us = (
        statistics.median(timeit.repeat(lambda: vg(pts[0]), number=3, repeat=9))
        * 1e6
        / 3
    )
    print("ROW", json.dumps(dict(n=n, measure=[us], results=out)), flush=True)
