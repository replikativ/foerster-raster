import json
import statistics
import timeit
import numpy as np
import pytensor.tensor as pt
from pymc_audit import build, value_point, VALUE_VARIABLES

f = json.load(open("examples/kettle_and_pine/data/staggered.json"))
assert len(f["training"]["y"]) == 130
for n in [130, 100, 1000, 10000, 100000]:
    data = f["training"].copy()
    for k in ["x", "controls", "y"]:
        data[k] = (data[k] * ((n + 129) // 130))[:n]
    data["time-index"] = list(range(n))
    m = build(dict(f, training=data))[0].model
    score = m.logp()
    lookup = {v.name: v for v in m.value_vars}
    vs = [lookup[k] for k, _ in VALUE_VARIABLES]
    vg = m.compile_fn([score, *pt.grad(score, vs)], inputs=vs)
    pts = [value_point(q) for q in f["unconstrained-points"]]

    def run():
        return vg(pts[0])

    out = []
    for p in pts:
        s, *g = vg(p)
        out.append([float(s), np.concatenate([np.ravel(v) for v in g]).tolist()])
    iters = max(1, 2500 // n)
    for _ in range(10):
        run()
    print(
        "ROW",
        json.dumps(
            dict(
                n=n,
                measure=[
                    statistics.median(timeit.repeat(run, number=iters, repeat=9))
                    * 1e6
                    / iters
                ],
                results=out,
            )
        ),
        flush=True,
    )
