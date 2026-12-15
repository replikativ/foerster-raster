"""Run from Foerster with PYTHONPATH=experiments/comparison/ladder."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pymc as pm
from pymc.blocking import DictToArrayBijection
from pymc_runner import build


def run(row, cfg, profile):
    name, level = row["name"], row["level"]
    cfg = cfg | cfg.get("extended", {}).get(name + "-" + level, {})
    eps, steps = cfg["models"][name][["small", "medium", "large"].index(level)]
    start = perf_counter()
    model = build(name, row["args"])
    point = {k: np.zeros_like(v) for k, v in model.initial_point().items()}
    q = DictToArrayBijection.map(point)
    dim = q.data.size
    with model:
        step = pm.HamiltonianMC(
            step_scale=eps * dim**0.25,
            path_length=eps * (steps + 0.01),
            step_rand=None,
            adapt_step_size=False,
            scaling=np.ones(dim),
            rng=42,
        )
    step.stop_tuning()
    score, grad = step.integrator._logp_dlogp_func(q.data, q.point_map_info)
    score, grad = float(score), grad.tolist()
    build_s = perf_counter() - start
    key = {"radon": "floor", "golf": "a", "tracking": "path", "volatility": "path"}.get(
        name, "log_rate"
    )

    def chain(seed, burn, draws):
        step.set_rng(np.random.default_rng(seed))
        p = {k: v.copy() for k, v in point.items()}
        accepted = divergences = 0
        values = []
        for i in range(burn + draws):
            p, (stats,) = step.step(p)
            if stats["n_steps"] != steps or abs(stats["step_size"] - eps) > 1e-10:
                raise ValueError("Integrator mismatch")
            accepted += int(stats["accepted"])
            divergences += int(stats["diverging"])
            if i >= burn:
                values.append(float(p[key][-1] if key == "path" else p[key]))
        return {"accepted": accepted, "divergences": divergences, "draws": values}

    t = perf_counter()
    chain(42, 0, 150)
    warm = perf_counter() - t
    for seed in cfg["seeds"]:
        t = perf_counter()
        result = chain(seed, cfg["burn"], cfg["draws"])
        seconds = perf_counter() - t
        print(name, level, seed, seconds, result["accepted"], flush=True)
        yield dict(
            result,
            name=name,
            level=level,
            seed=seed,
            seconds=seconds,
            eps=eps,
            steps=steps,
            score=score,
            grad=grad,
            build=build_s,
            warm=warm,
            version=pm.__version__,
        )
    if profile:
        import memray

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "alloc.bin"
            with memray.Tracker(path, trace_python_allocators=True):
                chain(42, 0, 50)
            n = sum(rec.size for rec in memray.FileReader(path).get_allocation_records())
            yield {"name": name, "level": level, "bytes_per_transition": n / 50}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_suffix(".json"))
    opts = parser.parse_intermixed_args()
    names = set(opts.cases)
    data = opts.src.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    cfg = json.loads(opts.config.read_text())
    with open(opts.dst, "w") as out:
        for case in json.loads(data):
            if case["name"] in cfg["models"] and (
                not names or (case["name"] + "-" + case["level"]) in names
            ):
                for row in run(case, cfg, opts.profile):
                    row.update(fixture_sha256=digest)
                    print(json.dumps(row, allow_nan=False), file=out, flush=True)
