"""Validate both runs before comparing ESS for the model return value."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import arviz as az
import numpy as np

LEVELS = ["small", "medium", "large"]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(path, cfg, digest, system):
    groups = {}
    profiles = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        key = r["name"], r["level"]
        require(r["fixture_sha256"] == digest, "Fixture mismatch")
        if "bytes_per_transition" in r:
            require(system == "p" and key not in profiles, "Unexpected profile")
            require(0 < r["bytes_per_transition"] < np.inf, "Invalid allocation profile")
            profiles[key] = r["bytes_per_transition"]
            continue
        require(
            [r["eps"], r["steps"]] == cfg["models"][key[0]][LEVELS.index(key[1])],
            f"Integrator mismatch {key}",
        )
        budget = cfg | cfg.get("extended", {}).get("-".join(key), {})
        require(0 <= r["accepted"] <= budget["burn"] + budget["draws"], "Invalid count")
        require(all(0 < r[k] < np.inf for k in ("seconds", "build", "warm")), "Invalid time")
        require(np.isfinite(r["score"]) and np.isfinite(r["grad"]).all(), "Invalid target")
        if system == "f":
            require(0 < r["bytes"] < np.inf, "Missing JVM allocation")
        else:
            require(
                0 <= r["divergences"] <= budget["burn"] + budget["draws"], "Bad divergence count"
            )
        groups.setdefault(key, []).append(r)
    required = {(m, level) for m in cfg["models"] for level in LEVELS}
    require(
        set(groups) == required and (not profiles or set(profiles) == required),
        "Missing or unexpected fixtures",
    )
    for key, rows in groups.items():
        for field in ("build", "warm", "grad", "score"):
            require(all(r[field] == rows[0][field] for r in rows), "Inconsistent target or build")
        require([r["seed"] for r in rows] == cfg["seeds"], f"Missing chains {key}")
    return groups, profiles


def summarize(rows, case, cfg, profile):
    x = np.array([r["draws"] for r in rows])
    require(x.shape == (len(cfg["seeds"]), cfg["draws"]) and np.isfinite(x).all(), "Invalid chain")
    mean, sd = case["reference"]
    bulk = float(az.ess(x, method="bulk"))
    tail = float(az.ess(x, method="tail"))
    rhat = float(az.rhat(x, method="rank"))
    seconds = sum(r["seconds"] for r in rows)
    transitions = len(rows) * (cfg["burn"] + cfg["draws"])
    div = sum(r.get("divergences", 0) for r in rows)
    flags = []
    if not (abs(x.mean() - mean) <= 0.25 * sd and abs(x.std() / sd - 1) <= 0.25):
        flags.append("moments")
    if not (rhat <= 1.01 and bulk >= 400 and tail >= 400 and np.isfinite([bulk, tail]).all()):
        flags.append("mixing")
    if div:
        flags.append("divergent")
    if "bytes" in rows[0]:
        profile = sum(r["bytes"] for r in rows) / transitions
    total = seconds + rows[0]["build"] + rows[0]["warm"]
    return {
        "total_s": total,
        "total_ess_s": bulk / total,
        "status": "+".join(flags) or "ok",
        "mean": x.mean(),
        "sd": x.std(),
        "rhat": rhat,
        "bulk": bulk,
        "tail": tail,
        "accept": sum(r["accepted"] for r in rows) / transitions,
        "build": rows[0]["build"],
        "warm": rows[0]["warm"],
        "seconds": seconds,
        "transitions_s": transitions / seconds,
        "ess_s": bulk / seconds,
        "bytes_transition": profile,
        "divergences": div if "divergences" in rows[0] else "",
    }


def report(src, foerster, pymc, config=None):
    data = Path(src).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    cfg = json.loads(
        (Path(config) if config else Path(__file__).with_name("ladder_hmc.json")).read_text()
    )
    f, _ = load(foerster, cfg, digest, "f")
    p, profiles = load(pymc, cfg, digest, "p")
    cases = json.loads(data)
    fixtures = {(r["name"], r["level"]): r for r in cases}
    require(len(fixtures) == len(cases), "Duplicate fixtures")
    for key in f:
        case = fixtures[key]
        left, right = f[key][0], p[key][0]
        require(len(left["grad"]) == len(right["grad"]) == case["latents"], "Dimension")
        np.testing.assert_allclose(left["grad"], right["grad"], rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(left["score"], right["score"], rtol=1e-7, atol=1e-6)
        budget = cfg | cfg.get("extended", {}).get("-".join(key), {})
        a = summarize(f[key], case, budget, None)
        b = summarize(p[key], case, budget, profiles.get(key))
        valid = a["status"] == b["status"] == "ok"
        row = {
            "name": key[0],
            "level": key[1],
            "draws": budget["draws"],
            "burn": budget["burn"],
            "steps": left["steps"],
            "eps": left["eps"],
            "total_ratio": a["total_ess_s"] / b["total_ess_s"] if valid else "",
            "ratio": a["ess_s"] / b["ess_s"] if valid else "",
        }
        for prefix, metrics in [("f", a), ("p", b)]:
            row.update({prefix + "_" + k: v for k, v in metrics.items()})
        yield {k: format(v, ".7g") if isinstance(v, float) else v for k, v in row.items()}


if __name__ == "__main__":
    rows = list(report(*sys.argv[1:]))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
