"""Inspect sampled allocation weight within compiled Raster kernels."""
import json
import sys
from collections import Counter

weights = Counter()
for event in json.load(sys.stdin)["recording"]["events"]:
    e = event["values"]
    if not e["stackTrace"] or e["eventThread"]["javaName"] != "main":
        continue
    types = [frame["method"]["type"]["name"] for frame in e["stackTrace"]["frames"]]
    if any(t.startswith("raster/compiled/") for t in types):
        acc = any(t.startswith("raster/ad/reverse$grad_acc") for t in types)
        dispatch = any(t.startswith("raster/compiler/core/dispatch") for t in types)
        weights[acc, dispatch] += e["weight"]

if not weights:
    raise ValueError("No sampled compiled kernels")
for (acc, dispatch), n in weights.most_common():
    print(f"grad-acc={acc} dispatch={dispatch} {n} bytes ({n / weights.total():.1%})")
