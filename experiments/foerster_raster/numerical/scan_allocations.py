"""Summarize a warm scan_bench recording after jfr print --json."""
import collections
import json
import sys

weights = collections.Counter()
sites = collections.Counter()
first = True
for event in json.load(sys.stdin)["recording"]["events"]:
    v = event["values"]
    if event["type"] != "jdk.ObjectAllocationSample" or v["eventThread"]["javaName"] != "main":
        continue
    # The first allocation weight may include all the compilation before recording.
    if first:
        first = False
        continue
    weights[v["objectClass"]["name"]] += v["weight"]
    frames = (v["stackTrace"] or {}).get("frames", [])
    sites[tuple(f["method"]["type"]["name"] + "." + f["method"]["name"]
                for f in frames[:4])] += v["weight"]

total = sum(weights.values())
if not total:
    raise SystemExit("No main-thread allocation samples")
for table in [weights, sites]:
    for key, weight in table.most_common(10):
        print(f"{weight / total:6.1%}", key)
