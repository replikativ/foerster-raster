#!/usr/bin/env bash
# Use local checkouts without changing the bridge's published dependencies.
set -eu
bridge=$(cd "$(dirname "$0")/../../.." && pwd)
cd "${FOERSTER:-$bridge/../foerster}"
raster=${RASTER:-$bridge/../raster}
extra=""
if [[ ${1:-} == paths && ${4:-} == offers ]]; then extra=' "experiments"'; fi
deps="{:paths [\"src\" \"test\" \"$bridge/src\" \"$bridge/experiments\"$extra]
       :deps {org.replikativ/raster {:local/root \"$raster\"}}}"
ladder=experiments/comparison/ladder
opts=(-J-Xmx3g -J-XX:ActiveProcessorCount=4 -J-Xss8m -J--enable-native-access=ALL-UNNAMED
      -J--add-modules=jdk.incubator.vector -J-XX:ReservedCodeCacheSize=512m
      -Sdeps "$deps" -M:changepoint-bench)
if [[ ${1:-} == paths ]]; then
  shift
  if [[ ${3:-} == offers ]]; then
    exec clojure "${opts[@]}" -e "(require 'org.replikativ.foerster.choice-compiler) (org.replikativ.foerster.choice-compiler/install!)" -m foerster-raster.numerical.paths "$@"
  fi
  exec clojure "${opts[@]}" -m foerster-raster.numerical.paths "$@"
fi
if [[ ${1:-} == simulators ]]; then
  shift
  exec clojure "${opts[@]}" -m foerster-raster.numerical.simulators "$@"
fi
if [[ ${1:-} == dynamic ]]; then
  exec clojure "${opts[@]}" -m foerster-raster.numerical.dynamic
fi
if [[ ${1:-} == extract ]]; then
  exec clojure "${opts[@]}" -m foerster-raster.numerical.extract
fi
if [[ ${1:-} == mixed ]]; then
  shift
  exec clojure "${opts[@]}" -m foerster-raster.numerical.mixed "$@"
fi
if [[ ${1:-} == coverage || ${1:-} == scale ]]; then
  exec clojure "${opts[@]}" -i experiments/comparison/clj/generalization.clj -m foerster-raster.numerical.coverage "$1"
fi
if [[ ${1:-test} == test ]]; then
  exec clojure "${opts[@]}" -e "(require 'foerster-raster.numerical.plan-test)
    (let [s (clojure.test/run-tests 'foerster-raster.numerical.plan-test)]
      (shutdown-agents) (System/exit (if (clojure.test/successful? s) 0 1)))"
fi
exec clojure "${opts[@]}" -i "$ladder/foerster.clj" -i "$ladder/raster.clj" \
  -m foerster-raster.numerical.ladder "$1"
