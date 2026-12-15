#!/usr/bin/env bash
# Run against local development checkouts, leaving published deps untouched.
set -eu
bridge=$(cd "$(dirname "$0")/../../.." && pwd)
cd "${FOERSTER:-$bridge/../foerster-compiler-review}"
raster=${RASTER:-$bridge/../raster}
extra=""
if [[ -n "${PARTIAL_CPS:-}" ]]; then
  extra="org.replikativ/partial-cps {:local/root \"$PARTIAL_CPS\"}"
fi
deps="{:paths [\"src\" \"$bridge/experiments\"]
       :deps {$extra org.replikativ/raster {:local/root \"$raster\"}}}"
opts=(-J-Xmx3g -J-XX:ActiveProcessorCount=4 -J-Xss8m -J--enable-native-access=ALL-UNNAMED
      -J--add-modules=jdk.incubator.vector -J-XX:ReservedCodeCacheSize=512m
      -Sdeps "$deps" -M:ordered-ir)
if [[ $# == 0 ]]; then
  set -- -e "(require 'foerster-raster.numerical.ordered-test)
    (let [s (clojure.test/run-tests 'foerster-raster.numerical.ordered-test)]
      (shutdown-agents) (System/exit (if (clojure.test/successful? s) 0 1)))"
fi
exec clojure "${opts[@]}" "$@"
