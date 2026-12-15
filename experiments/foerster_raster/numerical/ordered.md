# Raster AD for Foerster ordered scores

This JVM experiment consumes Foerster's NumericRegion. Use JDK 25, the
Foerster checkout with the ordered IR experiment, and a local Raster
checkout. Run from the foerster-raster root.

```sh
FOERSTER=../foerster-compiler-review RASTER=../raster \
  bash experiments/foerster_raster/numerical/ordered.sh
```

The script also accepts Clojure main arguments. Pass `-r` for a REPL.

```clojure
(require '[foerster-raster.numerical.ordered :as raster]
         '[foerster-raster.numerical.ordered-test :as examples]
         '[org.replikativ.foerster.ordered.anf :as anf]
         '[org.replikativ.foerster.ordered.score :as score]
         '[org.replikativ.foerster.ordered.numeric :as numeric])

(def plan (score/lower (anf/prepare examples/hierarchical) :x))
(defn region [ys scales] (numeric/specialize plan [ys scales]))
(def executable (raster/prepare (region [0.3 -0.5] [1.0 2.0])))
(:addresses executable)  ; [:mu]
(let [[value grad] ((:value+grad executable) (double-array [0.1]))]
  [value (vec grad)])    ; approximately [-6.22250743 [0.02122222]]
(def rebound ((:bind executable) (region [] [])))
((:value+grad rebound) (double-array [0.1])) ; only the retained prior remains
```

The adapter emits a named Raster deftm for a verified, closed scalar
expression in an ordered loop. It requires compiled reverse AD. The helper
in kernel.clj is shared with the earlier provider. No model source,
addresses or user symbols are spliced into generated code. The generated
function still goes through Raster's source frontend in a temporary
namespace. Direct entry to Raster's internal IR remains future work.

Rebinding accepts the same expression, coordinate count and column count.
It preserves the original executable. Read the address order from the new
binding. Each call takes one double array in natural coordinates and returns
the value and its derivative with respect to that array. Dataset length is
a runtime argument. Each column takes a JVM argument. With theta, the row
count and three fixed columns, at most fifteen active coordinates fit the
current adapter. Layout mismatch requires a fresh preparation.

The tests compare full and marginalized scores with ScoreANF, Gaussian
derivatives with independent formulas and finite differences, and restored
joint probabilities with the original program. They count kernel builds
across different data lengths, including zero observations, and reuse a
two-coordinate kernel across two models. This adapter remains experimental.
It does not install a global backend or change inference dispatch.
