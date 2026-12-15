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

## Mixed tasks and numerical blocks

The `async-hmc-snapshot` test in `ordered_test.clj` is a runnable example.
A caller-side `spin` awaits a signal and specializes a region. The caller
obtains the current value before starting inference in a separate family.
A model then awaits a task to rebind the compiled kernel, samples the
resulting block and awaits another task to consume the result. HMC replay
runs the prefix once per chain. A change to the caller's signal produces
a new binding for a new chain. This does not implement online filtering.

For nonlinear full scores use the following from the REPL above.

```clojure
(require '[org.replikativ.foerster.ordered.residual :as residual])
(def full (score/lower (anf/prepare examples/robust)))
(def series (residual/specialize full [[0.2 1.1] [0.4 -0.3] [1 0]]))
(def target (raster/prepare-series series))
((:value+grad target) (double-array [0.2 0.5]))
(def law (raster/block-dist target))
```

Initialize the site explicitly, for example with
`(sample law :id :coefficients :init [0.0 0.0])` inside a task.
The binding owns the data and coordinate order. The adapter compiles
one kernel per distinct shape, capped at 32 shapes and 17 columns per
reduction with a running score. Coordinate reads are invariant in the
row loop and are bound once outside it. This gives reverse AD scalar
accumulators and avoids repeated array gradient accumulation. Raster
can still warn about Object-typed parameters of generated helpers.

Raster's public compiled reverse path takes a named deftm. Its normalized
scalar representation currently lacks compiled reverse execution. We keep
that source adapter isolated until there is a typed input supporting
ordered reductions, active arguments and compiled pullbacks together.

## Fixed-step HMC smoke comparison

Run from the Foerster checkout with JDK 25 and a Python environment
containing PyMC 5.28.4, NumPy and ArviZ.

```sh
mkdir -p target
N=../foerster-raster/experiments/foerster_raster/numerical
FOERSTER=$PWD bash "$N/ordered.sh" -m foerster-raster.numerical.ordered-bench
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$N/ordered_bench.py"
python "$N/ordered_bench.py" target/{ordered,pymc}-{0,1}.json
```

The model has μ ~ Normal(0,10), x ~ Normal(μ,1), and 64 observations
yᵢ ~ Normal(x,1), with standard deviations as second arguments.
Target 0 retains both coordinates. Target 1 integrates x. PyMC uses
a hand-derived sufficient statistic for the marginal and Foerster uses
the ordered Gaussian innovations. Both use identity mass, eight steps,
step size 0.1 for the full target or 0.2 for the marginal, and no adaptation.
Warm gradient time includes the callable interface. Chain time excludes
compilation and a 300-transition warmup. It includes two sequential chains
of 1,200 transitions each, discarding 200 draws per chain. Foerster runs
kernel-infer with world setup, replay, collection and teardown. PyMC uses
HamiltonianMC.step directly with manual collection. The timing includes
different driver costs. ArviZ diagnostics refer to μ alone.

One local run gave the following results. Short runs are noisy.

| Target | System | µs per value + gradient | Chain seconds | Bulk ESS/s | R-hat |
|---|---|---:|---:|---:|---:|
| Full | Foerster | 4.68 | 0.736 | 394 | 1.002 |
| Full | PyMC | 7.36 | 0.405 | 601 | 1.004 |
| Marginal | Foerster | 1.99 | 0.588 | 3460 | 1.000 |
| Marginal | PyMC | 3.59 | 0.302 | 6861 | 1.001 |

Before hoisting the invariant reads the same Foerster run took 341 and
171 µs per gradient, respectively. On the full target 667 of 854 JFR
execution samples included Raster dispatch. This result concerns the
specific CPU backend and target. It does not measure GPU performance,
default samplers, adaptation or automatic handling of arbitrary FRP code.

## Inspecting a mixed task

Use the REPL setup above. The test model has two numerical regions
separated by an awaited task. An atom records the asynchronous effects.

```clojure
(require '[org.replikativ.foerster.analysis :as a])
(def events (atom []))
(def app (a/application examples/suspended events [1.0 2.0]))
(def inspection (raster/inspect app))
(mapv :kind inspection)
;; [:boundary :probe :boundary :probe :boundary]
@events ;; []
(def left (second inspection))
(:addresses left) ;; [:x]
(let [[score gradient] ((:value+grad left) (double-array [0.25]))]
  [score (vec gradient)]) ;; gradient [0.375]
```

This is an opt-in diagnostic. Each probe scores its own terms at supplied
coordinates. The original application can still be passed to Foerster.
The compiler shares equal generated forms within one inspection, while
each binding retains its own columns and coordinate names. The test checks
the initial and replayed joint against the sum of both probes for this
particular model, where all factors are covered. In a general mixed task
a probe may omit downstream observations. Never substitute it for the
full log joint without a coverage proof.

## Partial HMC on a mixed application

The `captured` model in `ordered_test.clj` records an asynchronous reading
with Foerster's existing `deterministic` effect, samples a scalar x, scores
the reading and then awaits a second task before scoring another observation.
The application supplies both the resolved model and its argument values.

```clojure
(require '[org.replikativ.foerster.core :as infer]
         '[org.replikativ.spindel.core :as sp])
(def starts (atom 0))
(def mixed (a/application examples/captured starts -2.0))
(def move (raster/partial-hmc mixed :x 1100
                              {:step-size 0.16 :steps 6 :samples :all :burn 100}))
(let [root (sp/world)]
  (try
    (sp/with-world root
      (sp/value (infer/kernel-infer mixed move 1 {:seed 23}) 120000 ::timeout))
    (finally
      (sp/release-world! root)
      (sp/await-complete root))))
@starts ;; 1
```

Compilation happens on first use when the trace supplies the recorded
input. Only the initial prior and the near observation feed Raster's
gradient. The full model scores both observations at every replayed
endpoint. With a standard Normal prior and observations -2 and +2 with
unit noise, the local density has mean -1 and variance 1/2. The complete
posterior has mean zero and variance 1/3. The integration test checks
the latter. This is an experimental single-address kernel. Use a new
kernel for a different application. An unrecorded await, missing anchor
or incompatible layout is refused. No speculative read of live FRP state
or modification to Spindel is required.

See [whole-score HMC and live replay](chain.md) for scalar adjoints, numerical chains and the Gen and PyMC comparisons.

## Simulation loops

The `compiled-terminal-recurrence` and `compiled-observation-scan` tests
exercise two uses of `prepare-series`. The first evaluates the terminal
likelihood after a state loop. The second scores observations during every
step and carries the incoming score through the loop. The ordinary task
retains control of sampling, suspension and replay. The numerical target
only evaluates supplied coordinates.

```clojure
(require '[org.replikativ.foerster.ordered.residual :as residual])
(def dynamics (score/lower (anf/prepare examples/driven-system)))
(defn bind-data [u y]
  (residual/specialize-folds dynamics [u y] 100001))
(def simulator
  (raster/prepare-series (bind-data [0.1 0.2] [1.0 0.9])))
(def longer ((:bind simulator) (bind-data [0.1 0.2 0.3] [1.0 0.9 0.7])))
(let [[score grad] ((:value+grad longer) (double-array [0.78 0.55]))]
  [score (vec grad)])
```

A fold segment must have one outer row, one recurrence and at least one
active coordinate. Its scalar coordinates, outer data, trip count,
incoming score and input arrays must fit the JVM argument limit of 20.
Rebinding checks the generated structure and buffer widths. The trip
count and input values are runtime arguments. A new transition shape
requires a fresh compilation. A dataset with no iterations can omit the
scan entirely. The reverse pass is compiled by Raster on CPU.

For a single latent, `simulation-hmc` supplies this derivative to Foerster's
local HMC kernel. The original trace still determines acceptance. The
two-coordinate example above exercises the score and its full gradient
independently of the local HMC kernel.
