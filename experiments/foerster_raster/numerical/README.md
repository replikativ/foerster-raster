# From a Foerster application to a conditional gradient

Local CPU experiment with the Foerster experiment/numerical-provider branch and Raster 26e3a571. The bridge
library and its published dependencies are unchanged. Use JDK 25.

```clojure
(def app (a/application model observations))
(def opts {:method :nuts :numerical-backend (cpu/reusable-backend)
           :chains 4 :iterations 1000 :burn 250})
(infer/explain-inference app opts)
;; Run in the usual Foerster inference context.
(infer/infer app opts)

;; Lower-level conditional interface
(plan/inspect app) ; eligibility, addresses, factor refusals and batches
(def prepared (cpu/prepare app))
(when (= :complete (:status prepared))
  ((block/capability (:block prepared) :value+grad) theta nil))
```

The model is an ordinary analysis/model. Only the explicit backend option
changes NUTS dispatch. Foerster restores model results, natural latent
values at their original addresses and deferred pointwise scores. Partial
plans require an explicit complementary move and cannot run as whole-model
NUTS. Reuse the same backend function across calls to amortize compilation.
It retains the last set of kernels and rebinds fresh inputs on every call.
Using cpu/backend directly compiles on every call.

## Division of responsibilities

* Foerster’s plan.clj shares the scorer’s
  automatic instance graph, requires static eligibility, then lowers a
  small vocabulary of scalar operations on doubles and additive factors.
  laws.clj separates observation support from latent parameterization.
  Normal and exponential support both. Binomial-logit, Bernoulli-logit
  and Poisson currently support observations only. The count and support
  checks require fixed data, and the logit rules use Raster softplus.
  A template describes the derivative calculation.
  Input columns hold data and coordinate indices. Model names, parameter
  names and benchmark sizes play no role.
* For a nested constructor the argument signature distinguishes a scalar
  from a distribution. Zero inflation accepts a fixed mixing probability
  strictly between zero and one. At a nonzero observation it delegates
  to the base likelihood. At zero it requires the exact log mass at zero
  from the base law. A dropped constant inside a mixture changes the
  component weights and therefore the gradient. Poisson and the two
  logit count laws supply that capability. Continuous atoms, unknown
  laws and variable weights decline when the needed rule is missing.
* A coordinate is active only if every incident factor is supported,
  including its own prior. In a partial plan the caller supplies a full
  fixed double array of natural values in :addresses order. The block overlays the active
  values in :active-addresses order on a copy. Its score includes the
  frozen factors. Sampling only this block would leave the other
  coordinates unchanged. A full sampler needs a complementary transition.
* The active supports come from the latent rules. For a positive rate
  the block API maps the sampler coordinate through exp, adds the log
  Jacobian, and applies the gradient chain rule. Raster evaluates the
  density in natural coordinates. Use `block/constrain` on a retained
  vector before interpreting it as model parameters. A partial block
  transforms only the active coordinates.
* cpu.clj emits a flat loop per template. Only compiler-owned forms and
  names enter eval. Raster supplies the reverse pass. The generated
  named function lives in a temporary namespace for compilation. The
  caller owns the prepared object. Its :bind function accepts a new
  application and reuses matching kernel forms with new arguments.
  A different layout, including a column becoming constant, can require
  fresh preparation. Compiler errors propagate.
* The scalar-only entry point always calls Foerster. For :value+grad,
  :score-mode is :fused when all sites provide an exact score and the
  batches cover every site in execution order. The next kernel starts
  with the previous joint value. This preserves sequential rounding.
  The current exact rules cover normals with fixed positive scales and
  exponential laws. Invalid means or rates force a nonfinite
  score, which sends evaluation to Foerster for validation. Replacing
  a constructor or scorer also forces reference scoring. Gradient rules
  still assume the original mathematics.
* Other plans use :reference. This includes mixed blocks, omitted sites,
  interleaved templates that would change the sum order, dynamic normal
  scales and laws that omit constants. They retain compiled derivatives.

This is a feasibility probe. It assumes stable model definitions and
immutable inputs across analysis and execution. No dynamic traces,
discrete choices, GPU code, automatic fallback on compiler errors or
bounded compiler artifact lifetime have been demonstrated. A production
interface should expose a Raster compilation API for anonymous kernels.

## Reproduce

From the Foerster checkout containing the benchmark ladder, with sibling
raster and foerster-raster checkouts, run

```sh
export FOERSTER="$PWD"
runner=../foerster-raster/experiments/foerster_raster/numerical/run.sh
bash "$runner" test
bash "$runner" coverage
bash "$runner" scale
mkdir -p target/numerical
python3 experiments/comparison/ladder/fixtures.py target/numerical/cases.json
bash "$runner" target/numerical/cases.json
```

Coverage checks the independent generalization panel, a positive scale,
a Student-t likelihood and a partial block. Scale varies the number of
observations and latent states separately. Each complete case reports
the first call with setup, then three calls reusing kernels. Timing includes
planning, sampling and restoring 3,000 particles. Diagnostics are computed
after timing on the scalar result only. Check R-hat and error against the
reference before interpreting ESS/s. To reproduce the random-walk arm run

```sh
clojure -Sdeps '{:paths ["src" "test"]}' -M -i experiments/comparison/clj/generalization.clj \
  -e '(comparison.generalization/scale-panel) (shutdown-agents)'
```

Set RASTER to an absolute checkout path if needed. The runner prints the
input digest and small-case eligibility. For complete plans it compares
each derivative at one nonzero vector with a five-point central difference of the
Foerster score, then repeats on larger datasets using the small kernels.
The score equality check tests consistency of the two block entry points.
For fused plans the scalar comes from independent implementations.
The waiting-time test draws a positive rate with an exponential prior
and two exponential observations. It checks the natural-scale mean
and standard deviation against the Gamma(3, rate=4) posterior.
Finally the large Radon benchmark compares the handwritten block, the
fused block and a control that recomputes the reference score for every
gradient call. It checks the score bits at each control call and compares
all retained parameter vectors across the two generated arms. Each run uses four chains, 1,000
iterations and 250 burn-in iterations per chain. Timings exclude setup.
Treat repetition zero as warm-up. Diagnostics describe the floor effect.
The handwritten block drops constants and groups terms differently, so
seeded trajectories can diverge.

## Local observations

Fixture SHA-256 `a060e7d52040a9a64ab5a2c9822f8162b8e96e6f2e4cb565bf4d3ad1185b02a2`.
The six complete families were counts, decay, golf, radon, tracking and volatility.
All eighteen gradient checks passed with maximum absolute error 1.76e-7
or less. The large golf slope is about -16821. A separate comparison
with the analytic logistic regression gradient agreed within 1e-9.
Survival still requires a censoring rule with tail probabilities. Outliers,
pulse and regime failed static continuous eligibility. Raster reported
Object-typed helper parameters during closure hoisting despite compiled
reverse AD. The generated loop bounds and scalar seed lost primitive
carriers after explicit casts. The extracted gradient array can be nil.
A local probe specializing the casts and their maximum removed three
warnings but increased allocation on the Radon likelihood kernel.
Another probe made the same purity proof available for Math/log and
java.lang.Math/log. The additive reverse pass could then recompute
terms instead of allocating a closure tape. Allocation fell from about
336 to 134 kB per kernel invocation. The score was unchanged and the
maximum gradient difference was 8.53e-14 from accumulation order.
These kernel measurements exclude the Foerster scorer.

### Fused scoring on the merged libraries

Radon and decay used fused scores at all three sizes. Counts, golf,
tracking and volatility retained reference scores with compiled gradients.
The waiting-time posterior had mean 0.735, standard deviation 0.421
and R-hat 1.0014. Its analytic mean is 0.75 and standard deviation 0.433.

On logical CPUs 4–7, large Radon took the following seconds per run.

| Arm | Seed 42 | Seed 43 | Seed 44 | Median |
|---|---:|---:|---:|---:|
| Recompute reference value | 5.654 | 5.279 | 4.393 | 5.279 |
| Fused | 1.877 | 1.299 | 1.319 | 1.319 |
| Handwritten | 1.145 | 1.256 | 0.897 | 1.145 |

Including warm-up seed 41, the generated arms agreed on all 12,000
retained 86-dimensional draws. The reference arm also checks score
equality during sampling, so its time includes the assertion cost.
These are shared-host timings. A second JVM was testing on other cores
during part of the run. Treat the small gap to handwritten code as an
estimate. No speedup is implied for plans that use reference scores.

### Historical baseline before fusion and Raster #1576

On a shared host pinned to logical CPUs 4–7, warm generated Radon NUTS
runs took 4.359, 3.673 and 3.807 seconds. The handwritten control took
0.770, 0.718 and 0.725 seconds. Both had floor R-hat below 1.001 on
these runs. The gap persisted in a separate REPL run. A diagnostic
REPL probe timed the generated block at the gradient check point over
1,000 calls per repetition. Warm medians were 268 microseconds for the
full call, 202 for the standalone density and 67 for the derivative
path with the scorer stubbed out during binding. The stub was used only
for cost attribution. Absolute timings depend on JVM warm-up and load.

### Generalization check through infer

Local CPU prototype with Foerster 78c70aa. The scale sweep ran during
development before the final extraction of the reusable backend helper
and sharing of the static inspection entry point. Four chains of 1,000
iterations each retained 750 draws per chain. Both arms report the last
state of an AR(1) with coefficient 0.8, unit process and observation
noise, initial state zero and every observation 0.2. The Kalman mean
rounds to 0.175 at every size. RMH used a fixed step of 0.6, seeds 42–44
and synchronous execution. NUTS used defaults and seeds 52–54.

| States | RMH median s | RMH worst R-hat | NUTS median s | NUTS worst R-hat | NUTS mean range |
|---:|---:|---:|---:|---:|---:|
| 16 | 0.093 | 1.435 | 1.93 | 1.003 | 0.160–0.185 |
| 128 | 0.371 | 4.272 | 9.01 | 1.001 | 0.154–0.182 |
| 512 | 1.690 | 9.095 | 31.65 | 1.005 | 0.164–0.201 |

These are three warm runs on a shared host with concurrent JVMs and
different executor settings. At 512 states, NUTS ranged from 20 to 37
seconds warm. Raster compilation added 14 seconds to the first call.
This tests a fixed sampling budget. It does not establish a time ratio
at matched accuracy, check convergence of every coordinate or rule out
better RMH tuning. In the companion regression with 512 observations
and just two unknowns, the warm medians were 0.61 s for RMH and 2.16 s
for NUTS. The distinguishing variable is how many states must be inferred.
