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
values at their original addresses and deferred pointwise scores for
complete plans. Mixed inference automatically schedules a trace move
beside the numerical conditional. Only low-level partial blocks returned
by cpu/prepare require an explicit complementary move. Reuse the same backend function across calls to amortize compilation.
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
* Other plans use :reference. This includes partial plans from cpu/prepare, omitted sites,
  dynamic normal scales and laws that omit constants. They retain compiled
  derivatives. For exact scores Foerster splits interleaved expressions
  into contiguous runs and Raster reuses matching kernel forms. Each run
  returns a dense gradient. To bound that cost, more than twice as many
  runs as distinct expressions triggers grouped derivatives and reference
  scoring (`:score-fallback :fragmented`). This scheduling limit is a
  heuristic. The numerical runs never encompass a simulator effect.

This is a feasibility probe. It assumes stable model definitions and
immutable inputs across analysis and execution. No automatic extraction across changing site layouts,
GPU code, automatic fallback on compiler errors or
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

### Mixed trace and gradient benchmark

Use Foerster 97137f1 or a descendant of the numerical provider experiment.
With the same environment and runner as above, run

```sh
bash "$runner" mixed 1200 4
```

The first number is outer iterations per chain and the second is repetitions.
Each trial uses four chains and discards the first quarter of each chain.
The runner alternates arm order and reports both the strategy indicator
and the mean bias across sensors, in that order. Exclude seed 42 for
warm summaries. Timings include inference and exclude initial compilation
and diagnostics. Allocation is JVM-wide cumulative MB during inference.
Counters add some overhead, including an atomic increment per gradient.
The compile counter counts calls to the backend compiler, which can each
generate several kernels.

* Switch chooses between two fixed forecasts.
* Hierarchy adds a latent Gaussian parent for the bias and an external
  Laplace observation of the discrete strategy. That observation is
  outside the differentiable block and independent of the bias given
  the strategy.
* Agents simulates four rounds of threshold adoption by 16,384 agents
  with deterministic heterogeneity and feedback from adoption share.
* Two sensors uses the same simulation with two independent calibration
  biases and two conditionally independent readings of the same values.

All four cases are small Gaussian calibration problems. Each uses one
discrete strategy and fixed site structure. No stochastic internal agent
choices or asynchronous I/O are exercised. The exact reference enumerates
the two strategies and integrates the Gaussian latents. For residuals r,
prior bias variance v and n readings with unit noise, the conditional bias
mean is sum(r)/(n + 1/v). The marginal log likelihood up to a constant
common to both strategies is −½ times the sum of squared residuals minus
their sum times the conditional mean, with the subtraction inside the
parentheses. Each sensor contributes one such term.

Trace RMH proposes one site per iteration. Block RMH updates every
sensor block with adaptive random walks and proposes the strategy.
NUTS uses one trajectory per block and one strategy proposal. The
five-step cycle runs five trajectories before a single strategy proposal
and retains one draw per outer cycle. The arms have different proposal
counts and require separate checks of mixing and effective samples per
second. The fixed-step RMH baseline does not represent optimal tuning.

#### Shared CPU results

JDK 25, logical CPUs 4–7, 1,200 iterations per chain, 300 discarded,
3,600 retained draws. Medians over seeds 43–45 except for the maximum
R-hat across both quantities and all three seeds. Timings vary with host
load. The bridge test suite ran concurrently on other cores for part of
this sweep. Treat ESS/s cautiously whenever R-hat exceeds 1.01.

| Case | Arm | Seconds | MB | Forecasts | Gradients | Strategy ESS/s | Bias ESS/s | Max R-hat |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| switch | rmh | 0.578 | 905 | 2396 | 0 | 1240 | 547 | 1.0152 |
| switch | block-rmh | 0.491 | 735 | 4804 | 0 | 3805 | 922 | 1.0233 |
| switch | nuts | 0.868 | 1076 | 4804 | 14596 | 2147 | 1408 | 1.0030 |
| hierarchy | rmh | 0.631 | 1064 | 1610 | 0 | 567 | 329 | 1.0253 |
| hierarchy | block-rmh | 0.580 | 1040 | 4804 | 0 | 2624 | 1485 | 1.0098 |
| hierarchy | nuts | 0.881 | 1333 | 4804 | 21755 | 1922 | 2499 | 1.0047 |
| agents | rmh | 0.701 | 905 | 2405 | 0 | 1503 | 479 | 1.0231 |
| agents | block-rmh | 0.648 | 743 | 4804 | 0 | 4288 | 831 | 1.0119 |
| agents | nuts | 0.879 | 1073 | 4804 | 15032 | 3099 | 1506 | 1.0013 |
| agents | five | 1.881 | 3060 | 4804 | 63422 | 1479 | 1620 | 1.0009 |
| two-sensors | rmh | 0.795 | 1310 | 1554 | 0 | 696 | 359 | 1.0205 |
| two-sensors | block-rmh | 0.815 | 1131 | 4804 | 0 | 2873 | 515 | 1.0108 |
| two-sensors | nuts | 1.202 | 1914 | 4804 | 29873 | 2053 | 1054 | 1.0029 |

Two backend compilations prepared the two sensor layouts. No forecast
change triggered compilation. For the one-trajectory NUTS arm, the largest
absolute errors across these runs were 0.025 for the strategy probability
and 0.022 for the mean bias. These checks cover two estimands per model.
They do not establish convergence of every latent or a general speedup
from AD alone. In particular, the kernel and proposal schedule change too.

### Automatic conditional extraction

Run `bash "$runner" extract` with Foerster adea8a9. The ordinary models in
extract.clj contain no explicit blocks. In each model the planner puts
the strategy on trace MH and the continuous sites in one NUTS move.
The switch case matches the first explicit calibration benchmark.
The coupled case places a switch between two correlated Gaussian sites.
The likelihood observes zero with a signed offset. The marginal switch
probability is 0.4 by symmetry. In the positive case the conditional
waiting-time rate has a Gamma posterior with shape 2 and rate 2 or 3.
The switch weights include the integrated likelihood λ/(1+λ)².

For every draw, the runner compares the model return with the original
trace addresses and recomputes each pointwise log likelihood separately.
It checks the posterior means against analytic values for mixed NUTS and
requires a single backend compilation per application across four seeds.

Local JDK 25 CPU run, four chains of 1,200 iterations with 300 discarded
per chain. Warm medians over seeds 43–45, after the initial seed 42.
ESS/s below is for the bias, second Gaussian latent or rate respectively.
R-hat and absolute mean error are maxima across all reported coordinates
and warm seeds. The shared host also ran other checks during this sweep.

| Model | Method | Seconds | ESS/s | Max R-hat | Max mean error |
|---|---|---:|---:|---:|---:|
| Switch | Trace RMH | 0.517 | 716 | 1.0102 | 0.0274 |
| Switch | Mixed NUTS | 1.364 | 945 | 1.0032 | 0.0136 |
| Coupled | Trace RMH | 0.271 | 108 | 1.1328 | 0.2817 |
| Coupled | Mixed NUTS | 0.820 | 832 | 1.0062 | 0.0927 |
| Positive | Trace RMH | 0.433 | 581 | 1.0250 | 0.0243 |
| Positive | Mixed NUTS | 0.798 | 1,286 | 1.0080 | 0.0402 |

The two arms differ in moves per iteration. Trace RMH uses a fixed step
of 0.9 and shows mixing warnings in every case. The comparison tests a
fixed iteration budget and does not establish speed at matched accuracy.
The scope is fixed site structure, including numeric expressions controlled
by a discrete choice. The earlier agent benchmark still uses explicit blocks.

## Variable simulator structure

Run `bash experiments/foerster_raster/numerical/run.sh dynamic` with the
experimental Foerster provider checkout. The simulator draws a Bernoulli
strategy with probability 0.4. When active it draws a second choice and
returns a shift of +1 or −1 with equal probability. Otherwise the shift
is zero. The terminal model draws x from Normal(shift, 1) and observes
zero from Normal(x, 1).

Integrating out x gives a likelihood ratio exp(−1/4) for the active
branch. Its posterior probability is 0.341759 and the conditional mean
of x is half the shift. The test exercises the MH selection correction
as the live simulator address count changes between one and two.
It checks posterior means, R-hat, address presence, retained forecasts,
return values, pointwise scores and backend reuse across seeds.

In a local CPU run with seeds 42–45, each with four chains of 2,400
iterations including 400 warmup iterations, the pooled active fraction
was 0.34094. Each run computed 9,604 forecasts, one per initialization
and upstream proposal. The counter measures this task's replay behavior.
Other simulator effects can force earlier restarts. This is a correctness
experiment, with no matched performance comparison against another system.

## Measuring simulator replay

Run this in a dedicated JVM with the experimental checkouts described above.

```sh
bash experiments/foerster_raster/numerical/run.sh simulators 4000 2
```

The arguments are iterations per chain and paired repetitions. Each case
warms both policies for up to 800 iterations before timing. Each measured run uses
four chains, discards the first quarter and alternates policy order across
seeds starting at 42. Timing includes inference setup and world release.
Enumeration and post-run validation are outside the timer.

* **Agents** models 8,192 residents on a ring. A campaign may occur at
  each of four dates. Only an active campaign draws a direction, so the
  number of simulator choices ranges from four to eight. Residents respond
  to their own state, their two neighbors, a fixed individual preference
  and the campaign. A step allocates a new state array so saved states are
  never mutated.
* **State** models a hidden two-state Markov forcing with 0.65 persistence.
  Each of six intervals advances a nonlinear relaxation equation by 2,048
  Euler steps. Later transitions depend on the saved continuous state and
  the previous regime.

Both use `numerical/after` and the same Gaussian calibration model.
The sampler moves a shared bias with Raster NUTS, then one live upstream
choice with MH. For each possible path, integrating out the standard
normal bias gives observation covariance I + 11ᵀ and conditional bias mean
sum(observation − forecast) / (1 + number of observations). Enumeration
covers all 81 intervention histories or 64 regime paths.

The control temporarily rebinds Foerster's private replay-origin function
to restart every proposal from the first simulator choice. This JVM-wide
instrumentation belongs only in the standalone benchmark. Both policies
use the same sampler, draws and compiled gradients. The control still
holds the forecast fixed during leapfrog steps. It measures restart
cost within Foerster and says nothing about another system's replay policy.

Each stage counter measures calls including rejected proposals. The runner
checks every retained forecast, branch history, bias and pointwise score.
It requires identical seeded histories and bias draws across policies.
At 1,200 iterations or more it also checks both posterior means within
five Monte Carlo standard errors and flags R-hat at or above 1.05.
Inspect the printed R-hat and bulk ESS before using timings.

### Local CPU results

Foerster 1d76a96, Raster 26e3a571, JDK 25, four logical CPUs on an
i7-8700K. The [raw results](simulators.edn) include the warmup pair
(seed 41). Values below average measured seeds 42 and 43, each with
12,000 retained samples per policy. Allocation is cumulative JVM thread
allocation during inference in decimal GB. It does not measure retained heap.

| Model | Restart | Stage calls | Seconds | Allocated GB | Bulk ESS/s |
| --- | --- | ---: | ---: | ---: | ---: |
| Agents | First choice | 122,558 | 10.74 | 22.79 | 90 |
| Agents | Savepoint | 40,031 | 6.15 | 12.35 | 158 |
| State | First choice | 183,309 | 8.92 | 16.77 | 30 |
| State | Savepoint | 56,108 | 5.65 | 11.49 | 47 |

Bulk ESS/s divides the sum of the smaller of the two bulk ESS values
per run by total elapsed seconds. Every measured posterior mean was
within 1.25 estimated Monte Carlo standard errors of the enumerated value.
Both policies retained identical draws. Agent R-hat peaked at 1.006.
The regime count reached R-hat 1.037 with only 265–267 bulk effective
samples per run. Treat the latter as a mixing warning even though the
means agree. The paired timings measure the cost of producing the same
chains. They do not establish time to convergence.

## Comparing simulator moves across systems

With no output directory, `simulators` retains the replay experiment above.
Passing an absolute directory instead compares single-site MH with a
joint simulator prior refresh. The numerical conditional is identical.
Both policies execute one simulator proposal per iteration. In Foerster
the joint variant is `(num/joint-refresh (num/after simulate :forecast calibration ys))`.
It redraws a whole upstream path and preserves the current bias. This trades
prefix reuse for a chance to move several correlated choices at once.

Run from foerster-raster with the experimental Foerster and Raster checkouts,
JDK 25, Julia 1.11 with the Foerster Gen environment, and Python with PyMC,
Numba and arviz-stats. Use a dedicated CPU set for comparable timings.
The PyMC parallel launcher uses Linux fork. Run it in a fresh process.

```sh
b=experiments/foerster_raster/numerical
d="$PWD/target/simulator-draws"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export FOERSTER=/path/to/experimental/foerster RASTER=/path/to/raster
SIM_PROFILE=1 bash "$b/run.sh" simulators 4000 2 "$d"
clojure -M "$b/allocations.clj" "$d/agents.jfr" "$d/state.jfr"
julia --threads=4 --project="$FOERSTER/experiments/comparison/gen" "$b/simulators.jl" "$d" 4000 2
julia --threads=4 --project="$FOERSTER/experiments/comparison/gen" "$b/simulators.jl" "$d" 4000 2 prior
SIM_CORES=4 python "$b/simulators_pymc.py" "$d" 4000 2
python "$b/simulator_report.py" "$d" 4000 2
```

All three target the same joint posterior over active counts and bias.
The Julia implementation combines Gen's static outer model with a dynamic
simulator. Both Gen variants use MH regeneration of the entire simulator.
One uses a prior MH proposal for the bias and the other uses exact Gaussian
Gibbs, which exploits conjugacy in these models.
PyMC uses NUTS and a blocked BinaryMetropolis step. It samples independent
directions even on inactive dates, where their probabilities integrate to
one. A two-entry cache covers the current and proposed simulator inputs.
The simulator runs in Numba behind a Python PyTensor Op. PyTensor can use
object mode at that boundary. No sampler uses the enumerated path table.

Each arm warms up before measurement. Reported wall time covers four chains
including tuning. Foerster includes inference setup and teardown, Julia
times the chain ensemble, and PyMC times `pm.sample` including worker startup
and posterior conversion after step construction. The runners save retained
draws outside the timer. Use the shared report for comparisons. It recomputes
rank-normalized R-hat, bulk ESS and mean MCSE via arviz-stats from all four
chains separately for each seed and verifies means against a second NumPy
enumeration. It flags R-hat ≥ 1.01, mean errors over five MCSE or reported
divergences. Divergence counts are exported by the PyMC runner only.

### Allocation study

`SIM_PROFILE=1` runs separate single-site chains with JFR after the timed
pairs. On this machine the first allocation weights on carrier threads
included gigabytes of earlier activity. The script drops weights ≥ 1 GB
and prints sample count, excluded count and remaining weighted MB. Check
this total against the JVM allocation counter before interpreting shares.
Each sample is assigned to the first recognized project frame on the stack.
Percentages are approximate and measure allocation churn, not retained heap.

| Case | Samples kept | Excluded | Weighted MB | Counter MB | Spindel | Simulator | Proposal checks | Numerical | Replay checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Agents | 1,021 | 6 | 4,770 | 4,935 | 45% | 21% | 16% | 6% | 1% |
| State | 1,350 | 6 | 4,706 | 4,567 | 63% | <1% | 10% | 5% | 2% |

Remaining samples include Foerster trace operations and RNG. Within
Spindel the costs spread across world versions, fork setup, collection
and trace entries. Foerster's largest individual non-simulator site was
`proposal?` inside the draw adapter. A candidate experiment is resolving
the proposal protocol once when preparing a policy, preserving custom
proposal implementations and replay behavior.

### Four-chain results

[Per-seed diagnostics](simulator-results.json) for Foerster 8fc94c6,
Raster 26e3a571, Gen 0.4.8 and PyMC 6.4.0, using arviz-stats 1.3.3.
Each row uses two seeds, 4,000 iterations per chain and 1,000 discarded.
The ESS column averages the smaller bulk ESS across count and bias per
seed. Rates divide the sum of those ESS values by total wall time.

| Case | Simulator move and calibration | Mean s | ESS | ESS/s | Max R-hat |
| --- | --- | ---: | ---: | ---: | ---: |
| Agents | Foerster single + NUTS | 10.13 | 970 | 96 | 1.006 |
| Agents | Foerster joint + NUTS | 11.27 | 3,570 | 317 | 1.001 |
| Agents | Gen joint + prior MH | 4.34 | 3,760 | 866 | 1.002 |
| Agents | Gen joint + Gibbs | 9.31 | 7,666 | 823 | 1.001 |
| Agents | PyMC binary + NUTS | 11.45 | 3,692 | 322 | 1.002 |
| State | Foerster single + NUTS | 11.99 | 266 | 22 | 1.037 |
| State | Foerster joint + NUTS | 14.42 | 1,429 | 99 | 1.003 |
| State | Gen joint + prior MH | 1.41 | 1,210 | 861 | 1.002 |
| State | Gen joint + Gibbs | 2.42 | 1,712 | 706 | 1.004 |
| State | PyMC binary + NUTS | 22.07 | 665 | 30 | 1.004 |

The state single-site result has a mixing warning. Every mean was within
2.43 MCSE of its reference. PyMC reported zero divergences. The two
simulators have short, weakly observed paths, favorable to prior proposals.

These are shared-host measurements with four logical CPUs per process
group. Foerster used CPUs 4–7 and the parallel Julia and Python runs
used 8–11. Other workloads ran concurrently and the groups can share
physical cores. Treat the rates as indicative. The table uses the final
four-worker runs. An earlier timing pass gave identical seeded draws
for both Foerster moves and Gen Gibbs. Foerster joint achieved 324 and
142 ESS/s on agents and state there, versus 317 and 99 here. Gen Gibbs
achieved 847 and 788 versus 823 and 706. The difference between the
PyMC and Foerster joint agent rates is below the observed timing variation.

## Long switching paths and prepared observations

Use the experimental Foerster checkout with `numerical/window-refresh`.
The first command compares three simulator moves. The second is a paired
experiment using the Spindel 0.2.214 effect preparer. Foerster registers
the preparer alongside the probabilistic effects when loading the namespace.

```sh
bash experiments/foerster_raster/numerical/run.sh paths 2400 2
bash experiments/foerster_raster/numerical/run.sh paths 400 2 offers
```

The path has 24 binary regimes with initial probability 0.5 and persistence
0.88. A regime contributes −1.15 or +1.15 to the observation mean.
A shared standard normal bias is added to each mean. Conditional observation
noise has unit standard deviation. NUTS moves the bias every iteration.
The three simulator proposals are single-site, whole-path and a mixture
of single-site and four-site windows. Each trial checks the returned bias,
all 24 sampled regimes, the active count, forecast and pointwise scores.

The reference sums paths by final regime and active count. At a given count
the sum of residuals is fixed, so the bias integrates out analytically after
the forward pass. Independent Gauss–Hermite integration of a two-state
forward filter (320 nodes) agreed to 10 decimal places. The exact posterior
means are 11.11188878 active dates and 0.07370623 bias.

Both arms compile the same model. The control requests ordinary world
replay with Foerster's internal `::trace/replay?` option. The window arm
uses the default MH and projected NUTS replay. The experiment alternates
arm order and checks identical retained forecasts and biases. Foerster's
tests separately verify that the handler accepts eligible observations.
The benchmark changes no global dispatch or Vars.

### Allocation and replay checks

With Foerster 8fc94c6 as baseline and c485ead after policy preparation
and trace changes, 1,600 iterations on each of four chains (seed 42)
produced identical retained count and bias arrays and identical stage
counts. JVM-wide allocation during inference in decimal GB was as follows.

| Case | Move | Before | After |
| --- | --- | ---: | ---: |
| Agents | Single | 4.90 | 4.48 |
| Agents | Joint | 6.22 | 5.58 |
| State | Single | 4.54 | 4.11 |
| State | Joint | 5.29 | 4.64 |

There was no consistent wall-clock improvement on the shared host.
In separate JFR runs the approximate share attributed to proposal checks
fell to around 5% on both models. Resolution still happens per policy.
Spindel remained the largest allocation source.

On the long path with automatic preparation, seeds 42 and 43 allocated
1.65 and 1.52 GB cumulatively against 3.04 and 3.00 GB for ordinary replay
(400 iterations, four chains, 100 burn-in per chain, OpenJDK 25). Both
pairs retained identical forecasts and biases. Every pointwise score was
checked against its observation. Wall time varied with run order. The
control forces ordinary replay, so this measures the whole replay path.
These short chains did not converge and serve only as execution checks.

### Guided path experiment

```sh
bash experiments/foerster_raster/numerical/run.sh paths 2400 2 guided
```

A backward pass computes the conditional transition probabilities
`q(z[i] | z[i-1], y[i:])` assuming a zero bias. The simulator draws from
these probabilities and adds a single factor equal to the accumulated
log prior minus log guide. The actual likelihood still uses the sampled
bias. Thus the guide changes the proposal and cancels out of the posterior.
Every path retains positive probability on this fixture. The proposal
is specific to this two-state model and is hand written. A separate
enumeration of all 256 paths for the first eight dates verified the
guide against the zero-bias conditional to 5e-14 in log probability.

### Long-path diagnostics

[Recorded results](path-results.edn) use Foerster 44454e6 and Raster
26e3a571. Four chains each retained 1,800 draws per seed at 2,400
iterations. ESS is the mean of the two per-seed bulk ESS estimates.
R-hat is the maximum over both seeds and both quantities. All four
arms have at least one diagnostic above the 1.01 target at this budget.

| Proposal | Active count ESS | Bias ESS | Maximum R-hat |
| --- | ---: | ---: | ---: |
| Single site | 8.4 | 14.3 | 1.486 |
| Whole path | 7.2 | 12.2 | 1.760 |
| Four-site window mixture | 46.8 | 77.3 | 1.096 |
| Guided whole path | 316.3 | 474.4 | 1.020 |

The guided arm ran in a separate JVM. Timing varied with shared-host load.
The diagnostics compare mixing per iteration on this model. They provide
no general guarantee that a window or a guide will help another simulator.

As a separate convergence check, `paths 8000 2 guided` retained 24,000
draws per seed. The largest R-hat was 1.0059. Active-count bulk ESS was
1,127 and 1,074. Mean count estimates were 11.1060 and 11.1704 and
bias estimates were 0.07337 and 0.06838, all within one estimated MCSE
of their references. Each run allocated about 74 GB cumulatively.
This check used ordinary replay, with no inline observation experiment.
