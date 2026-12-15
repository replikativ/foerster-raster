# Separating score, trajectory and replay costs

The [results](chain-results.csv) measure complete numerical targets. The
[paired replay measurements](chain-paired.edn) use the same two auxiliary
scores both with and without a live asynchronous suffix. None of these
experiments changes ordinary Foerster inference. They use CPU Raster AD.

## Reading the comparison

The four main cases that pass in all systems are the Gaussian hierarchy,
radial shell and two logistic data sizes. The first two use the reduced
likelihoods from [geometry](geometry.md). Logistic regression uses two
independent standard normal coefficients and deterministic binary data
at 17 distinct predictor values. The fifth case has one standard normal
location parameter and seven Cauchy observations including an outlier.
The models are small in latent dimension. This experiment does not
predict relative performance on a long dynamic trace or large tensor.

- Foerster uses the complete application, including every prior. The
  centered hierarchy and shell use frozen scalar arguments. For regression
  and robust location, compare the array adjoint baseline (`dense`) with
  scalar adjoints and explicit additive reductions (`plate`). Both plans
  for 512 observations rebind the corresponding 32-observation kernels.
  Rebinding checks the complete layout and specializes the data again.
  The cost is about 18 ms for the scalar plan, after about 20 s to build
  the initial layout. Compiling for every dataset would change the result.
- Gen uses dynamic traces and one choice per observation. Both fixed HMC
  runners use identity mass and the same step sizes and lengths. Their
  initial states differ. Gen draws from the prior and Foerster initializes
  each coordinate independently from a standard normal. PyMC uses native
  NUTS with target acceptance 0.85 and vector observations. Its adaptation
  and trajectory lengths differ from both fixed HMC runs.
- Four serial chains each discard 300 transitions and retain 2,000.
  Foerster and Gen use seeds 1401 through 1404. PyMC derives four streams
  from 1401. The sampling timer includes burn-in and tuning. PyMC records
  sample-call time divided equally among chains. Startup is excluded.
  Setup is reported separately and has different scopes. Gen times a
  400-transition JIT warmup, PyMC times model and step construction, and
  Foerster times planning and compilation or rebinding. Foerster also runs
  a gradient check and an untimed pilot before measuring. Warm throughput
  alone greatly understates first-use cost.
- Reference moments come from Gaussian algebra, radial and Cauchy
  quadrature, and independent two-dimensional logistic quadrature checked
  at two resolutions. The monitors are centered coordinates, their
  squares and squared radius. We require minimum bulk and tail ESS of
  400, maximum R-hat below 1.01, every mean and centered cross moment
  within four MCSE of reference and zero reported PyMC divergences.
  Only PyMC supplies divergence counts. ESS/s is minimum bulk ESS over
  aggregate sampling seconds. Rows marked `check` should not be ranked.
- These are single shared-host measurements. Other builds and tests ran
  concurrently. PyTensor warned about missing BLAS and Raster reported
  object-typed parameters in generated helpers. Timing variation can
  overwhelm small differences. The first exploratory Foerster runs
  ranged up to about 11,500 and 9,500 ESS/s on hierarchy and shell.
  The saved rerun includes additional gradient validation and uses the
  reusable layout. Treat it as a workload comparison, not a backend ranking.

## What changed

In the 512-observation array baseline an allocation probe counted 513
two-element gradient additions per score. Scalar arguments let Raster
differentiate only participating coordinates and accumulate scalar
adjoints. Inactive slots get zero. The reduction keeps data in columns
and falls back to the array implementation for layouts beyond the JVM
argument limit. Raster may regroup floating sums in `par/reduce`. Use
the existing ordered implementation when strict addition order matters.
Frozen snapshots use at most 16 singleton segments, 16 coordinates and
512 expression nodes. They have no rebind operation.

The 512-row case rose from 70 to 1,478 ESS/s. For comparison, PyMC
reached 1,199 and Gen 19 on this model. That small lead over PyMC
warrants a controlled rerun. PyMC's setup on several small models was
well under a second while the Foerster snapshot builds took 11 to 33 s.
After including setup PyMC finished the hierarchy and shell runs sooner.

High acceptance was misleading on two models. With unchanged integrator
settings, noncentering the Gaussian children reduced minimum bulk ESS
from 3,407 to 533. The short Cauchy runs failed diagnostics in both
fixed HMC systems. PyMC passed. The separate long runs use seeds
1501 through 1504, 800 burn-in and 8,000 draws per chain. With step
size 0.15, reducing the path from six steps to three raised minimum bulk
ESS from 1,686 to 23,836 in Foerster and from 1,788 to 24,818 in Gen.
All four follow-ups passed. This suggests a trajectory-length problem.
The follow-up is exploratory and cannot be ranked against the shorter
PyMC run.

## Live replay

Each pair in the EDN file is ordered array then scalar. The benchmark
alternates execution order by seed. The cost probes report the median
of five runs in nanoseconds and current-thread allocated bytes per call.
The trajectory probe always takes eight steps. The identity force gives
a rough vector arithmetic baseline. Thread allocations exclude worker
threads. Replay times are seconds for each chain with the original HMC
lengths, seeds 2301 through 2304 and the short draw counts above.

All 16 pairs matched every retained draw. With the original 2,048-step
simulator, the hierarchy went from 15.1 to 10.4 seconds and shell from
23.5 to 15.7 seconds across four chains. Each live chain ran the prefix
once and the simulator 2,301 times, including initialization. The
analytical auxiliary force is explicit. Replay still decides acceptance
using the original program. The reduced replay arm uses the same trace
machinery with the simulator removed. It is distinct from the numerical
chain, which produces decoded draws without creating any worlds.

## Reproduction

Run from the Foerster ordered IR checkout with JDK 25. The recorded
checkouts use Foerster 7f74e80, Raster cc83c092 and partial-cps a3524c8.
Use the [geometry environment](geometry.md) with Julia 1.11.6, Gen 0.4.8,
Python 3.13 and PyMC 5.28.4. Use a quiet machine for comparisons.

```sh
mkdir -p target/cost
N=../foerster-raster/experiments/foerster_raster/numerical
export FOERSTER=$PWD PARTIAL_CPS=../partial-cps OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash "$N/ordered.sh"
bash "$N/ordered.sh" -m foerster-raster.numerical.cost-bench
bash "$N/ordered.sh" -e "(require '[foerster-raster.numerical.chain-bench :as cb]) (cb/-main) (cb/-main \"plate\") (cb/-main \"followup\") (shutdown-agents)"
julia --threads=1 --project=experiments/comparison/gen "$N/geometry_gen.jl" extended
julia --threads=1 --project=experiments/comparison/gen "$N/geometry_gen.jl" followup
python -B "$N/geometry_pymc.py" extended
python -B "$N/test_chain_report.py"
python -B "$N/chain_report.py" target/cost
bash "$N/ordered.sh" -m foerster-raster.numerical.trajectory-bench
```

## Compiling the trajectory

The [trajectory probe](chain-trajectory.edn) compiles bounded straight-line
leapfrog expansions. It checks the final score, positions and momenta
on 64 random inputs per configuration, covering positive and negative
step sizes. The host comparator copies its input arrays, evaluates the
initial force and returns the same flat result. A real chain can reuse
the endpoint gradient and its own buffers. The generated code lacks the
host's intermediate range checks. These are kernel measurements only.

The eight-step hierarchy used about 14 kB instead of 51 kB per call
on the measuring thread. It took about 31 versus 36 microseconds, after
46 seconds of additional compilation. Two-step cases showed a larger
speedup, though the host was shared. An ordinary loop with a nested
value-and-gradient call still invoked AD preparation at run time in
the initial probe. A straight-line binding inlined successfully. The
next useful compiler change is scope-aware staging of the AD call
inside a loop, keeping loop-carried values local and preparation
outside. There is no reason yet to duplicate long trajectories or
change the default integrator.
