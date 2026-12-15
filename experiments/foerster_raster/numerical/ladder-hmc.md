# Fixed-step HMC on six Foerster ladder models

[Final results](ladder-hmc-results.csv) · [Original runs including failures](ladder-hmc-initial.csv)

Foerster had higher sampling bulk ESS/s on 9 of 18 fixtures. Including
preparation and warmup, PyMC led on 17. These are single runs on a shared
i7-8700K with other compilations in flight. Some reruns shared cores with
other work. Small differences are inconclusive. Both systems can benefit
from compiler caches, and the preparation times depend on run order.

The largest sampling gap was golf. The three fixtures partition the same
binomial data into 19, 76 and 608 rows with the same two coordinates.
Within each system the seeded posterior summaries stayed the same.
Foerster went from 371 to 20 bulk ESS/s, PyMC from 907 to 403. JVM thread
allocation rose from 0.65 to 17.76 MB per transition. A separate JFR probe
on 300 large-golf transitions attributed 71.5% of sampled allocation weight
on the main thread **with a compiled Raster frame** to stacks containing
both reverse AD gradient accumulation and runtime dispatch. Check operand
types and the emitted pullback before changing the compiler. Allocation
weight alone cannot predict a speedup.

## Scope

- Foerster 168f883, Raster cfbf124b, JDK 25, PyMC 5.28.4, ArviZ 0.23.4,
  Python 3.13 and Memray 1.21.0. Fixture SHA-256
  `a060e7d52040a9a64ab5a2c9822f8162b8e96e6f2e4cb565bf4d3ad1185b02a2`.
- Each case uses the existing ladder model and one scalar return. Foerster
  uses experimental dense HMC with the array reduction backend. PyMC uses
  HamiltonianMC.step and extracts the same scalar directly. Both omit
  trace storage. This measures fixed HMC, with no NUTS, tuning or public
  inference dispatch. Identical seeds label independent RNG streams.
- Identity mass, zero start and fixed trajectory per fixture. The report
  compares scores and gradients at zero within tolerance, checks fixture
  digests and chain coverage, then checks posterior means and standard
  deviations against the ladder references within 0.25 reference SD.
  Require rank R-hat at most 1.01 and bulk and tail ESS at least 400.
  PyMC divergences flag the case. Foerster aborts on invalid evaluations
  and has no equivalent divergence counter. Diagnostics cover the returned
  quantity only. Common initial points can hide mixing problems.
- Build includes model preparation through the first value and gradient,
  excluding imports and process startup. Each case has an extra 150 warmup
  transitions. Sampling includes four sequential chains of 200 burn-in
  and 800 retained draws each, except the extended Radon run. The total
  time adds build and warmup once. Ratios divide Foerster ESS/s by PyMC
  ESS/s. Negative autocorrelation can yield ESS above draw count.
- JVM bytes are current-thread allocations during sampling. PyMC bytes use
  a separate 50-transition Memray probe with Python allocator tracing.
  These counters cover different allocators. Neither measures retained
  heap or peak memory.

## Changes after the first run

The first grid failed checks on small and large tracking, large volatility
and large Radon. Both systems used identical changes. Tracking went from
12 to 23 and 23 to 39 steps, volatility from 18 to 27. Large Radon went
from nine steps to four at step size 0.04. Its largest posterior precision
eigenvalue is about 291.905. For that Gaussian mode the leapfrog position
coefficient `cos(9 * acos(1 - 0.04² * 291.905 / 2))` is about 0.999982.
Both engines estimated the floor effect near −0.01 despite an exact mean
near −0.634. R-hat alone missed it. Four steps restored the mean but
Foerster R-hat was 1.016, so the final Radon comparison used 800 burn-in
and 3,200 retained draws per chain in both engines. All final cases passed.
The final CSV replaces only those four fixtures. Treat it as exploratory.

## Reproduce from Foerster

Use the sibling checkouts at the revisions above and a Python environment
with the listed packages. The PyMC probe uses a private integrator method
to inspect the already compiled target.

```bash
N=../foerster-raster/experiments/foerster_raster/numerical
export FOERSTER=$PWD RASTER=$PWD/../raster-ordered-state
export PYTHONPATH=$PWD/experiments/comparison/ladder
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p target/hmc
python3 experiments/comparison/ladder/fixtures.py target/ordered-inputs.json
config=$N/ladder_hmc.json
bash "$N/ordered.sh" -m foerster-raster.numerical.ladder-hmc target/ordered-inputs.json "$config" target/hmc/f.jsonl
python3 -B "$N/ladder_hmc.py" target/ordered-inputs.json target/hmc/p.jsonl --profile --config "$config"
python3 -B "$N/ladder_hmc_report.py" target/ordered-inputs.json target/hmc/{f,p}.jsonl "$config" >target/hmc/results.csv
python3 -B "$N/test_ladder_hmc.py"
```

Use `ladder_hmc_initial.json` for the original settings. Omit `--profile`
to skip Python allocation measurement. Run JFR separately from timings.

```bash
bash "$N/ordered.sh" "$N/ladder_golf_profile.clj"
jfr print --events jdk.ObjectAllocationSample --stack-depth 24 --json target/hmc/golf.jfr | python3 "$N/ladder_golf_profile.py"
```

## Loop pullback follow-up

[Golf measurements](ladder-golf-followup.csv) use the previous baseline
and a fresh JVM with Raster bd8d04ed. Run the Foerster command above with
`golf-small golf-medium golf-large` after the output path. Compare the
resulting JSON lines by fixture digest, size, seed, score, gradient,
accepted count and draws. All 9,600 retained values and all 12 acceptance
counts matched exactly. These are separate runs on a shared machine.
Build times are sensitive to which model compiles first.

Golf reads its parameters into scalar locals before the loop. Raster
previously also differentiated the original array at every step, adding
a full zero array to the gradient. Reusing the lexical input analysis
for the loop pullback leaves the array gradient to the enclosing bindings.
On 608 rows a same-JVM probe of one score and gradient at [0.2, −0.1]
counted 609 array-array calls to `grad-acc` before and one after the change.
Sampling time for four chains fell from 82.85 to 6.42 seconds. JVM
allocation fell from 17.76 to 4.73 MB per transition. PyMC took 4.29
seconds. Models reading parameters directly inside a loop retain those
inputs, so this mechanism has narrower applicability than general loop
optimization.
