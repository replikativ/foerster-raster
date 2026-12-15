# When does a partial HMC force pay for replay?

Run from the Foerster compiler checkout using JDK 25 and a Python
environment with NumPy and ArviZ. The experiment uses the local Raster
and foerster-raster checkouts specified in [ordered.md](ordered.md).

```sh
mkdir -p target
N=../foerster-raster/experiments/foerster_raster/numerical
FOERSTER=$PWD bash "$N/ordered.sh" -m foerster-raster.numerical.suffix-bench
python -B "$N/test_suffix_report.py"
python -B "$N/suffix_report.py" target/suffix.tsv > target/suffix-results.csv
```

## Controlled experiment

The model awaits a recorded reading of zero, samples x from a standard
Normal, and observes that reading with mean x and unit noise. The compiled
local log density therefore has gradient −2x. After the sample the model
awaits a second task that evolves a damped, periodically forced state from
initial condition x. It observes the final state with Gaussian noise.

For n steps, let h = 1 / max(1, n), a = 1 − 0.3h. Starting at s₀ = x,
each step computes sᵢ₊₁ = a sᵢ + h sin(8ih). The final state F(x)
satisfies F(x) − F(c) = aⁿ(x − c). The observed value is F(c) and the
noise standard deviation is aⁿ/√w. Thus the omitted log likelihood is
−w(x − c)²/2 plus a constant. The exact posterior mean is wc/(2+w)
and variance is 1/(2+w), for every simulator cost. The runner checks
this calibration numerically before sampling. Zero steps still incur
the async task and observation. This synthetic scalar experiment isolates
CPU cost and force quality. It does not cover nonlinear feedback, large
world state, external I/O or multidimensional geometry.

| Omitted observation | w | c | Share of posterior precision |
|---|---:|---:|---:|
| Weak | 0.125 | 0.5 | 5.9% |
| Moderate | 2 | 0.5 | 50% |
| Strong | 18 | 0.5 | 90% |
| Conflicting | 2 | 2 | 50% |

The conflicting case shifts the posterior mean two posterior standard
deviations from the local mode. The moderate case shifts it by half a
standard deviation at the same precision.

## Protocol

* The baseline uses Foerster's Gaussian random-walk MH with scale 2.4
  times the exact posterior standard deviation. This gives MH information
  usually unavailable to a user. Both HMC variants use identity mass and
  six leapfrog steps. The step sizes are 0.18 and 0.05. The first travels
  close to a quarter period of the local Gaussian, the second tests shorter
  moves. Both use full trace acceptance.
* All methods replay from x. The runner asserts one prefix execution per
  chain and one simulator call per transition plus one for initialization.
  The counters exclude calibration calls. Acceptance is estimated from
  changes of x between consecutive retained draws within each chain.
* Four sequential chains use seeds 704–707, with 250 discarded transitions
  and 1,500 retained draws each. Equal seeds across costs deliberately
  couple the chains. Do not pool cost levels as independent replications.
* Rotating method order and alternating fixture order reduce JVM warmup
  effects. Five preliminary chains warm the implementation. Elapsed time
  covers world setup, sampling including burn-in, sample extraction and
  cleanup. It excludes process startup, planning, initial Raster compilation
  and report generation. Equal layouts share compiled code. Each fixture
  has its own binding. Timings are a single local run and include JVM noise.
* The reporter checks the full grid, chain shapes, finite draws, replay
  counters and step sizes. It reports ArviZ rank-normalized R-hat, bulk
  and tail ESS. The status is `check` for R-hat ≥ 1.01, either ESS below
  400, or absolute error above four Monte Carlo standard errors for the
  mean or the second moment about the exact mean. These are screening
  rules. The CSV includes flagged rows to expose mixing failures.

The [recorded results](suffix-results.csv) used Foerster 12d4eed,
foerster-raster 2516602 plus this harness, Raster cc83c092, JDK 25,
NumPy 2.5.5 and ArviZ 0.23.4 on an Intel i7-8700K. The first three
costs ran together in the REPL. The 131,072-step extension ran as a
separate warmed batch in that JVM. The default command runs the whole
grid together, so chain order and timings will differ.

## Findings

Across 192 chains and 336,192 simulator calls, each chain executed its
prefix once and its suffix once per transition plus initialization.
Bulk ESS per 1,000 simulator calls stayed constant across the four costs
to reporting precision. Relative speed changed because the cost of the
force mattered less as simulator time increased.

| Case | MH ESS/1k calls | Partial HMC ESS/1k calls | HMC / MH ESS/s at 0 steps | At 131,072 steps |
|---|---:|---:|---:|---:|
| Weak | 155 | 731 | 3.08× | 4.55× |
| Moderate | 195 | 502 | 1.37× | 2.29× |
| Strong | 205 | 224 | 0.54× | 1.04× |
| Conflicting | 221 | 67 | 0.16× | 0.27× |

The strong case is close to a tie at the highest cost. The conflicting
case is a failed mixing diagnostic for partial HMC, with tail ESS 322.
Treat its rate as indicative only. All tuned MH cells passed the screen.
The short trajectory failed in three of four cases, including the weak
case with 99% acceptance and only 47 effective samples per 1,000 calls.
In total 16 of 48 cells were flagged. The four costs share seeds, so
these are four flagged method/case combinations repeated at each cost.

The moderate and conflicting targets have the same curvature. A rule
based only on missing precision or simulator cost would miss the loss
from shifting the posterior away from the local mode. A useful next
experiment would compare both kernels during discarded warmup and then
freeze the selected kernel before retained sampling.
