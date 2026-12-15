# Choosing a fixed kernel for an asynchronous simulator

Run from the Foerster ordered IR checkout with sibling Raster, partial-cps
and foerster-raster checkouts, JDK 25 and Python with NumPy, SciPy and
ArviZ. The recorded experiment used the merged partial-cps #4 source
(e0b951b) and Raster cc83c092. Timings and selections vary across runs.

```sh
mkdir -p target
N=../foerster-raster/experiments/foerster_raster/numerical
export FOERSTER=$PWD PARTIAL_CPS=../partial-cps
bash "$N/ordered.sh" -m foerster-raster.numerical.warmup-bench
python -B "$N/warmup_report.py" target/warmup.tsv
bash "$N/ordered.sh" -m foerster-raster.numerical.warmup-bench followup
python -B "$N/warmup_report.py" target/warmup-followup.tsv followup
python -B "$N/test_warmup_report.py"
```

## Model and moves

Independent standard normals x and z each have a local observation of
zero with unit noise. Their local forces are −2x and −2z. The downstream
task runs 2,048 damped steps starting at g = ax² + bx + cz. Transforming
the reading and noise by the affine simulator gives the equivalent
likelihood y ~ Normal(g, sd). The five scenarios vary these coefficients,
the reading and noise. Conditional Gaussian integration over z and
numerical quadrature over x supply independent reference moments.

Each sweep updates x then z. Compare Gaussian random walks with scales
1.4 (mh) and 0.55 (small) to partial HMC with step size 0.18 and three
(short) or six (long) steps. Raster prepares local forces. Spindel handles
the awaits. The full replay score includes the remote observation.
Assert one prefix start per chain and one simulator call at initialization
plus one per proposal, including rejected proposals.

## Protocol and interpretation

Warm the first case twice per candidate. For each case use seeds 31–34,
96 burn-in sweeps and 320 pilot draws per chain. Rank by the lowest
batch-means ESS/s for either coordinate or its centered square, using
batches of 16. Freeze the choice before evaluating every candidate with
seeds 801–804, 200 burn-in sweeps and 1,000 retained draws per chain.
Rotate candidate order. Sum sequential chain times including burn-in,
excluding initial compilation. The including_pilots column also charges
all candidate pilot times, excluding selector bookkeeping.

[warmup-results.csv](warmup-results.csv) reports minimum ArviZ bulk ESS
across both coordinates and squared deviations from reference means.
Require bulk and coordinate tail ESS at least 400, worst R-hat below
1.01 and agreement within four estimated Monte Carlo standard errors
for both means, second moments, cross moment and positive-x probability.
These screens cannot prove convergence.

The chosen kernel led on raw ESS/s in three of five scenarios. The curved
case illustrates noisy selection. The small walk achieved 111 ESS/s
against 164 for the larger walk. No candidate passed all checks on the
ridge or curve. [warmup-followup.csv](warmup-followup.csv) reruns only
the recorded small walk decisions with seeds 901–904, 500 burn-in sweeps
and 4,000 retained draws per chain. Both passed. This checks longer
sampling without retuning or establishing which alternative would win.
Pilot cost and weak mixing on ridges argue for testing joint proposals
and smaller pilot budgets before enabling automatic selection.
