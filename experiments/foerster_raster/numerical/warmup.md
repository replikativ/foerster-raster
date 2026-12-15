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

## Two-stage screening with a joint walk

Use the same environment and working directory as above.

```sh
bash "$N/ordered.sh" -m foerster-raster.numerical.shortlist-bench
python -B "$N/shortlist_report.py" target/shortlist.tsv
bash "$N/ordered.sh" -e "(require '[foerster-raster.numerical.shortlist-bench :as b]) (b/followup) (shutdown-agents)"
python -B "$N/shortlist_report.py" target/shortlist-followup.tsv followup
```

Two larger-walk chains (seeds 41–42, 64 burn-in and 128 retained pilot
sweeps each) fit a fixed covariance with 5% diagonal shrinkage and
2.38²/2 scaling. The joint candidate draws one centered Gaussian increment
per iteration and uses the same draw for both sites in a single replay.
This is a custom kernel for this specific fixed address set. Its symmetry
argument requires both sites to be reached and updated. The simulator
runs 1,201 times per evaluation chain for this kernel and 2,401 times
for each of the four coordinate kernels.

Screen all five on seeds 43–44 (48 burn-in, 96 draws, batch size 8).
Re-evaluate the best two on seeds 45–46 (64 burn-in, 192 draws, batch
size 16). Freeze the winner and evaluate each candidate on seeds
1001–1004 with the original evaluation lengths. Pilot time includes
training and both rounds of chain execution. The algorithm spends 2,848
pilot sweeps per case versus 6,656 previously. Work per sweep differs.
Wall times across separate runs also reflect machine load and JVM state.

[Results](shortlist-results.csv) show the joint walk leading on the
ridge at 204 ESS/s versus 64 for the fastest coordinate candidate.
All five missed diagnostics on this ridge at the short budget. Only
the weak and shifted winners cleared every screen. On the curve the
confirmation round favored the joint walk over six-step HMC, which
subsequently passed at 234 ESS/s. On the two-well model six-step HMC
was eliminated early despite passing the held-out checks.

[Longer runs](shortlist-followup.csv) repeat the three flagged winners
with the recorded covariance matrices or walk scale. Use seeds 1101–1104
with 500 burn-in and 4,000 retained sweeps. All three passed. These are
new draws with no further selection. They do not rank the other kernels
at the longer budget. Keep convergence checks separate from selection.
