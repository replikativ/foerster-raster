# Inferred groups on asynchronous models

Use the JDK 25, sibling checkouts and Python environment in [warmup.md](warmup.md).
Run from the ordered IR Foerster checkout.

```sh
mkdir -p target
N=../foerster-raster/experiments/foerster_raster/numerical
export FOERSTER=$PWD PARTIAL_CPS=../partial-cps
bash "$N/ordered.sh" -m foerster-raster.numerical.group-bench
python -B "$N/group_report.py" target/groups.tsv
bash "$N/ordered.sh" -m foerster-raster.numerical.group-bench followup
python -B "$N/group_report.py" target/groups-followup.tsv followup
python -B "$N/test_group_report.py"
```

## Targets

Both models run a separate asynchronous prefix and a downstream
2,048-step damped simulator. The reading and noise use the same affine
calibration as the earlier warmup experiments. The effective targets are

- **Hierarchy** — m is standard normal. Four children are independent
  conditionally on m with mean m and standard deviation 0.35. Observe
  their average at 1 with noise 0.7. Condition the joint Gaussian
  analytically to obtain the posterior mean and covariance.
- **Shell** — eight independent standard normals. Observe their squared
  norm at 8 with noise 2. Integrate the chi-square density times the
  likelihood over squared radius. Symmetry gives mean zero and isotropic
  covariance. The model has nonlinear dependence despite zero correlations.

The driver checks that discovery returns one group matching the model's
output order. The scalar baseline sweeps all coordinates at scales 0.55
and 1.4 respectively. Fit covariance on separate scalar sweeps (seeds
51–54, 100 burn-in and 300 retained per chain). Compare a diagonal and
a full joint proposal using the exact same marginal variances. Both use
one simulator replay per iteration. Scalar sweeps use five or eight.
Check prefix and simulator invocation counts on every chain.

## Measurement

[Main runs](group-results.csv) use seeds 1201–1204, 300 burn-in and
2,000 retained sweeps. Each arm has its own warmup and rotates order.
Time includes chain setup, burn-in, sampling and cleanup. The including_fit
column also charges the training chains to each joint method. It excludes
compilation, matrix construction and analysis. The main runs used a
Normal-only eligibility check. The follow-up uses the general real-support
check, which recognizes the same groups here.

Monitor every coordinate, centered square and squared distance from the
reference mean. Require minimum bulk and tail ESS of 400, maximum R-hat
below 1.01, and all empirical means and centered second moments (including
cross terms) within four estimated Monte Carlo standard errors. The rate
uses the weakest bulk ESS. A flagged estimate is provisional.

[Longer runs](group-followup.csv) repeat the full covariance method with
the same training seeds and fresh evaluation seeds 1301–1304, 800 burn-in
and 8,000 retained sweeps per chain. These runs check mixing, without
ranking alternatives at the larger budget. Single-machine timings can
vary with concurrent work.

The hierarchy shows a large advantage for the full covariance proposal
over the equally expensive diagonal proposal, although all three short
runs missed the diagnostic thresholds. The longer full run reached 1,787
bulk ESS and R-hat 1.00391. On the shell only scalar sweeps passed the
short screen. Longer joint sampling barely passed at R-hat 1.009998.
Treat the shell as a counterexample to making joint moves the default.
