# Joint gradients and asynchronous replay

Use the same sibling checkouts, JDK 25 and Python environment as
[the group experiment](groups.md). Recorded versions were Raster cc83c092,
partial-cps a3524c8, Julia 1.11.6 with the Foerster comparison manifest
(Gen 0.4.8), and PyMC 5.28.4. The Python environment also needs NumPy,
SciPy and ArviZ. Run from the Foerster ordered IR checkout.

```sh
mkdir -p target/geometry
N=../foerster-raster/experiments/foerster_raster/numerical
export FOERSTER=$PWD PARTIAL_CPS=../partial-cps OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash "$N/ordered.sh" -m foerster-raster.numerical.geometry-bench
bash "$N/ordered.sh" -m foerster-raster.numerical.geometry-bench snapshot
julia --project=experiments/comparison/gen -e 'using Pkg; Pkg.instantiate()'
julia --threads=1 --project=experiments/comparison/gen "$N/geometry_gen.jl"
python -B "$N/geometry_pymc.py"
python -B "$N/geometry_report.py" target/geometry/{foerster,snapshot,gen,pymc}.tsv
python -B "$N/test_geometry_report.py"
```

## What is measured

Use the same five-dimensional hierarchy and eight-dimensional shell and
the same independent posterior checks as [before](groups.md). The
simulator is affine in its starting state. Applying its slope to the
sensor noise and its response to the reading makes the likelihood
equivalent to a direct observation of the initial state up to a constant.
This is a benchmark-specific analytical reduction supplied by hand.

- Foerster local uses Raster reverse AD on the discovered prior region.
  Full uses an explicit auxiliary model with the reduced observation in
  its gradient. Both score the original async model by replay and check
  one prefix start and 2,301 simulator calls per chain.
- The ordinary Foerster backend compiles a series of reductions. The
  snapshot variant freezes the columns of up to 16 singleton reductions
  into one ordered expression, limited to 512 input nodes. Each new
  dataset needs a new snapshot. Both forces are checked against central
  finite differences. Snapshot also runs a reduced arm with the simulator
  removed from acceptance to match the Gen and PyMC workload.
- Gen runs dynamic-trace HMC. Gen and Foerster use identity mass, 9 steps
  of 0.18 for hierarchy and 8 steps of 0.17 for shell. PyMC uses native
  NUTS with target acceptance 0.85. Its diagnostic column reports
  divergences. Neither other system runs the simulator. The comparison
  on the reduced target measures inference efficiency. It cannot rank
  the three runtimes on asynchronous work.

Each arm runs four sequential chains with 300 discarded iterations and
2,000 retained. Gen and Foerster use seeds 1401–1404. PyMC generates
four streams from seed 1401, with the TSV seed field indexing chains.
The timer includes warmup or tuning. PyMC records total sample-call
time divided equally among chains. Rates divide the lowest bulk ESS by
the sum of the four times. Setup times differ in scope. Foerster includes
both force preparations, Gen times a 400-step warmup with JIT, and PyMC
times model and step construction. None includes process startup.
The host was shared, a JVM profile overlapped part of the snapshot
hierarchy run, and PyTensor warned that it could not link BLAS. Treat
single-run timing differences as directional.

## Interpretation

All 14 rows in [the results](geometry-results.csv) cleared the screens.
The maximum absolute difference across the 16 paired full-simulator
chains between the ordinary series and snapshot backend was 1.34e-15
or less. Snapshot full and reduced draws matched exactly for each seed.
Exact pairing is an observation about these runs, not a general guarantee
of reverse AD across floating-point rewrites.

For the original asynchronous tasks, the snapshot full force reached 234
and 259 ESS/s versus 113 and 126 with local gradients. The full force
costs extra model knowledge. It does not demonstrate automatic inference
of the simulator derivative. Snapshot preparation took 33 and 44 seconds
for the two pairs of forces. Keep this optional until specialization and
reuse costs are better understood.

On the reduced target Gen achieved about three times Foerster's rate.
A short JFR sample of the snapshot hierarchy showed Raster dispatch under
`aget-grad` (including an array store), Foerster proposal protocol checks,
and Spindel world operations. Profile compiled pullbacks and replay in
isolation before assigning a fraction of the gap to any one subsystem.
