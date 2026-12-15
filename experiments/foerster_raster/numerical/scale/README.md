# What costs a row?

These are synthetic CPU diagnostics. Each timed call computes one warm joint
log density and all its first derivatives. The benchmark excludes compilation,
input preparation, binding, and sampling. The CSV reports median microseconds
over 45 batches for the ordered kernels and nine for Marketing and Geo.
Caller bytes come from ThreadMXBean on the JVM thread
running the benchmark. They exclude worker threads and say nothing about
retained memory. The ratio divides JVM time by PyMC time.

[Measured rows](results.csv) include 38 comparisons. All score and gradient checks
passed. The ordered JVM and PyMC timings were collected sequentially with
the timing thread pinned to the same logical CPU. The JVM was already
warm from earlier variants. Marketing and Geo were separate processes.
For golf at 608 observations, the probe reduced caller allocation from
248,184 to 1,320 bytes. At 100k rows, decay and linear already allocated
under 5 KB in the baseline. Their improvements involve avoiding repeated
arithmetic and a second traversal as well as changing representation.

The Marketing and Geo profiles have much more work left. Both default
kernels allocate roughly 10 KB per row. Neither uses the experimental
ordered lowering. In a 20-second snapshot during Geo compilation, all
1,910 sampled stacks passed through Typed Clojure's conditional
proposition analysis. Later stacks included region-copy lowering and
effect analysis. The Geo source expands each group selection into
nested conditionals. Treat compilation and per-row execution as separate
performance targets.

## Workloads

* Linear regression, exponential decay and binomial golf use the ordered
  Foerster adapter. We cycle the final independent likelihood segment,
  including all its data columns. The prior remains unchanged. The 608-row
  golf case uses the large ladder fixture exactly. The other sizes truncate
  or repeat it. We build the PyMC model with the same expanded data.
  This tests the kernel at scale. It does not test constructing a 100k-site
  source graph. Each comparison uses one fixed point.
* Marketing runs the existing staggered Kettle & Pine example at three
  unconstrained points, comparing the AOT block to PyMC-Marketing's audit
  model. 130 weeks is the original fixture. For scaling, repeat or truncate
  raw training inputs, then recompute the lag history continuously.
  The synthetic series has three channels, six lags and 15 parameters.
* Geo uses eight separate histories, two channels, four lags, one control,
  non-centered hierarchical amplitudes and 41 unconstrained parameters.
  Compare Foerster-Marketing's grouped model at two points with a direct
  PyMC graph. Both reset lag histories at panel boundaries. The Python
  graph uses a precomputed lag tensor. This case uses PyMC directly.
  Synthetic scaling data cannot establish posterior recovery.

## Diagnostic lowering

Only the three small parameter models have a probe. It reuses Raster's
private inline step pullback on the final plate, interprets the generated
straight-line scalar bindings, eliminates local tuples and presence checks,
and threads primitive sums through one JVM loop. It moves calculations
independent of varying columns outside the loop. Constant columns are
checked on binding. Priors still run through the existing adapter.

This deliberately narrow test assumes closed finite double operations,
nonempty immutable columns, present scalar cotangents and a unit seed.
It knows the generated forms at the pinned Raster revision, including a
specialized division call and the piecewise implementation of log1pexp.
It has no support for custom dispatch, missing cotangents, indexed updates,
or effects. The order of gradient accumulation may differ.
Keep it out of runtime paths. A production pass belongs in Raster before
helper splitting, with typed operation identities, presence and escape
analysis, proof of replay safety and an unchanged generic fallback.

## Reproduction

Recorded on JDK 25 with Foerster 168f883, Foerster-Raster bd58804,
Raster bd8d04ed and Foerster-Marketing 6214db9. Marketing uses its
published Foerster and bridge dependencies with only Raster overridden.
Use the ladder's Python environment for PY5 and a separate Python 3.12
environment with foerster-marketing/study/requirements.txt for PY6.
Set both variables to absolute interpreter paths. Run from Foerster.

```bash
set -eu
export FOERSTER=$PWD RASTER=$PWD/../raster-ordered-state
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
B=$PWD/experiments/comparison/ladder
N=$PWD/../foerster-raster/experiments/foerster_raster/numerical
S=$N/scale
D=$(mktemp -d)
echo "$D"
mkdir -p target
python3 "$B/fixtures.py" target/ordered-inputs.json
bash "$N/ordered.sh" "$S/score.clj" >"$D/score.log"
PYTHONPATH="$B" "$PY5" -B "$S/score.py" >"$D/p.log"
(
  cd ../foerster-marketing
  for case in marketing geo; do
    clojure -Sdeps "{:deps {org.replikativ/raster {:local/root \"$RASTER\"}}}" \
      -J-Xmx2g -J-XX:MaxMetaspaceSize=768m -J-XX:ActiveProcessorCount=3 \
      -J-Xss8m -J--enable-native-access=ALL-UNNAMED -J--add-modules=jdk.incubator.vector \
      -M:study "$S/$case.clj" >"$D/$case.log"
  done
  PYTHONPATH=$PWD/study "$PY6" -B "$S/marketing.py" >"$D/pm.log"
  "$PY6" -B "$S/geo.py" >"$D/pg.log"
)
(cd "$D" && python3 "$S/report.py" >results.csv)
```

The report checks every score and gradient component with relative tolerance
1e-7 and absolute tolerance 1e-6 before writing rows. Run each system
sequentially on an idle machine for precise comparisons. The recorded
runs shared a workstation with other CPU work. Small differences are
inconclusive.

## Synthetic Marketing pilot

For a separate sampling check, use the study's unchanged staggered fixture
with the pilot profile, two chains, 100 tuning and 100 retained draws per
chain. The sampler runners use different timing boundaries. Foerster
reported 113.09 s of gradient preparation and 163.20 s of sampling.
PyMC-Marketing reported 1.39 s of model construction and 24.21 s for the
fit call with an existing compiler cache. These runs shared CPU resources
with other work. Neither fit qualified for posterior comparison.

| Engine | Max R-hat | Min bulk ESS | Min tail ESS | Depth cap visits | Divergences |
|---|---:|---:|---:|---:|---:|
| Foerster | 1.108 | 17.05 | 21.40 | 190 | 0 |
| PyMC-Marketing | 1.123 | 16.61 | 29.43 | 129 | 0 |

From foerster-marketing with the same environment as above, use fresh
directories for each run.

```bash
F=examples/kettle_and_pine/data/staggered.json
clojure -Sdeps "{:deps {org.replikativ/raster {:local/root \"$RASTER\"}}}" \
  -J-Xmx2g -J-XX:MaxMetaspaceSize=768m -J-XX:ActiveProcessorCount=3 \
  -J-Xss8m -J--enable-native-access=ALL-UNNAMED -J--add-modules=jdk.incubator.vector \
  -M:study -m foerster-study fit "$F" "$D/foerster" pilot
"$PY6" -B study/pymc_model.py "$F" "$D/pymc" --profile pilot
```

In a separate JFR recording of the 1,000-row flat gradient after warmup,
712 execution samples landed directly in one generated helper taking
more than 30 Object arguments. Allocation samples included boxed doubles,
persistent vectors and object arrays under that helper. Sample counts
are evidence for locations only. Byte totals in the CSV come from direct
thread counters. An explicit packed scalar experiment still allocated
about 898 MB at 100k rows versus 951 MB for the default array layout.

## Follow-up experiment with indexed parameters

[Separate results](geo-gather.csv) use the same two points at all three
panel sizes. On the 100k input, replacing group selection with integer
array indices reduced a warm call from 2.916 s to 43.3 ms. The PyMC
reference took 6.15 ms. Caller allocation fell from 1,094 MB to 94 MB.
At 1,040 and 10,000 rows the speedups were 21× and 27×. JVM warmup and
shared CPU load varied across these runs. Avoid extrapolating a single
speedup. All 41 gradient entries and the score matched the PyMC reference
at both points for every size. The largest absolute difference from
the original JVM evaluations was 1.9e-9.

The [experimental patch](geo-gather.patch) uses a long array for panel
IDs and reads intercept, noise and latent offsets directly. It computes
the selected amplitude inside the row instead of evaluating every possible
amplitude and selecting through nested conditionals. Casting the old
double group column to long inside the loop failed reverse admission
with ad-unclosed-lifted-read-index. Integer input makes the gather index
replayable. The two measurements also span Raster's compile-time
region-copy change d027b6a1. These runs do not separate the individual
contributions. The patch only tests the synthetic panel case. Other
consumers of the group buffer, saved layouts, calibration, lift and
prediction paths need separate verification before any release.

To reproduce from foerster-marketing, use Raster d027b6a1 and the same
variables as above. Load the modified source only in a fresh JVM and
keep the checkout and published study inputs unchanged.

```bash
patch -o "$D/indexed.clj" src/org/replikativ/marketing/hierarchy.clj <"$S/geo-gather.patch"
printf '(load-file "%s/indexed.clj")\n(load-file "%s/geo.clj")\n' "$D" "$S" >"$D/run.clj"
clojure -Sdeps "{:deps {org.replikativ/raster {:local/root \"$RASTER\"}}}" \
  -J-Xmx2g -J-XX:MaxMetaspaceSize=768m -J-XX:ActiveProcessorCount=3 \
  -J-Xss8m -J--enable-native-access=ALL-UNNAMED -J--add-modules=jdk.incubator.vector \
  -M:study "$D/run.clj" >"$D/indexed.log"
(cd "$D" && PYTHONPATH="$S" python3 -B -c 'import report
for row in report.check("geo", [1040, 10000, 100000], 41, 2, "indexed.log", "pg.log", ["gather"]):
    print(row)')
```
