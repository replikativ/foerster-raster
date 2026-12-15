# Primitive residuals for ordered scans

Run from foerster-raster with the local ordered IR checkout available.

```sh
bash experiments/foerster_raster/numerical/ordered.sh -m foerster-raster.numerical.scan-tape-bench
```

This is an opt-in experiment. The regular adapter still asks Raster to
differentiate a loop. Here the adapter uses the same verified scan layout
and prior kernels but generates a pair of JVM loops from scalar operations.
It instantiates Raster's scalar gradient templates, walks their bindings
backward from the state and parameter gradients, and saves each required
per-step value in a separate double array. Parameters remain available
throughout. The backward loop accumulates scalar adjoints. There is no
replay of the simulator, input reads, random choices or handler code.

For the driven system, the saved values are the old position and velocity,
the standardized residual and its divisor. These cost 32 bytes per step.
This still grows linearly with trajectory length. Each invocation owns its
arrays. An empty trajectory omits the scan and only evaluates the priors.

The benchmark checks both full scores and gradients against independent
forward sensitivities at six lengths and four parameter settings. A second
scan exercises a nonlinear denominator, log and an unused coordinate
against the interpreter and central differences. The timing includes both
priors and the scan, excludes compilation and binding, warms each backend
500 times per length, then alternates their order over 21 batches of 20.
Allocation counts cover the calling thread only. Short runs are especially
sensitive to JIT compilation. This measures joint evaluation, not sampling.

## Boundary for production

Keep this emitter experimental. It assumes fixed-width dense doubles,
constant initial conditions, finite intermediates and the stock scalar
templates. It does not support softplus, arbitrary exits, parameterized
initial conditions or missing cotangents. In particular, a zero adjoint
times an infinite partial can produce NaN even when an unused derivative
should be absent. The experiment changes loop lowering, scalar dispatch
and residual storage together. It cannot attribute the speedup to tape
storage alone.

A production pass belongs in Raster after activity analysis and before
closure materialization. Represent the step as one simultaneous state
transition with a vector cotangent. Derive residuals by liveness on the
typed pullback, preserve inactive paths and project parameter gradients
once. Check trip count, exit, mutation, alias and type evidence before
selecting storage. Keep the existing pullback whenever proof is missing.
Foerster supplies verified region semantics and ordering. Spindel retains
control over every suspension and effect outside those regions.

The paired run in [scan-tape-results.csv](scan-tape-results.csv) used JDK 25, Raster 26e3a571 and Foerster 5338dfa.

## Constraints for the Raster AD cleanup

Two source AD experiments separate forward sharing from reverse fusion.
The first invariant is observable even for a loop whose score is otherwise
unchanged. With two active carries and one shared counter increment, two
iterations must give two increments. At x = 2, starting both carries at x
and adding x times the incremented counter to each yields value 16 and
derivative 8. Running the prelude once per active carry gives 24 and 12.
Keep one checked forward region and project its outputs separately when
the existing parameter addition order is required.

The experimental joint pullback (local Raster commit d601a4ce) passed the
driven simulator checks during development, but failed Raster's
`residual-condition-projection-does-not-change-adjoint-fold-order` test.
The nested step contributes +1e16 and -1e16 to a parameter that already
has an adjoint of 1. Adding those contributions in order loses the 1.
Combining them before adding to the incoming adjoint retains it. Both
expressions agree over real numbers. Raster's existing order requires
the first answer. An ordinary relative tolerance on well-conditioned
simulations will miss this change.

For a typed implementation, evaluate the state transition once and
make the incoming parameter adjoints available to the reverse sweep.
Preserve the ordered contribution sequence across nested steps, including
shared intermediate values. Test the existing cancellation case before
admitting any fused schedule. Separately test a zero-trip loop, repeated
pullback seeds, an input overwritten after the forward pass, two results
aliasing one value, and a terminal expression with observable effects.

For Foerster, track three separate outcomes on held-out model families.
Check ordered traces and scores first, then the fraction of work handled
by the numerical backend, then posterior accuracy and effective samples
per second including warmup. A faster isolated gradient establishes only
the cost of an evaluation. A fair inference comparison must also count
how many evaluations the sampler needs.
