# Quantized observer history and a named matrix-feeder score

The fixed exact-probability protocol passed eight tests and an independent audit.
It distinguishes three issues: forgetting an initial scalar-statistic error,
retaining a separate mode bit, and comparing observations on the same logical
input group. The result is a bounded arithmetic example, not established PhD
novelty or an implemented adaptive accelerator.

Canonical source: `cfa7bacf1d7fc683265070b3ff0d2e61ab518a3d`, tag
`research/controller-potential-source-20261213`.
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49060626950).
[Complete evidence and provenance](statistics/2026-12-13-controller-potential/README.md).

## Controller and score contract

The state X and current observation Y are nonnegative integers on one fixed grid.
The update rounds (X+Y)/2. Deterministic alternatives are nearest-even, floor,
ceiling and alternating tie direction. The stochastic alternative uses one fresh
fair bit to choose an adjacent integer at a halfway value. Two executions use
the SAME bit at each paired update. This coupling preserves the declared marginal
laws; it does not assert that a deterministic PRNG is conditionally independent.

The pre-update decision is a common stateless threshold of X. A common per-stage
score has a mode-price gap bounded by W. No independently retained hysteresis,
packing state, mode-dependent clock or different price can be silently omitted.
Input discrepancies must be certified separately; the protocol does not derive
them from small tensor errors or from a neural-quality bound.

## Exact finite checks

| Check | Preserved scope |
|---|---|
| Scalar rounding | All 256 state/input pairs in 0..15, all declared rules and both stochastic outcomes |
| Joint state/input perturbations | All 65,536 quadruples in 0..15, both shared-bit outcomes, complete slack histogram and ordered-row digest |
| Potential and input injection | All integer gaps 0..65,535, exact fractions |
| Probability propagation | 14 prescribed initial gaps, complete laws at steps 0..64 |
| Finite-window alternative | All 4,096 two-window/common-two-input cases over 0..3, complete one-step kernel |
| Evidence corruption | Four expected independent-audit rejections |

For a common observation stream, the state gap D halves exactly when even and
becomes either adjacent half when odd, with equal probability. The expected number
of updates before the states coincide, counting an initial differing stage, is
H(0)=0 and H(d)=k+1+d/2^k for d>0, where k=floor(log2(d)). The independent audit
constructs the table by first-step recurrence, including the H(1) self-loop,
rather than importing that formula.

If the observations differ by e, the sharp uniform one-update injection budget
is B(0)=0 and B(e)=H(e)-1 for e>0. The full small joint domain satisfies the
potential-drift inequality with decrease one at a differing state and injection
B(e). For a stateless common decision and bounded common price gap, the HAND
general derivation converts these budgets into a bound on expected absolute
cumulative score discrepancy. The experiment checks its finite ingredients;
it is not a machine-checked proof for all states, horizons or feedback streams.

For the complete unsigned 16-bit gap table, the maximum initial potential is
589823/32768, below 18 update stages, and the maximum single input-event potential
is 557055/32768, below 17. These numbers concern the mathematical coupling of
controller states. They are neither hardware cycles nor measured energy savings.

## Negative and strong alternative controls

Nearest-even with common input 1 preserves distinct initial states 0 and 2.
Floor and ceiling have corresponding persistent adjacent-state examples. The
nearest-even deadband also occurs with normal BF16 values: common observation
129/128 and initial states 1 and 65/64 stay fixed for eight checked updates.
Thus a contracting real-number recurrence does not establish quantized forgetting.

Alternating tie direction resolves the prescribed constant-input case, but the
retained varying-input trace preserves different states. A two-sample finite
window forgets arbitrary initial windows after two common samples in every
prescribed case. This is a valid deterministic alternative with different state
storage and response; stochastic rounding is not necessary for all designs.

With a common statistic 8 inside the hysteresis band [6,10], opposite retained
mode bits remain opposite. This occurs even though the scalar states already
agree. Resetting only the statistic changes nothing. A full reset every four
updates erases the difference in the tested control, while its transient cost
and quality implications remain unmeasured. Scalar contraction alone therefore
does not certify a hysteretic controller's resource prediction.

## Matrix interface: align the logical group first

The declared LHS interface transfers 256 bytes per native vector: 128 BF16 or
256 FP8 coordinates. For the same source containing 128 ones followed by 128
twos, the first native-vector maximum is 1 in BF16 and 2 in FP8. Identical source
data do not give identical observations when native-vector counters are aligned.

A restricted proposed design instead makes one decision per 256 logical source
coordinates in both formats. One BF16 logical group needs two LHS vectors and
an FP8 group one. The named array-input payload is then 512 versus 256 bytes per
logical row group, so its score has W=256 bytes. This counts only that interface.
Source reads, conversion, RHS traffic, result accumulation, metadata, setup,
buffering and retained control state require additional accounting.

A BF16 source group occupies 512 bytes per row before conversion. Its retention
and RHS staging share the declared 2 MiB argument memory. The 64 MiB general
memory is on-chip; result memory is a separate 2 MiB; the return interface has
128 FP32 scalars. No RHS-port rate, M=128 minimum or stochastic controller ISA
support is inferred from those facts. The example is not an implemented service
schedule or an end-to-end neural experiment.

## Literature boundary and unresolved value

Stochastic rounding, quantized-consensus dynamics, Wasserstein perturbation and
logarithmic fixed-grid hitting estimates are established prior tools. A scalar
constant-input smoother is also a one-dimensional quadratic-descent special case.
The checks do not make those tools novel by renaming the state a range observer.
The concrete research question is whether a controller can be designed and
validated to preserve a useful resource-score contract under paid observations,
different numerical implementations and full decision history.

Strong next comparisons include fixed windows, full resets, residual-based
deterministic controls and conservation of accumulated scores without state
coalescence. The current protocol does not test the last mechanism, neural task
accuracy, mode-switch costs, changing grids, realistic PRNGs or a profitable
acquisition of observer-error bounds. Those are gates before a deployment claim.

Hosted verification used Python 3.12.16 standard library only. Tests used 0.07
CPU / 0.87 wall seconds and 17,048 KiB maximum RSS; the producer used 1.27 CPU /
1.28 wall seconds and 35,824 KiB; the independent audit used 1.33 CPU / 1.34 wall
seconds and 54,152 KiB. These are verification resources. The complete seven-file
capsule is 199,353 bytes. No local numerical run, model download, engine change
or submodule-pin update occurred.
