# Shared contributions across low-bit receiver casts

Two receiving arms see fixed contributions `a` and `b` and a shared
unresolved term `t`. The observed value is the difference of the rounded
arms, with or without ReLU after each cast. Under separate casts, cancelling
`t` in real arithmetic does not establish cancellation at the rounded cut.
For example, nearest-even rounding on the unit grid gives a difference of
1 between `t+1` and `t` at `t=0` or `t=1`, and a difference of 2 at
`t=1/2`.

The audit merges the two sequences of rounding thresholds over a closed
interval for `t`. It checks tie values and the adjacent open cells that
intersect the interval. This yields the exact extrema of the difference
under the declared interval and fixed scales. A nearest lattice point to
their midpoint minimizes worst absolute error at that output. The
independent-arm baseline also chooses the minimax midpoint, but from the
range obtained by subtracting the separate rounding intervals. The
zero-fill comparison uses the joint range for certification and substitutes
zero for the unissued contribution when producing the result.

## Archived operands and numerical scope

The replay uses 20 spatial tiles and N128 panels from operators 0, 1 and 39
of the LTX archive. This is 5,120 horizontal-pair lane instances per
format. It reads stored FP32 Winograd plane products and bias, reconstructs
their exact dyadic linear contributions, and inserts the declared saturating
nearest-even INT4 or E2M1 casts on both arms before the difference. One
power-of-two scale per tile and panel is determined by the resolved
noncommon contribution. The four unresolved planes are enclosed by their
per-panel extrema. These extrema are taken from the archive and are
retrospective. The experiment establishes the strength of the continuation
test given those intervals. A hardware application needs a separate way to
establish the intervals before issuing the omitted work.

The code checks 1,026 exact controls against an independent nearest-code
enumeration including threshold ties, clipping, and both readouts. At each
sampled reveal depth, the verified joint range contains the archived
reference to which the stated omission bound applies. All fully revealed
rows pass exact continuation checks.

## Omitting unresolved planes

Each entry counts the panels out of 20 that meet an absolute tolerance
of two output lattice units across all lanes and both spatial rows.
An E2M1 lattice unit is half its external scale. A tolerance in lattice
units is useful for comparing the certificates at the same cast contract.
The physical error budgets and destination scales need separate selection
for a model deployment.

| Format and receiver | Common planes resolved | Separate intervals | Joint range with zero fill | Joint lattice minimax |
| --- | ---: | ---: | ---: | ---: |
| INT4 difference | 0 | 0 | 2 | 6 |
| INT4 difference | 2 | 4 | 9 | 12 |
| INT4 ReLU, then difference | 0 | 0 | 0 | 4 |
| INT4 ReLU, then difference | 2 | 4 | 10 | 11 |
| E2M1 difference | 0 | 0 | 0 | 0 |
| E2M1 difference | 2 | 3 | 3 | 8 |
| E2M1 ReLU, then difference | 0 | 0 | 0 | 0 |
| E2M1 ReLU, then difference | 2 | 4 | 8 | 8 |

At a zero-error budget, none of the 20 panels is certified to omit a
still-unresolved plane for either tested format and readout. After two
common planes are resolved, individual lanes with a singleton joint range
still number 1,082 to 1,269 out of 5,120, depending on the cast and readout.
Per-lane proof is therefore weaker evidence than whole-panel proof for a
dense issue. Minimax completion improves the worst-case guarantee under
its interval. It can change a particular replay's error in either direction.

## Moving the cast after the linear difference

When only the plain difference is required, the common term cancels before
any cast. The second replay compares casting the two arms against forming
their difference first and casting it once. In both comparisons below the
reference is the exact unrounded difference of the same plane products
and biases. The own-scale variant chooses its power-of-two scale from the
already resolved difference, which is independent of the four common
planes in this arithmetic.

| Format | Cast both arms, then subtract | Subtract, then cast at the original scale | Subtract, then cast at a scale covering the difference |
| --- | ---: | ---: | ---: |
| INT4 | 94.82% | 9.39% | 8.44% |
| E2M1 | 98.53% | 10.61% | 10.61% |

These are pooled relative RMS discrepancies. INT4 has 39 and E2M1 has
37 contrasts outside the code range when the difference uses the original
arm scale, and none when the scale covers the difference. At the original
scale all 20 panels improve for both formats. When the difference chooses
its own covering scale, 17 INT4 and 16 E2M1 panels improve. Choosing a scale
to avoid clipping can coarsen small values. With ReLU on each arm the
unresolved term still matters. The complete cast-before-difference path has
a pooled relative RMS discrepancy of 153.80% for INT4 and 186.21% for E2M1
at this nonlinear readout. Applying a single cast after the plain difference
does not implement that readout.

The magnitude of these discrepancies reflects the deliberately small
differences and the scale policy in this finite diagnostic. The replay
does not establish how often such cuts occur in a live model, the quality
of a complete model, or native Winograd issue savings. A deployment must
account for uses of the individual arms, inverse order and rounding, the
cost of constructing bounds, and the readiness of any direct difference
path at the same graph cut.

## Verification

The [verification record](index.json) binds the [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50179564165),
output and both logs to their 13 frozen sources. The final replay reproduces
all archived gate results from the first run before adding the cast-placement
comparison.
