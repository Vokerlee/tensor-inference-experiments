# Packet address observations and same-code ambiguity

A single signed sum over the even and odd lanes of a physical packet
distinguishes all ten previously saved A8 GEMM same-code alternatives
at the 27-group layout. Its signal overlaps a refinement of those
groups. Subtracting the existing group projection gives the additional
direction conditioned on their sums. This replay compares that fixed
parity bit, a static bit per packet chosen by residual trace decrease,
a coordinate search initialized at that choice which minimizes the
maximum residual eigenvalue, and parity sums inside each group. It
keeps the existing signed layout, operands, scales and receiver
tolerances. The input observation is a sum over signed residuals
in the integer lattice of the captured encoding.

## Paired A8 outcomes

All 48 GEMM reference comparisons pass 1/64 relative RMS. The original
27 group sums certify five using either the packed integer bound or
the numeric conditional ellipsoid. Each added observation leaves
that count at five. The single-packet contrast can still be defeated
by coupled integer reflections across two groups. They preserve the
two original sums, the extra packet moment, the exact packet energy,
signed source extrema, exponent, decoded values and nearest-even
codes. Unlike a within-group reflection, this move can exchange
residual energy between groups. The observer retains packet energy.

| Observer after the 27-group layout | Observed linear values | Old witness pairs distinguished | Rows with a new opposite-accuracy pair |
| --- | ---: | ---: | ---: |
| Fixed parity | 30 | 10/10 | 4/48 |
| Trace-selected bit | 30 | 10/10 | 3/48 |
| Spectral coordinate search | 30 | 10/10 | 3/48 |
| Parity inside each group | 54 | 10/10 | 1/48 |

The constructive search uses twelve rounds and preserves all
observations for each saved pair. These counts are lower bounds on
found ambiguous inputs in this finite search. Base witnesses come
from the parent archive. No new base search was performed.

SANA A8 fragments use a relative RMS budget of 1/16 at the spatial
readout and at a diagnostic horizontal difference. In the latter,
the true pass counts are 44/48 for implicit im2col and 46/48 for
Winograd. The numerical conditional ellipsoid passes 25 and 35 with
the base layout, and 25 and 38 with the trace-selected address bit.
The packed integer scores for the same two routes move from 20 and
30 to 6 and 30. A tighter observation class can coincide with a weaker
particular sufficient test after its coefficients are recompiled.
A controller that evaluates both sound criteria accepts their union
and incurs both checks when needed. Wan temporal difference samples
have two direct and four Winograd actual passes out of six at 1/16.
None pass the tested certificates.

These results concern given matrix or diagnostic readouts. The static
bit table, exact projection scale and packed sufficient test have
different costs. In the declared serialized GEMM service model at
1/64, the baseline wide path totals 288 ticks and the 27-group
integer test totals 930 or 546 at 512 or 2,048 evaluation slots per
tick. Adding one parity contrast per packet gives 1,026 or 594.
These are model ticks. SANA fragments do not cover a full hardware
panel, so the replay reports their numerical results without timing.

## Reproduction

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50030181816)
completed 49,155 exact controls, 199 geometries and 5,040 evaluated
rows. The [index](index.json) binds 96 frozen source and input objects
and all three attempts. The first attempt failed while restoring
physical packet boundaries from archived flat group lists. The two
successful attempts agree on all overlapping aggregate decisions
and every overlapping row's base arithmetic and packed admission.
