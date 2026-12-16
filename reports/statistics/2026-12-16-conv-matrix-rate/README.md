# Hardware convolution crossover under matrix service scaling

The comparison uses the [matched fused convolution](../2026-12-16-conv-matched-fusion/README.md)
and [split Winograd operand lifetimes](../2026-12-16-conv-prepared-residency/README.md).
Both paths compute the same two horizontal contrasts of a dense
stride-one 3×3 convolution on the shared INT8 source. The direct
implicit im2col path fuses the contrast in its weights. The local
Winograd inverse retains twelve relevant planes. It uses either
exact BF16 operands throughout or the archived peak guard with
exact INT8 conversion for eligible planes. The latter uses a
one-tick modeled observer tapping the existing prepared write and
holds its mask fixed throughout the rate sweep. The shared source
encoding has its own approximation error, common to the paths.

Each path receives 20,480 bytes of modeled operand capacity and a
separate 10,240-byte result arena. Direct uses five 4,096-byte raw
slots. Winograd uses two raw and two 6,144-byte prepared slots.
Both preserve their original modeled raw acquisition time of 32
ticks per tile and the 256-byte link token every two ticks. The
lending calendars, prepared read and write service, converter, and
local FP32 vector operations keep their original rates. The
experiment sweeps ten matrix issue durations from 0.4 to 12 base
ticks against the original four ticks. The integer event model
uses ten subticks per base tick, including for all fixed delays.
The cohorts are four tiles each from SANA and LTX activation
captures with their existing synthetic filters. The tiles do not
model cross-tile spatial bank reuse or actual target bank addresses.

## Rate-dependent ranking

Across 160 point comparisons, direct wins 88, Winograd wins 32,
and 40 tie at a verified common bound. For the wide Winograd path,
direct wins at every sampled issue duration through 3 ticks. The
paths tie at every sampled duration from 4 ticks upward. Both wide
paths use 96 physical matrix issues per four tiles in this fused
geometry.

For the narrow Winograd path, the ranking reverses in all eight
cohort, port and calendar combinations. Direct wins at every
sampled issue duration through 4 ticks and narrow Winograd wins
at every sampled duration from 5 ticks upward. For SANA with the
512-byte-per-tick prepared port and the FFFFR calendar, the narrow
path uses 49 issues, with 47 planes issued once instead of twice.
The periods below are in base ticks per four tiles. Intervals enclose
the optimum between a compulsory lower bound and an attainable
period under the modeled calendar.

| Matrix issue duration | Direct | Wide Winograd | Narrow Winograd |
| ---: | ---: | ---: | ---: |
| 0.4 | 224 | 304 | 411–412 |
| 0.8 | 224 | 304 | 411–412 |
| 3 | 288 | 304 | 411–412 |
| 4 | 384 | 384 | 411–412 |
| 5 | 480 | 480 | 411–413⅓ |
| 6 | 576 | 576 | 411–420 |

At 0.4 and 0.8 ticks per issue, direct attains the 224-tick
shared-link work floor. Wide Winograd is limited by preparation and
its written representation. Narrow Winograd has a 411-tick cycle
floor in the same example, independent of matrix issue time at
these points. At the original four ticks the simple maximum of
serialized stage work predicts a Winograd win (304 versus 384)
while the cycle bound proves the opposite (411 versus 384).
This reversal relative to that work-only predictor occurs in all
eight narrow comparisons at four ticks. The work predictor
ignores dependencies between format decisions, packing, reads,
and credit release.

The audit records a lower-bound line for each verified cycle as
an affine function of matrix issue duration. A witness at a slower
issue rate remains attainable at faster rates if completion can
be held to the original schedule. Combining upper witnesses at
one endpoint with lower bounds at the other certifies 72 adjacent
rate intervals for direct and 24 for Winograd. The other 48
intervals lack a strict ordering from that test. All eight narrow
crossovers remain bracketed between 4 and 5 ticks. This is a
conditional hardware path-choice result for a matched
matrix/vector graph with finite buffers. A forced greedy arbiter
without completion throttling requires its own witness at an
unsampled rate.

The [hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49817582556)
checks 100 graphs, 200 periodic schedules and 129,600 dependency
inequalities. The [archive index](index.json) binds the retained
inputs, traces and source. Rate scaling isolates matrix service
time. It leaves out any new optical I/O, weight programming,
physical clock crossing, chip latency, energy, or task accuracy.
