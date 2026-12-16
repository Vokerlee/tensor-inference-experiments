# Streaming exponent proposals and safe subset selection

The [source reuse replay](../2026-12-17-source-reuse-observer)
reduced 72 im2col packets to 24 different source vectors. This
experiment retains its archived ingress releases, matrix issues,
spatial readout and common BF16 fallback. It replaces the
whole-source scratch reduction with word jobs that accumulate
residual moments while the source arrives. It tests the LTX-128/9
and LTX-256/9 activation captures with the same four synthetic
filter families. The scope is im2col. Winograd's unequal signed
source views would need a separate front end for their transformed
operands.

## Observation and commitment

The first nonzero fragment batch sets the smallest dyadic scale
covering that batch. The observer accumulates signed and absolute
residual sums for one, two or four consecutive scales, starting
at that exponent. Its descriptor is ready when the last input
and its word projections have arrived. Rejected scales, an
out-of-range final exponent, or arithmetic overflow cause the
affected choice to use the wide route. The source reference
moments are shared across scale proposals. All data needed by the
certificate and its schedule must be available by a predetermined
decision boundary. If the boundary is missed, the BF16 fallback
still has its recorded preparation and issue history.

Each word job reads 32 activation values. A scalar unit services
one projection per job. A paired unit shares an integer quotient
and remainder across two adjacent exponent proposals. If
`|x| = q Δ + r`, with `0 <= r < Δ`, then the fine quotient uses
nearest-even on `q + r/Δ`. The coarser quotient uses
`p = floor(q/2)` and increments it if `q` is odd and either
`r > 0` or `p` is odd. Both decisions use the original input
remainder. Both residual reductions and their accumulator
updates still have to be performed. The replay has 903 exact
dyadic rounding controls and one explicit out-of-bank control.

The queued ingress uses a fragment store when a projection
cannot run at arrival. The forwarded ingress adds one register
stage and can combine up to four same-source updates in one
cycle at the relevant accumulator. It prices the register
lifetimes and tracks any writes and subsequent reads on the
fragment store. A no-spill schedule under this model still pays
for pipeline storage, residual arithmetic, fan-in and descriptor
movement.

## Admitting a subset after observing more scales

The decision can check all supported packets together or consider
nested masks. Each nested mask admits only source groups up to a
specified observed exponent growth. Receiver state has three
shared fields per coordinate for reference bounds and absolute
source mass. Each growth cohort contributes two residual endpoints
and extra absolute mass. This shares the reference work across
candidates while preserving their signed interval checks. Two
cohorts require 1,152 bytes for those fields in the two tiles,
and the model reserves 1,280 bytes for the certificate state.
Each additional candidate receives a finalization tick. The
selector can use a certified subset even if admitting the entire
supported set exceeds the numerical tolerance.

## Results at the same decision boundary

The following control uses two adjacent scales, four paired
word-projection units, two packet-certificate updates per tick,
and decision tick 145. The acceptance tolerance is 1/32
(3.125%) of the positive-filter sum readout peak. The wide
reference sends 36,864 packed bytes and reaches the spatial
result at tick 217 for either capture.

| Capture | Allowed exponent growth | Narrow packets | Packed LHS input | Spatial result ready | Relative error upper bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| LTX-128/9 | 0 | 14 | 33,280 B | 203 | 2.5903% |
| LTX-128/9 | 1 | 18 | 32,256 B | 199 | 2.9971% |
| LTX-256/9 | 0 | 12 | 33,792 B | 205 | 1.5074% |
| LTX-256/9 | 1 | 18 | 32,256 B | 199 | 3.2103% |

Both candidates are physically feasible under the forwarded
12 KiB control. The wider supported mask is certifiable for
LTX-128/9. For LTX-256/9 its upper bound exceeds the tolerance,
while the smaller mask certifies and preserves a 12-tick modeled
advantage over BF16. A one-scale observer also finds that smaller
mask on this capture when the other source groups fall back.
The important distinction is between a format being observable
under the bank and a group of formats being numerically
admissible at the receiver. The other tested synthetic filter
families and the difference readout lack this certification at
the stated tolerance.

At this same operating point, queued observation writes and
then rereads 5,888 B of fragments on LTX-128/9 and 7,232 B on
LTX-256/9. The forwarded placement uses no fragment-scratch
reads or writes on either capture. It still writes and reads
1,536 B of source descriptors per capture. Its two-candidate
peak capacities are 11,648 B and 11,712 B, versus 12,032 B and
12,224 B with queued observation. Its certified choices are
ready at ticks 125 and 126, respectively. Both use a maximum
same-source fan-in of four and preserve the common prefix
through tick 145. The forwarded job counts are 96 and 120,
representing 144 and 192 scale projections. Multiple paired
word jobs may contribute to a single source accumulator on
the same tick, so four word units are not four scalar adds.

The all-supported two-scale queued control at the first capture
can also reach the chosen deadline with two paired units
and the 18-packet result. Under the same gate the scalar
implementation requires four units in the tested grid to fit
both deadline and volume limits for that choice. This comparison
prices scheduling and unit throughput. It does not equate
a paired unit's area, logic depth, or energy to a scalar unit's.

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49919303004)
checks 5,664 modeled configurations across the two captures.
The [archive index](index.json) preserves the initial queued
control, both nested-state versions, the failed forwarding run
with a missing job-constructor argument, and the corrected
forwarded replay. No native hardware timing, area, energy or
complete neural-network quality was measured.
