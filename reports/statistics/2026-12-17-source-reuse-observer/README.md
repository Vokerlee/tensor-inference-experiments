# Reusing a precision observation across overlapping windows

This replay keeps the two adjacent convolution tiles, source bank
placement, wide anchor, deadline, and fallback from the
[observer staging experiment](../2026-12-17-observer-staging-cost).
It tests a grouped observer on the same captured activations and
synthetic filters. A view is identified by its raw word addresses,
signs, and common preparation semantics. Global sign reversal allows
reuse with signed moments negated when the preparation and quantizer
are symmetric. The replay verifies repeated views on the paired
captures before sharing their records.

| Lowering | Matrix input packets | Raw word uses | Distinct supports | Distinct signed views, up to global sign |
| --- | ---: | ---: | ---: | ---: |
| im2col | 72 | 576 | 24 | 24 |
| Winograd | 32 | 1,024 | 18 | 32 |

Both paths use 192 unique raw words. The im2col views are copies
of only 24 source vectors. The Winograd path can reuse raw data
movement, but the coincident supports include different signed
transforms. The numeric observer in this replay does not treat
their output statistics as interchangeable.

## An exact storage-independent bank check

For a fixed ordinary gather and a single observation deadline, a
cache read has a release given by its raw-word arrival. Per bank,
each release-time suffix must have at least as many unreserved
slots as mandatory reads. Placing the reads in reverse order of
release in the latest available positions constructs an exact
per-bank witness when these inequalities hold. This check grants
arbitrary order to the extra reads. Aggregate arbitration and
later observer service are then checked on each recorded witness.
The hosted checker compares the demand test to 432 exhaustive
three-word cases.

At the tick-145 decision boundary, an occurrence-by-occurrence
extra gather of all 72 im2col packets fails with one read slot
per bank. One cut on bank 3 has 72 reads with release at or after
tick 50 and only 52 available slots before tick 145. This
obstruction already holds with free arithmetic and unlimited
observer scratch. Coalescing identical source vectors reduces the
extra reads from 576 to 192 words and admits a one-port schedule.
Granting a tap of every already scheduled wide gather leaves 48
additional words for the pure bank feasibility check at tick 145.
An earlier constructive schedule uses 56 additional words so the
summaries can also finish and fan their contributions out in time.
A separate ingress placement observes cache fills and performs no
additional cache reads.

## Full witness and observer traffic

The replay forms one summary per distinct source, prices its
ordered packet updates, and preserves both the ordinary preparation
launches and matrix issue history before the decision. An already
launched wide preparation cannot be retargeted. The wide fallback
remains feasible under the same capacity and port constraints.
At the tick-145 decision, 18 later packets can change to INT8 in
the positive LTX-128/9 sum case. The all-BF16 spatial deadline is
217 and the compact schedule finishes at 199. Array input traffic
changes from 36,864 to 32,256 bytes.

The table holds one bank read per tick, eight aggregate cache reads,
two certificate packet updates per tick, 64 bytes per live source
record and 1,024 bytes of aggregation state. Both placements use
the same numerical certificate, preserve both branches at a 12 KiB
capacity, and finish at the same tick.

| Observation feed | Peak shared capacity | Extra 64-byte cache reads | Fragment scratch writes and reads, each |
| --- | ---: | ---: | ---: |
| Tap ordinary gathers plus early reads for missing words | 11,520 B | 56 | 3,392 B |
| Tap incoming cache fills | 11,648 B | 0 | 6,528 B |

Each route also writes and reads 1,536 bytes of source summary
records on its observer path. Fragments arriving at their reduction
cycle bypass scratch. Earlier fragments stay live until the source
summary is produced. Thus eliminating extra cache reads still
increases observer-local scratch traffic. Holding other modeled
costs equal, the ingress route saves memory energy relative to
the gather-tap route if 3,136 additional scratch-write bytes and
3,136 additional scratch-read bytes together cost less than the
3,584 cache-read bytes it avoids. The 4,608 bytes saved on the
array feed are the same in both routes.

## Bounded numerical state

The refined replay constructs each source's signed and absolute
moments once and caches the result. Each packet applies its own
static weight ranges to the shared source record. A fixed
dyadic interval grid rounds every per-packet contribution outward.
Five bounded fields per coordinate hold reference endpoints,
residual endpoints and an absolute term-mass bound. That last
field prices no access to the realized matrix result. For at
most 18 rounded FP32 adds, the receiver allowance uses 36 times
the sum of the FP32 unit roundoff times absolute mass and one
half-subnormal unit. Any interval accumulator overflow rejects
the candidate. The supported grids have ample exponent headroom
from FP32 overflow because of the signed 32-bit accumulator cap.

For the accepted im2col case, the shared source moments use up
to 24 bits after removing a common binary exponent. The 32-bit
receiver fields occupy 640 bytes in these two tiles. The
(2^{-16}) grid certifies the sum at 2.9971% against a 3.125%
tolerance. The same candidate is not certified for the
difference. Using a finer unit can overflow the fixed width.
The recorded 1,024-byte state allocation covers the scalar
accumulators with space for control state. Operation rates and
dedicated scratch bandwidth remain hardware design parameters.

As a prospective scratch reduction, the replay also checks a
speculative bank of power-of-two scales anchored at the first
fragment's observed maximum. It independently accumulates
residual statistics for each candidate and uses the one selected
by the full source maximum. The two-scale bank reproduces the
right moments for the selected sources of the tested im2col
witness; one scale fails. A source from the other capture grows
by two exponent steps, so two candidates cannot cover arbitrary
sources. This bank is a numerical coverage check. It has not
replaced the stored-fragment traffic in the scheduled witness.

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49916892575)
and [archive index](index.json) preserve the fixed schedules, port
certificates, exact-readout checks and earlier successful controls.
Times and traffic are modeled for captured activation inputs and
synthetic filters with the declared dyadic coefficient arithmetic.
