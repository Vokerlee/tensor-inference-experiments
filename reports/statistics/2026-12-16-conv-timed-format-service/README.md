# Timed feeder conversion for matched convolution tiles

This experiment replays 64 matched INT8 convolution tiles at
ordinary ReLU tolerance 1/64. It takes the [shared, independent,
joint and conversion-frontier direct masks](../2026-12-16-conv-conversion-frontier)
and the [best certified Winograd prefixes](../2026-12-16-conv-shared-spatial-residual).
The direct path preserves its fixed per-case persistent capacity
and minimum-call narrow retention. Numeric admissibility has already
been verified for these masks. The timed model charges availability
of the source, conversion, matrix, return and receiver services.

Direct uses a site-major copy order and one lockstep source bank
read at each source's first use. Sources are either warm or are
written in row-major order every other slot with a shared bank port
or one read and one write port. Winograd first reads the complete
tile using the same read rule, pays a tile-atomic input transform,
and admits 16 plane reductions in a fixed order. The exact-wide
controls require two logical K128 issues per wide copy or plane.
Each narrow copy or plane uses one conditional K256 issue.
Direct returns four completed spatial vectors. For Winograd the
external inverse waits for 16 FP32 returns and produces the four
spatial vectors for the receiver.

Conversion jobs are ordered by the cut that accepts the record.
They are released at source arrival and can begin ahead of their
use. One of H slots is reserved from launch to commit, including
in-flight work. Initiation interval and latency are distinct.
The LHS and matrix issue are one combined service. Return and ReLU
are separate, with two slots per FP32 vector on the return stage
and one slot per spatial vector at the receiver. Neither path is
asserted to run this pipeline on a particular chip. Raw, prepared
and result storage for the tile-atomic Winograd path and temporary
converter/ingress storage are distinct modeled reservations.
Time does not charge selection, scale observation, weight
programming or later raw-cache read conflicts.

## Results

Across 9,216 matched tile and service settings, using the fastest
of six fixed im2col masks in each:

| Earliest last receiver output | Settings |
| --- | ---: |
| Implicit im2col | 3,058 |
| Winograd F(2,3) | 6,072 |
| Tie | 86 |

These settings repeat the same tile traces under different service
conditions and give no model-wide frequency estimate. In 1,492
settings the shared im2col mask completes sooner than the
independent issue optimum despite requiring more issues. Switching
from the independent im2col mask to the best checked im2col mask
strictly reverses the path comparison in 289 settings. The joint
mask at the shared conversion budget is faster than shared in
720 settings and ties elsewhere in this grid.

For an INT8 positive-filter SANA case, with warm source data,
converter latency eight, initiation interval two, a single staging
slot and one modeled slot per matrix issue, the independent mask
uses 56 issues and 12 conversions and finishes at slot 148.
The shared mask uses 64 issues and two conversions and finishes
at slot 99. The certified Winograd prefix finishes at 79, with
eight input-transform slots and 12 inverse slots.

A matched LTX example shows a path reversal. At converter latency
four, initiation interval one, one slot of converter staging,
two slots per issue and streamed dual-port banks, independent
im2col uses 38 matrix issues and finishes at slot 156.
The two-additional-issue frontier mask uses 40 and finishes at
152. Winograd uses 20 and finishes at 154 with transform and
inverse costs of 32 and 24 slots. The two direct masks have 15
and 13 conversions respectively. The model's first receiver
output is at 67 for both direct masks and 151 for Winograd.

With those service parameters held fixed across the 64 pairs,
one to four converter staging slots changes Winograd wins from
43 to 57, with direct wins changing from 19 to four. This is a
relative service effect. More staging cannot worsen either
path's earliest schedule at its fixed order. The changed ranking
comes from unequal gains, including the tile-atomic availability
of Winograd preparations. No physical cycles or energy are
measured here.

## Verification

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49730018261)
checks all 64 frozen masks, independent direct retention
optimality and conversion deadlines. A separate verifier builds
a precedence graph for each timed schedule and uses a
topological evaluation rather than the producer's chronological
cut recurrence. The [indexed archive](index.json) contains every
schedule's reported results, the parameter aggregates and the
original compressed job log.
