# Channel and spatial readiness in decoder traces

This audit follows the [first-consumer inventory](../2026-12-16-decoder-receiver-availability)
through recorded view and coordinatewise operations until the first
reduction, next matrix operation, unresolved operation, or mutation on
each branch. It reuses 202 candidate convolution calls from four
captured decoder event graphs. Tensor signatures carry storage, offset,
shape, stride and dtype. A channel axis follows checked permutations,
singleton views, and verified non-channel slices. Unrecognized alias
maps remain unresolved. Side inputs recorded late are kept as a
separate readiness condition. The audit also records a reduction result
that rejoins the original coordinatewise payload on a recognized path.

## Observed dependency grains

| Decoder | Candidate calls | Channel reduction spans more than N128 | Reduction spans multiple positions | Coordinate-local until the observed frontier |
| --- | ---: | ---: | ---: | ---: |
| LTX-Video | 45 | 28 | 0 | 0 |
| SANA Sprint | 25 | 6 | 0 | 10 |
| SDXL | 33 | 0 | 29 | 1 |
| Wan2.2 TI2V | 99 | 87 | 0 | 0 |

An operation on just one reached branch is sufficient to count its call.
The zero in a column means no witness found under these traversal rules.
There are 20, 5, 13 and 48 calls with unresolved exits in model order;
these can overlap the verified categories. Strict coordinate-local
frontiers exclude recorded late side inputs and unresolved exits, and
stop before the next matrix operation. Continuing that matrix operation
can require more state. The trace does not validate any panel-independent
whole-network schedule.

Weighting a call by its full convolution MAC count, calls with a recorded
cross-panel reduction account for 36.98% of covered LTX convolution MACs,
25.24% of SANA, and 92.00% of Wan. Calls with a reached cross-position
GroupNorm account for 92.79% of SDXL's covered convolution MACs. These
figures describe calls with one or more witnessed branches. They do not
measure the fractions of all values, device runtime or energy affected.
The six Wan 2D calls with folded temporal or batch sites include that
recorded leading dimension in the MAC count.

## Scheduling implications and exact examples

- LTX call 0, `decoder.conv_in.conv`, has output `1 × 1024 × 3 × 8 × 8`.
  A moved channel axis is cast and squared before event 31 takes a mean
  over all 1024 channels at each position. The result is shifted by epsilon
  and passed through reciprocal square root. It rejoins the original
  payload at multiply event 34. This is the call used in the
  [panel-local weight reuse study](../2026-12-16-conv-panel-lifetime).
  Its actual early normalization path has a channel barrier. The
  panel-ready projection in that study cannot be applied directly to
  this path. Before the eighth N128 panel, explicit FP32 staging would
  retain up to 3,584 bytes per position for the first seven panels.
- Wan channel reductions are recognized through norm, clamp, broadcast
  and division. The observed denominator rejoin means that computing a
  norm incrementally does not discharge the numerator lifetime.
- SDXL GroupNorm can fit its channel group within one N128 panel yet
  couple all spatial positions of that group. For example, an observed
  group of 16 channels at 128 by 128 has a full FP32 payload of 1 MiB;
  at 19 calls a reached group's full FP32 size exceeds 2 MiB. This count
  is a materialized group size. A physical implementation may replay,
  compress, or schedule a different cut.

The [archived successful job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49705212642)
checks the same cuts with a signature-indexed worklist and the same
coordinate-transfer rules, including LTX, SDXL and Wan anchors. The
[first job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49705080852)
stopped on a batch-one assertion in convolution work accounting. The
corrected run handles the recorded Wan leading dimension and leaves
all dependency rules and inputs unchanged. Both logs are retained.
