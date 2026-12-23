# Temporal projection admission on two-frame video decoder cuts

## Decision and prediction before reading the outcomes

Which additional capability is justified after an ordinary compiler can
use the compact state, reuse the repeated temporal edges and defer work
until scale disclosure?

Prediction for the finite schedule defined below. Keeping sums local will
shorten the best ordinary path on both primary cuts. Even with local
retention, simultaneous correction will not strictly improve both primary
cuts over the strongest ordinary menu at the specified frame interval.
A strict improvement on both falsifies the second prediction. Report
individual outcomes including a split. Do not select a different interval,
arithmetic tolerance or input after the result. A control on the paired
device may always decline to use its extra capability.

The [earlier numerical study](../../reports/statistics/2026-12-20-ltx-silu-conv-precision-transfer/README.md)
supplies the input identities. It did not compare these integer schedules.
Use the 256 resolution of each of the two LTX decoder SiLU outputs
(calls 1 and 3, output channels 0 through 127 and 896 through 1023
respectively). Use 128 for a separate size check. These are reused
captures of the same clip, held out from deriving the storage rule.
This tests transfer from a different graph. It cannot establish
independent video quality or native timing.

## Numerical contract

Use the complete archived input patches and the same two bounded,
identity-checked weight slices. Compare integer accumulations exactly.
Read no new model or clip. Use symmetric INT8 weights rounded to nearest
even with a per-output maximum divided by 127. Use one activation step
per spatial window of both input frames. Take the smallest power of two
covering the maximum at code magnitude 126. Use one for an all-zero
window. Compute the early step from the first frame and the final one
from both. A nonzero first frame can serve the fine or twice as large
step from one coarse sum and a ternary correction. Reissue the required
rows for every miss, including a larger step. Zero rows need no repair.
All paths include the same bias and rescaling. Report drift against
the stored native output separately. No quality equivalence to BF16 is
assumed. Missing weights or a mismatch invalidates the numerical check.

The two temporal windows are (first, first, second) and
(first, second, second). Use four distinct temporal products instead
of six. Each frame has two projections, each one over nine spatial
offsets and eight 128-channel blocks. Share the outer temporal products
across output times. Check against direct three-dimensional evaluation.

## Schedule and controls

Count elapsed model ticks from availability of the first frame through
the two output tensors of the chosen N128 panel. The second post-SiLU
frame arrives independently after four vector passes of 128 scalars
per tick over its 1024 channels. This is a fixed hardware hypothesis.
Also identify where the decision changes as disclosure moves. Compare
the same initial weight residency, scale observation, per-panel weight
loading and programming, im2col input service, movement of partials,
selection, repair and final write. Declare all overlaps and bank
assumptions. Require 2 MiB shared argument and 2 MiB result storage,
256 bytes per tick for each port, K128/N128 integer projection with
one row per tick. The parallel update consumes both operands and is
optimistically allowed at the same issue rate. Account for a local
scratch budget of 128 KiB within result storage. Prices are architectural
assumptions, never measurements of the processor.

Compare returning after each K panel with local accumulation. Include
waiting, a fine or coarse prediction with exact selective replay, two
ordinary issues of the same coarse and signed difference operands,
and concurrent issue. Permit partial early work and weight prefetch.
Choose contracts before opening the outcomes. Label any retrospective
minimum over strategies as an oracle. Report a causal policy separately.
A timing improvement obtained only by choosing after disclosure cannot
justify an implementation. Verify live storage and exact replay
independently. Stop after these cases. No sweep of extra models or
masks to rescue a failed prediction.
