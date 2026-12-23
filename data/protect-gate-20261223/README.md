# Selection before a shared projection

Use the [existing arithmetic and captured inputs](../../reports/statistics/2026-12-20-sana-fc2-feedback-precision/README.md)
and [G64 storage](../../reports/2026-12-09-glu-storage-residency.md).
For both archived stages of blocks 0 and 14 retain one of 45 groups
as BF16. Others use the existing signed byte code. Align channels
back into their original positions before the ascending FP32 sum.

Predictions before checking the results:

- The gate-aware choice from the most exposed output coordinate will
  achieve the full one-group affine minimax bound on at least one of
  the four calls. Check the exact value and the sufficient dominance
  test separately. Compare against a compile-time optimum for equal
  unit gains and against leaving the natural last group intact.
- A tighter equal-radius guarantee will not consistently improve the
  actual rounded residual. Reject deploying the short rule for observed
  accuracy unless it strictly lowers total residual SSE versus both
  fixed choices separately in every call and does not increase the
  worst row-relative error after centered normalization in any call.
  Report disagreements and the all-byte baseline even on rejection.

This is a fixed test of a mechanism on development geometry. No
additional block, width, retraining, threshold selection or new capture.
Compute per-call metrics and per-row comparisons, including a control
that uses the full gate-dependent sensitivity table. An unavailable
weight slice or identity mismatch blocks the check. Fetch only the
two original pinned BF16 tensors through validated ranges.
