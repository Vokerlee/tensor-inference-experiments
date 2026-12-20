# When does a fast route have evidence for this execution?

The [current selector](../../../scripts/graph_route_decision.py)
already requires a verified witness. It checks named capacities,
the time of evidence, and output deadlines. This experiment
adds an upstream check for how the evidence is bound and a
model for paying to deliver it. It compares with the existing
selector under its original precondition as well as a scalar
label that omits individual checks.

## Fixed comparisons

- **Finite arithmetic.** Use the [native LTX and controlled SDXL
  word evidence](../2026-12-20-normalization-state-words/README.md).
  Match source, group or position, value version, normalization
  statistics, arithmetic and capture domain before admitting
  evidence. Run independent ablations for wrong position and
  altered BF16 boundaries. The native LTX result covers the
  declared captured words. The SDXL fixture can support a modeled
  comparison but cannot certify native SDXL. Price timing only
  with the separate [banked SDXL schedules](../2026-12-20-sdxl-banked-reconstruction/README.md),
  retaining the fastest feasible static plan and checking the
  Conv1, spatial fence and final deadlines.
- **Evidence delivery.** Reconstruct the common prefix of the
  [split P/V witness](../2026-12-20-attention-common-panel-prefetch/README.md)
  from the archived actions and the original port-transition model.
  The protected refusal is the strongest common static schedule.
  Compare a statically derived binding, a 32 B runtime record on
  a dedicated one-beat channel, and the same record on the atomic
  preparation link after the observation is known. Reserve the
  record with aligned occupancy. Preserve the fixed prefix and
  do not charge the guaranteed static control for unused evidence.
  This tests implementability of one archived conditional witness,
  with no claim over other link schedules or architectures.
- **Reused addresses.** Replay the
  [SANA two-bank residual join](../2026-12-20-sana-residual-bank-last-read/README.md)
  with its original BF16 operands and optimal recorded alias and
  separate calendars. Track the skip version before the result
  overwrites the same word. Introduce a controlled late read of the
  original skip at a selected panel. Keep the same bank service,
  arrival rate, staging and downstream drains. Re-search static
  calendars for both layouts, keeping the read live until it
  actually obtains service. Measure what a stale read would return
  using the first preserved capture. The injected reader is a
  hypothetical graph edit. It does not claim the native block
  has that extra edge.

The useful distinction is whether the evidence is about the value
that the selected schedule will actually consume before its first
divergent operation. On a fully verified static plan its binding
can be discharged at compile time. No dynamic gain is inferred
from repeating a check that a static compiler already performed.
