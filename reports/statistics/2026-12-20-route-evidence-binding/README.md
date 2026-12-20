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

## Results

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50645071442)
records the [checked decisions](result.json).

**Arithmetic and scope.** Matching the LTX state binding admits
the saved FP32 inverse RMS on all four archived cases. Removing
the source check admits statistics of the next position, with
317,348 changed native words in those cases. Removing the
arithmetic check admits the tested wrong recipes, including
86,803 changed words for the fused affine recipe. Fixture
evidence permits a *conditional* banked SDXL route at both
narrow-DMA quotas. At wider DMA it is rejected by the original
fence deadline. Native SDXL requirements keep the static
alternative at all four profiles because fixture evidence
does not cover native SDXL words. These are input-validation
checks before the existing selector. A fully checked witness
already supplied to that selector gives the same choice.

**Paid evidence delivery.** The split P/V refusal remains
739 model ticks and the accepted route takes 734. Replay
of the common actions puts the atomic fallback transfer on
the preparation link from 33 to 161. Observation is ready at
130. The 32 B record fits at 4,096 B after padding the live
source endpoint to 32 B. It completes at 131 with one beat of
separate service, or at 162 if it must wait for the in-flight
transfer on the same link. The latter misses the first
divergent operation at 161 and keeps the static route. A
compile-time source binding needs no such runtime message.
This applies to the recorded fixed prefix, conditional on
the specified record release, transfer and readout service.

**Reused storage.** Original alias and separate plans both
take 32 ticks, with 5,632 and 10,240 B respectively. The
injected original-skip reads arrive at the recorded overwrite
tick or one tick later for three distinct panels. Reading the
reused address after the original write returns a different
value in all 128 BF16 lanes of each checked panel. The recorded
alias plan is therefore invalid under this changed dependency.
Reoptimization with that additional read finds 33–34 tick
alias plans in four cases at no more than 5,632 B and no alias
calendar in the two earlier-panel cases with the later
release. The separate-address menu attains 32 ticks in all
six cases at 10,240 B. None of the tested reoptimized plans
meets both 5,632 B and 32 ticks. This result is for the fixed
arrivals, static striping, and exhaustive event orders inside
that menu. Alternative partial copies or a new staging path
are outside the search.

The evidence binding makes the precondition of the earlier
selector executable and exposes a cost if a runtime message
carries it. It produces no demonstrated new speedup over the
previously verified witnesses. For a known source and epoch,
compile-time binding remains the zero-extra-transfer case.

To reproduce, run
`python3 scripts/route_evidence_binding.py --output result.json`.
