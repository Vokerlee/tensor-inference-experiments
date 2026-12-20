# Does a shared residual budget improve SANA skip and feedback formats?

The [SANA partial-result replay](../2026-12-20-sana-skip-prefix-window/README.md)
had a timely but insufficient observer for changing the skip. The
[feedback format menu](../2026-12-20-sana-feedback-format-menu/README.md)
found a static eight-panel INT8 layout with an exact BF16 skip.
This replay changes the two stored representations jointly and
checks whether the shared receiver can use a narrower path than
the strongest existing static schedule.

## Numerical contract and search

Use the same 64 input rows, pinned checkpoint slices and the
existing ascending-K FP32 recurrence. Rounding the state at K1,024
and K2,048 may use FP16 or power-of-two INT8 per N128 feedback panel.
The skip uses BF16, INT8 or INT4. Its first normalization-side
reader still receives exact BF16. The stored copy goes to the final
residual. Check a relative 1/256 error at the BF16 residual and
after centered normalization with the existing epsilon. The
reference uses FP32 feedback, original BF16 operands and the same
two BF16 roundings before the residual result. The normalization is
the existing diagnostic without the following learned modulation.

Search feedback patterns that use at least eight of nine INT8
panels at both saves, matching or improving peak feedback size
from the strongest previously verified fixed menu. Enumerate all
100 patterns for an unchanged skip and all configurations with
one changed skip panel. For the archived fixed eight-panel layout
and the full INT8 feedback layout, additionally enumerate all
19,683 skip masks. This is exhaustive within that union. It does
not enumerate the unrestricted Cartesian product of both masks.
Keep one layout fixed over block 0 and check it on block 14.
Also report the strongest fixed layout fitted to both blocks
and an oracle for each row in the same declared menu.

Compare three criteria using the same two endpoint allowances.
The equal split puts half the allowance on each isolated error;
the flexible split accepts any isolated error pair whose norms
sum to at most the allowance. These comparisons still check
the actual joint error: the finite receiver can introduce an
interaction outside the sum of isolated errors. The shared
criterion uses only the actual joint error. The difference between
equal and flexible split measures tolerance allocation.
Differences from the flexible split capture geometry and finite
receiver effects together. For each retained numerical witness,
directly reconstruct the two isolated outcomes and the joint
outcome. Record the sign of the pre-addition error cross term
to distinguish cancellation from changes due to rounded addition
and normalized readout.

## Numerical results

| Criterion | Any feasible row, at least 8 INT8 panels | Narrowed skip, at least 8 INT8 panels | Any feasible row, all 9 INT8 panels | Narrowed skip, all 9 INT8 panels |
| --- | ---: | ---: | ---: | ---: |
| Equal split | 43 | 40 | 30 | 29 |
| Flexible split | 64 | 52 | 54 | 43 |
| Shared endpoint | 64 | 62 | 54 | 52 |

The shared endpoint permits smaller skip storage on more rows
but does not increase the number with full INT8 feedback.
Every jointly admitted feedback mask is safe on the same row
with the raw BF16 skip. No paired format rescues a feedback
decision that fails by itself in this menu. Conversely, there
are masks that pass both isolated full-budget tests and miss the
joint contract: requiring a real shared endpoint remains
necessary. Both signs of the pre-addition cross term occur among
the selected shared witnesses. Extra admissions cannot all be
attributed to cancellation.

The strongest fixed shared choice uses the original eight INT8
panels and raw skip. The choice fitted to block 0 passes all 32
held rows and is identical to the layout selected across both
blocks. No fixed layout with nine INT8 panels passes all design
rows. Store-and-reload costs are kept distinct from settled
storage capacity. Even with free access to the original skip
stream, no selected compact shared-oracle choice reduces its
byte traffic after charging the aligned format and descriptor.

## Physical replay at the same feedback choices

Repeat the 64 recorded rows in the established 512-row producer
cohorts. Prefer all-nine INT8 in the oracle when legal, then
the best stored skip at that checkpoint coverage. Keep the
chosen feedback recipe identical across the raw and changed
skip cases and price its packed data, scale and flag lines in
the same feedback arena. Reproduce the prior fixed layout's
first QKV and final export ticks. Test free feedback flags
as an oracle and one paid selector tick per vector inquiry.
Neither supplies a causal predictor.

The late skip case reads the original BF16 data from backing,
uses two vector ticks to encode a changed panel, then writes
and rereads it on the same DMA and pays one decode tick.
One 32-byte descriptor per changed row is written and read.
Two reusable 512-byte scratch lines are charged in addition
to the existing feedback reservation. Its original raw
backing peak survives. In a separate optimistic comparison
give the consumer a ready compressed record and no preparation,
rewriting, decoding or descriptor traffic. This tests the
value of a hypothetical source placement and does not provide
that placement on the original timeline.

| Skip route | Selector ticks | Skip DMA bytes | Held normalized rows | First QKV tile | Q/K export |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed eight-panel baseline, raw | 0 | 2,359,296 | 388 | 807,459 | 2,758,267 |
| Shared oracle feedback, raw | 0 | 2,359,296 | 411 | 807,317 | 2,749,885 |
| Shared oracle feedback, already packed skip | 0 | 1,898,496 | 411 | 800,563 | 2,736,028 |
| Shared oracle feedback, late skip recode | 0 | 3,956,736 | 410 | 832,830 | 2,801,770 |
| Shared oracle feedback, raw | 1 | 2,359,296 | 411 | 815,253 | 2,765,757 |
| Shared oracle feedback, already packed skip | 1 | 1,898,496 | 411 | 808,499 | 2,751,900 |
| Shared oracle feedback, late skip recode | 1 | 3,956,736 | 410 | 840,766 | 2,817,642 |

At the same feedback decisions, the late recode adds 51,885
model ticks to final export with either selector cost. The
settled skip allocation would shrink by 430,080 B while the
original peak remains 2,359,296 B and the site cannot release
feedback SRAM. The paid late recode also finishes 59,375 ticks
after the fixed eight-panel baseline. Granting ready compressed
placement trims 13,857 ticks from either matched oracle raw
control. This identifies the preparation and placement problem
that would have to be solved before that gain became realizable.
It is not a reason to implement this late conversion. These
are archive-based simulations of the stated cut and resource
contracts, without chip timing or end-to-end image evaluation.

## Reproduction

Run `python3 scripts/sana_joint_skip_feedback.py --output /tmp/formats.json` with
the pinned NumPy and bounded model weight ranges. The
[numerical run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50630383637)
produced [result.json](result.json) from
`snapshot/sana-joint-skip-feedback-20261220`.

Run `python3 scripts/sana_joint_skip_service.py --formats /tmp/formats.json --output /tmp/service.json`.
The [service run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50630699612)
used `snapshot/sana-joint-skip-service-20261220` and produced
[service.json](service.json).
