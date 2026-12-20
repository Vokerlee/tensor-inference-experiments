# Does an exact cohort boundary survive the next SANA QKV?

The [SANA resource replay](../2026-12-20-sana-feedback-resource-sensitivity/README.md)
showed how a small FP32 spill moves from 341 to 342 rows per
cohort and eliminates a cohort at the standalone projection.
It also found a faster layer finish with 256-byte feedback
under an unverified numerical contract. This comparison joins
those producer choices to the
[archived LayerNorm-to-QKV receiver](../2026-12-20-sana-native-receiver/README.md).
The boundary ends with Q/K normalization and export, before
the global score contraction.

## Shared resources and orders

Use 1.5 MiB of result memory, 2 MiB of argument memory, one
matrix context, 32 B/tick DMA and 256 B/tick result and RHS
service. Give each producer the same eager LayerNorm and
modulation, raw residual backing for its later skip, and
two- and sixteen-row stream quotas. Either export all
normalized rows or retain the largest compatible prefix.
Reserve the producer results, normalized prefix and bridge
slots at the same time. If an exact plan's result reservation
would overflow with the consumer slots, reprice its FP32
spill at the smaller shared allocation. Keep the corresponding
half-width plan's one extra conversion tick per N128 feedback
transfer. This remains a resource counterfactual.

The candidate orders are the best raw windowed, complete-K
and panel-backing controls from the previous test, the 341
and 342 row boundaries at the same K window, and the 512-row
plan with either exact overflow or paid narrow feedback.
Every legal order receives the same retention and dispatch
menus.

One schedule consumes QKV after the producer phase. The
alternative pauses the producer after its first completed
cohort to compute all 27 Q/K/V N128 panels for the first
128 rows. It retains any already pinned producer RHS blocks.
This can reduce the number of QKV panels staged together.
The producer resumes only after that tile retires. The
weights-major final phase still fetches every QKV weight
panel for the remaining rows. The added weight traffic,
shared vector and result service, operand staging and
finite output buffering are charged. The switch is between
cohorts with no open producer accumulator. The cut does not
grant a second concurrent matrix engine.

An additional exact storage control recycles the normalized
prefix addresses used by the early tile. If that path completes
before the producer resumes, rows of later cohorts can use
the same slots. The early and subsequent live prefixes each
respect the original slot quota. Rows that were already
exported before the early tile cannot be retrospectively
retained. Charges for the stores and the subsequent QKV reads
follow the chosen address assignments.

Measure the first complete QKV tile and the final Q/K export.
The original first-tile deadlines are 900,000, 1,100,000
and 1,300,000 model ticks. The tighter 650,000 and 800,000
tick comparisons are diagnostics between the observed early
release regimes. Report the fastest feasible last result
among plans meeting each deadline. This comparison prices the
native dependency pattern and its archived shapes. It tests
neither accelerator timing nor a narrow-feedback accuracy bound.

## Completion through the receiver

The fastest tested phased exact schedule uses the 256-row
cohort and completes in 2,821,080 model ticks. The phased
512-row plan with paid narrow feedback finishes in 2,641,524
ticks, a difference of 179,556. Those are feasible schedules
within the selected menu. The narrow plan's accuracy remains
unverified.

The paired eight-K-block 341 and 342 row plans finish in
3,034,051 and 2,834,312 ticks in their best phased schedules.
The difference of 199,739 survives the downstream stage.
At quota two, the exact spill traffic is 55,296 and 73,728 B,
respectively. Both plans now reserve the downstream bridge
slots in the same 1.5 MiB. The best exact 512-row overflow
takes 2,982,961 ticks. The exact 256-row phase therefore leads
the exact 342-row phase by 13,232 ticks, even though the
342-row path improved the isolated producer comparison.
The feasible retained-normalized prefix affects this choice.

## Release deadline and buffer reuse

| First-QKV-tile deadline | Best exact final export | Best final export including narrow feedback |
| ---: | ---: | ---: |
| 650,000 or 800,000 | 3,020,680 | 3,020,680 |
| 900,000, 1,100,000 or 1,300,000 | 3,020,680 | 2,843,208 |
| No first-tile deadline | 2,821,080 | 2,641,524 |

With an early tile, the exact 256-row plan reaches it at
639,554 ticks. The best deadline-satisfying 512-row narrow
plan reaches it at 820,155 ticks. The fastest tile of any
tested candidate is delivered in 576,094 ticks by the exact
complete-K plan, which completes the full cut later at
3,675,090 ticks. Thus the same two metrics can prefer
different producer orders at the same memory budget.

For the matched early 256-row plan, reusing the 128 retired
rows' addresses increases the number of retained normalized
rows over the run from 154 to 282, with the same simultaneous
reservation. It removes 1,474,560 B of QKV rereads and changes
the end from 3,068,936 to 3,020,680 ticks, with the same first
tile time. The weight traffic is still 15,925,248 B because
early and final phases each fetch the QKV inventory. Reuse
cannot remove that extra fetch in the tested schedules.

## Reproduction

Run `python3 scripts/sana_cohort_qkv_release.py --output /tmp/sana-cohort-qkv-release.json`.
The [initial replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50577148334)
and the [reuse replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50577299582)
preserve [the candidates and deadlines](result.json). The latter
reproduces the schedules without recycling and is pinned at
`snapshot/sana-cohort-qkv-release-20261220`.
