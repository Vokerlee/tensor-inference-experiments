# Does an existing matrix prefix arrive in time to compress the SANA skip?

The [SANA continuation replay](../2026-12-20-sana-skip-continuation-budget/README.md)
kept the skip raw when the gated projection value was still unknown.
A late oracle compressed the skip at the same finite residual error
allowance. This replay asks if a partial result that the existing
projection would compute anyway gives useful information before the
skip's final read. Only the skip representation can change. Keep the
first, normalization-side use exact.

## Freeze the contract

The native capture contains the skip, the input of the final pointwise
projection, the gate and the native projection result. It does not
contain the earlier LayerNorm statistics or the intermediate depthwise
activations. Therefore use the already scheduled pointwise-projection
feedback at K2,048, after 16 groups of 128, to test a later decision.
The original backing copy predates this observation. The timing check
ends at the earliest final skip read, with the layout decision fixed
for the whole row. It records when all nine prefix panels and the
last load of the remaining LHS data are available. It reproduces
the unchanged 512-row schedule, whose feedback uses FP16. This is
a modeled observation window without encoding operations inserted.

Use blocks 0 and 14 with both captured steps and all 16 rows
per call. Freeze the same K cut, rule and error/format menu before
either block. Replay ascending-K FP32 feedback, then repeat with
the two FP16 feedback saves of the paid 512-row schedule.
Verify the weight identities with the same bounded checkpoint
ranges as the [projection replay](../2026-12-20-sana-fc2-feedback-precision/README.md).
The no-compression receiver rounds the projection, gate product
and skip addition to BF16. For each feedback policy compare
narrowing the skip to its own otherwise identical reference.
The native output is an independent consistency check.

A precompiled suffix weight norm and the current source suffix
norm bound each missing output component by Cauchy–Schwarz. Add
that envelope to the magnitude of the existing partial state and
include FP32 accumulation error in the remaining K terms. The
early, full-projection norm control also allows rounding at any
FP16 feedback writes. Round the projection and gated endpoints
to BF16, take the peak per N128 and round it outward to a fixed
cap. Reuse the finite BF16 continuation bounds for the sum.
Compare with the unrestricted continuation, the same norm bound
without the prefix, exact sums of suffix product magnitudes,
the actual late addend cap and exact late receiver error. The
exact product magnitudes are an offline diagnostic involving an
additional matrix calculation. The deployed rule would require
the already calculated prefix and a suffix norm, never that
additional matrix calculation.

The budget is 1/128 or 1/256 of the BF16 skip norm, as in the
parent replay. Raw, INT8 and INT4 use 256, 160 and 96 aligned
bytes per N128. Capacity-first selection minimizes aligned
payload. A changed row pays a 32-byte descriptor. At K2,048,
rewriting a compressed panel already in backing requires its
original read plus the encoded write and final encoded read.
Before overwrite the original full backing allocation is
still live. No score, clock, metadata or scratch is free in
a deployable schedule. This comparison omits reduction cycles,
decision cycles and the simultaneous old/new allocation. Even
the stated traffic costs are favorable lower estimates.

## Results

The complete prefix of each row is ready at least 40,320 model
ticks before its first original skip read. After also waiting for
the last LHS load, the minimum is 1,280 ticks in all three audited
dispatch orders. The critical order leaves up to 18,647 ticks.
Every one of 1,024 modeled rows has such a window. The timing
replay preserves the original 820,155 first-QKV tick and
2,843,208 final export tick. These intervals are clock slack,
without a promise that the DMA and vector ports are idle in them.
The numerical check uses 64 actual archived rows, rather than
assuming that all rows from the model calendar share their values.

| Block | Skip norm allowance | Prefix with suffix norm | Prefix with exact absolute suffix | Actual late peak | Exact late oracle |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 1/128 | 0/32 | 18/32 | 32/32 | 32/32 |
| 0 | 1/256 | 0/32 | 14/32 | 19/32 | 32/32 |
| 14 | 1/128 | 0/32 | 15/32 | 32/32 | 32/32 |
| 14 | 1/256 | 0/32 | 9/32 | 31/32 | 32/32 |

The cells count rows with a settled capacity saving after the
descriptor. Both feedback variants give identical counts.
The early norm, unrestricted contract and existing raw plan keep
the whole row raw. The offline absolute suffix comparator saves up
to 352 B in block 14 at 1/128. Its support calculation requires
a separate dense operation. The late oracle saves up to 736 B
per row, and even it introduces additional backing traffic.
Once the full BF16 skip has gone to backing, each changed panel
adds an encoded write and read to the original read, before
paying the descriptor. This adds byte work even if a faster
schedule were found to overlap it.

This closes the norm-based prefix rule for this cut and menu.
A timely prefix exists, but its certified continuation is too
wide. The evidence also distinguishes the address problem:
rewriting later cannot remove the prior raw backing requirement.
The fact that exact future information allows a narrower value
does not by itself establish an accelerator optimization.
There is no measurement of final image quality or hardware time.
Further use of this mechanism needs a concrete cheaper suffix
description and a placement that can use the bytes it releases.

## Reproduction

Run `python3 scripts/sana_skip_prefix_window.py --feedback fp32 --output result.json`.
Repeat with `--feedback fp16` for the paid feedback arithmetic and
`--feedback timing` for the independent unchanged calendar replay.
The [FP32 run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50629671297)
used `snapshot/sana-skip-prefix-window-20261220` and produced [fp32.json](fp32.json).
The [FP16 and timing run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50629818821)
used `snapshot/sana-skip-prefix-feedback-20261220` and produced
[fp16.json](fp16.json) and [timing.json](timing.json).
