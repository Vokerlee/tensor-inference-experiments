# Does an early residual update shorten SANA's live state?

The [Wan inverse replay](../2026-12-20-wan-inverse-shared-state/README.md)
replaced two vectors needed by one later subtraction with a
combined state. This comparison tests a different receiver,
the gated residual after the final pointwise projection in
SANA, followed by normalization.

## Readers and arithmetic

The [pinned GLUMBConv and transformer block](https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/transformers/sana_transformer.py#L218-L262)
place the bias-free pointwise projection before one gate and
residual join. The skip feeds the earlier normalization and
the final addition. This graph has no separate consumer of
the raw pointwise output after the join. The skip is known
before the feed-forward projection, but the modeled original
placement leaves it in backing memory until the final return.

Use the same bounded BF16 weight slices, 64 input rows,
ascending-K FP32 recurrence and reference as the
[native feedback replay](../2026-12-20-sana-fc2-feedback-precision/README.md).
The original graph rounds the projection, gate product and
residual to BF16 in sequence. Check merging at either the K8
or K16 boundary. Maintain the ordinary low-precision matrix
feedback until that boundary. Then form the FP32 product of
the projected prefix and gate, add the skip, and carry the
result. Each later independent matrix segment starts from
zero. Its return is multiplied by the same gate and added to
the saved state. No division by the gate or extra matrix
issue is required. The final state is rounded to BF16.
The reassociation also moves the original BF16 roundings.
Evaluate its error at the residual and after the same
non-affine centered normalization diagnostic. The next
block's actual modulation and QKV values are outside this
numerical comparison.

## Calendar

Compare the existing paid 512-row FP16 plan at the same
1.5 MiB result arena and 2 MiB argument arena, with early
and phased QKV. One N128 matrix return is consumed per vector
update. The preexisting two staging slots hold a skip or a
decoded saved value while the matrix result is available.
Use two vector ticks for gate multiplication and addition at
each updated segment, with a sensitivity of one extra tick
for its handoff. The original matrix issues, feedback byte
counts, exact output transfers, RHS use and QKV schedule
remain in the comparison. The chunk-stage extraction
reproduces the original control calendars.

Early use still transfers each skip panel exactly once from
the same memory. The state width is unchanged. Record when
the last skip panel of a row has been read and can logically
retire. A real allocator would need to make the earlier
retired space available to another object before claiming a
capacity benefit. The result SRAM arena is distinct from
the backing memory that holds the skip. Compare final
export and the first QKV-tile deadlines against fixed FP16,
the archived local exception menu and exact placement.

## Results

At a relative allowance of 1/256, fixed projection-side FP16
passes both receivers on all 64 rows. Fused FP32 also passes
through both cut positions and uses wider saved state. Fused
FP16 at K8 fails the residual allowance on four rows and at
K16 on one row. All fused FP16 rows pass it after the declared
normalization. There is no sampled FP16 overflow.

| Saved state | Maximum residual error | Maximum normalized error |
| --- | ---: | ---: |
| Fixed FP16 projection | 0.0695% | 0.0693% |
| K8 or K16 fused FP32 | 0.2896% | 0.2574% |
| K8 fused FP16 | 0.6419% | 0.3494% |
| K16 fused FP16 | 0.6285% | 0.2955% |

At the 900,000-tick first-QKV-tile limit, the quickest
modeled fused plan combines the skip at K16. It reaches the
first tile at 830,046 and completes final Q/K export at
2,863,420 ticks. The fixed FP16 plan reaches 820,155 and
2,843,208. The prior tagged local fallback takes 2,860,287
for final export. Neither fixed nor fused FP16 reaches the
800,000-tick deadline, where the archived exact plan still
satisfies the deadline. The fused times use the same FP16
byte budget and represent a service comparison even when
the stricter residual contract forbids that representation.
Without an early deadline the fastest merged schedule takes
2,654,390 against 2,641,524 for fixed FP16. In the phased
comparison the K16 schedule adds 18,432 vector ticks while
leaving the DMA, result and matrix service totals unchanged.

The same-row backing address check succeeds for all
1,024 rows in both graphs. The produced raw residual can
replace its old skip after that skip's last panel read. A
normalized value still needs a distinct slot because the
raw residual supplies a later skip. In the phased control,
at most 193 old skip slots are between their last read and
new raw write at the same time. Early folding increases
that temporary window to 512 rows, or 1,179,648 B assuming
independently reusable row addresses. It does not reduce
the one-row required backing reservation or the modeled
result SRAM peak. No other consumer of that temporary
backing space is scheduled in the experiment.

These observations select the original projection-side
feedback and same-row skip overwrite for this cut. The
Wan capacity argument applied to two values occupying the
same constrained arena. Moving a SANA value's last read
earlier only exposes temporary backing capacity and does
not remove the result-arena state or the transport.
Reopening the early fold would require a named concurrent
allocation that can use those slots before the residual
overwrites them, at a qualification tolerance that accepts
the folded recurrence.

## Reproduction

Run `python3 scripts/sana_fc2_early_residual.py --output /tmp/sana-fc2-early-residual.json`.
The [native and timing replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50583969569)
and [address-reuse replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50584108771)
agree on the numerical results and overlapping schedules.
The latter produced [result.json](result.json) from
`snapshot/sana-fc2-early-residual-20261220`.
