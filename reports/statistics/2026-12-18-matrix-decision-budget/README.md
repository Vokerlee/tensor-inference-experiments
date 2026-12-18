# Does knowing matrix error interactions change a storage decision?

One archived ConvNeXt V2 Tiny FC2 operand has 9,216 rows of length 768
and 128 receiving lanes. The [capture](../2026-12-04-spatial-cohort-capacity)
is reused. This is a retrospective linear consumer check. Neither the
row grids nor the packets constitute independent model samples.
The reference is the BF16-rounded activation times the fixed W8 bank in
decoded real arithmetic. The same bias cancels. All squared errors use
integer arithmetic on the recorded dyadic lattice. No hardware throughput,
downstream tolerance, task accuracy or training claim follows.

## Fixed payload

The [first replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50297861277)
uses uniform six bits and every permutation of 5/6/7 and 4/6/8 on
three K256 groups. All payloads use 576 bytes before metadata.
The static allocation minimizing total squared error on the first
48 rows is uniform six. The other grid removes the two shared indices
from 385 equally spaced indices. Lower ratios are better.

| Selection rule | SSE / uniform, 48 | SSE / uniform, 383 | Worse rows / 383 |
|---|---:|---:|---:|
| Uniform or fitted static | 1 | 1 | 0 |
| Activation residual energy | 0.91978 | 0.93942 | 87 |
| Weight-column energy diagonal | 0.90721 | 0.93476 | 89 |
| Diagonal plus absolute cross terms | 0.90797 | 0.93610 | 95 |
| Diagonal plus signed cross terms | 0.91028 | 0.93537 | 88 |
| Exact separate block energies | 0.89093 | 0.90162 | 45 |
| Exact combined output | 0.86908 | 0.86792 | 0 |

For block residuals e_i and output maps A_i the interaction
is twice e_iᵀ A_iᵀ A_j e_j. The sparse score retains only the 16
largest absolute coefficients per block pair, with signs, and a
diagonal approximation within blocks. The absolute control uses the
same entries. Neither improves aggregate error over the diagonal here.
The gap between exact separated and combined choices isolates the
benefit of ranking with interaction given exact local energies. Both
are diagnostic oracles. The sparse score is a heuristic, not a bound.
Per-row residual evaluation at five widths and 48 cross terms per
candidate, stored indices and coefficients are not free. The first
replay checks the squared-norm expansion for each candidate and the
winning contraction against a direct concatenated product.

## Aligned packet experiment

The [packet replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50298379997)
examines the first 512 contiguous rows as 64 packets of eight.
The long menu above is joined by every 4–8-bit triple summing to
17 bits per three groups. With equal counts of short rows, choose
each row's best short and long alternatives under a score, then
assign the short slots to the smallest differences. This minimizes
that additive score by pairwise exchange. No matrix product is needed
for the source score. The range score sums squared power-of-two
steps. The weighted version multiplies each step square by the
corresponding weight block's squared Frobenius norm. Fixed assigns
the first three slots. Smaller total output SSE ratios are better.

| Score | No short rows | Three fixed | Three by difference | Packets worse than uniform after selection / 64 |
|---|---:|---:|---:|---:|
| Range | 0.97540 | 1.13460 | 1.10466 | 60 |
| Weighted range | 0.93686 | 1.11483 | 1.07375 | 55 |
| Source energy | 0.92349 | 1.10455 | 1.05647 | 51 |
| Exact output oracle | 0.85526 | 1.02773 | 0.95558 | 17 |

At 64-byte packet alignment the uniform layout takes 4,672 bytes
including 24 one-byte scales. Three short rows take 4,544 bytes
including scales and five bytes of mode tags. The best feasible
score tested here increases aggregate error. The oracle benefit is
insufficient evidence for adopting this layout.

## One deferred row

The [one-slot replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50298649355)
compares the first 512 rows with the next 512 of the same capture.
Keep the row with smallest short-minus-long score so far, commit the
other to long, and finish the retained row as short. This matches the
sorted choice including ties in every tested packet. The code checks
index assignments, not a byte encoder. The 4,576-byte payload leaves
32 bytes for scales, tags and eight three-bit row indices in 4,608
bytes. Row permutation is legal only with a compatible consumer or
paid restoration. One additional raw BF16 row costs 1,536 bytes.
If that scratch shares the same resource, 24 resident packets just
offset it at 64 bytes saved each, ignoring other overhead. A fixed
first slot needs no such selection buffer.

| Rule | First half SSE ratio | Second half SSE ratio | Worse packets in each half / 64 |
|---|---:|---:|---|
| Uniform K256, 4,672 bytes | 1 | 1 | 0, 0 |
| Weighted range, first | 0.98766 | 0.99410 | 31, 32 |
| Weighted range, deferred | 0.98270 | 0.98085 | 32, 28 |
| Source energy, first | 0.97619 | 0.98996 | 30, 31 |
| Source energy, deferred | 0.96286 | 0.97749 | 23, 29 |
| Exact deferred oracle | 0.88036 | 0.88036 | 1, 1 |
| Uniform K128, 4,672 bytes | 0.69486 | 0.68821 | 0, 0 |

K128 here means an activation scale group, not a different matrix
shape. Finer activation scales leave W8 unchanged. The large improvement
at equal baseline line count motivates a matched 4,608-byte control.

## Equal aligned storage control

The [matched replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50298935958)
holds 4,608 bytes fixed. K128 uses 48 one-byte activation scales and
45 six-bit groups plus three five-bit groups. Rows 0, 3 and 6 use
one short group at columns 0, 2 and 4 respectively, shifted cyclically
by the rotation. Positions are fixed, requiring no mode tags. The
rotation-zero prediction was frozen before this run, after inspecting
the finer uniform result. Neither half is an untouched validation set.

| Rotation | SSE / one-slot K256 oracle, first 512 | Next 512 | Packets strictly better / 64, first and next |
|---|---:|---:|---|
| 0 | 0.90757 | 0.91826 | 49, 54 |
| 1 | 0.99039 | 0.98820 | 33, 37 |
| 2 | 0.92083 | 0.92272 | 46, 51 |
| 3 | 0.99447 | 0.98694 | 33, 36 |
| 4 | 0.89996 | 0.90108 | 51, 51 |
| 5 | 1.00121 | 0.97303 | 32, 39 |

The primary static alternative beats even perfect information for the
specified one-short K256 menu in aggregate on both halves. This rules
out closing this gap by improving only that selector. Rotation five
reverses the comparison on the first half. Different scale granularity
can require extra partial sums, shifts or decoding work. Equal aligned
bytes do not imply equal execution costs. This comparison does not
cover every K256 format, other consumers or full-model accuracy.

## Reproduction

Use CPython 3.12.16 and the tracked input paths in
data/learned-column-observer-20261216/protocol.json. From the repository
root with an empty output directory run

```sh
dir=reports/statistics/2026-12-18-matrix-decision-budget
python scripts/audit_fixed_budget_interactions.py results/budget/grid.json
python scripts/audit_packed_matrix_allocation.py results/budget/packets.json
PYTHONPATH=scripts python "$dir/one_slot.py" results/budget/slot.json
PYTHONPATH=scripts python "$dir/equal_bytes.py" results/budget/matched.json
```

The matched replay uses frozen slot.zip. Compare regenerated slot.json
with report.json inside that archive before reusing the reference.
Each zip holds the corresponding report.json. Restore the job log with
`python scripts/research_log_archive.py restore "$dir/slot-log.json.gz" "$dir/slot.zip" /tmp/slot.log`
and substitute the other stems as needed. The [failed second run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50298267042)
materialized the full capture and exceeded the hosted memory limit.
Its log is kept separately. Later runs use contiguous prefixes.
