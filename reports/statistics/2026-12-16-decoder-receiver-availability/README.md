# Receiver availability at decoder convolution boundaries

This audit reuses the four archived decoder event graphs with recorded literal
operator options. For each existing convolution candidate, it takes call
start as the point where a lowering or precision choice is committed. It follows
output storage through view aliases and exact clones to the first material
consumers on each branch. The retained records contain the operator, literal
options, side operand storage and producer event. A side input is late when
its storage is created at or after the commit point in the recorded order.

| Decoder | Candidate calls | Consumer boundaries | Calls with a late side input |
| --- | ---: | ---: | ---: |
| LTX-Video | 45 | 67 | 21 |
| SANA-Sprint | 25 | 33 | 14 |
| SDXL | 33 | 36 | 4 |
| Wan2.2 | 99 | 147 | 55 |
| Total | 202 | 283 | 94 |

The audit identifies nine immediate SiLU boundaries in SANA, 18 GroupNorm
boundaries in SDXL, and 45 vector norm and 45 division boundaries in Wan.
For example, the first Wan convolution output is used both by a vector norm
and by a division. The denominator passes through a clamp and view after the
norm. The graph exposes the family of operations before the array issues the
convolution. The realized denominator depends on its output.

An independent event-order replay checked every retained boundary and rejected
three corrupted inventories. The method is conservative at possible mutations
and reports tensor availability in the recorded order. Producer events can be
late due to that schedule or because of an actual data dependence. The count
does not identify the portion that can be moved earlier or the cost of doing so.
The traces contain shapes and operator options; actual activation margins,
normalization statistics and quality require other evidence. Call counts do
not weight work by size and are not measurements of hardware cost.

The [verification record](index.json) binds the source and retained records to
the [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49674759948).
