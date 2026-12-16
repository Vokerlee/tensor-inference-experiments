# Attention staging and FP32 return on a shared link

The [operand retention replay](../2026-12-16-operand-retention-contract/README.md)
supplies fixed BF16/FP8 issue partitions and one-panel residency traces
for four queries per head. The inputs cover 12 DINOv3 heads at two
resolutions. For each tested row-credit limit, the two issue orders are
the archived minimum-load order and the fixed grouped interleave.
Each order keeps the previous arithmetic and packet order within a query.
Timing optimization changes only the order of link transfers.

One link tick transfers a 256-byte unit. Preparation costs one unit for
the LHS and another 128 on a miss of the 32 KiB prepared value panel.
One staged issue can wait for matrix service, in addition to the one
retained value panel. Preparation of the next issue starts at or after
the previous issue latches its operands. The matrix service is serial
with duration 4, 64 or 256 ticks per issue. Local FP32 accumulation emits
a single 512-byte vector at the last issue of each query. Its two-unit
return uses the shared link. An output credit remains occupied from the
first matrix start through completion of this transfer. Return order
follows final issue order. Link transfers run without preemption.
These rates and the local accumulation interface are declared model
parameters.

The scheduler finds the earliest completion over merges of the ordered
prepare and return queues for each fixed issue/residency trace. It
keeps nondominated clock labels for link progress, matrix starts and
pending returns. The independent replayer uses a weighted precedence
graph for each retained transfer order. It also enumerates every
queue merge for the 540 short cases and the four fixed issue traces involved in
the two minimum-load counterexamples.

## Timing results

At allowance denominator 128, one retained panel and two unfinished
row credits, individual partitions use 183 issues and 112 panel loads.
A shared partition uses 216 issues and 108 loads. The table sums
the independently timed completions across the twelve heads.

| Matrix ticks per issue | Individual partitions | Shared partition |
| ---: | ---: | ---: |
| 4 | 14,816 | 14,454 |
| 64 | 19,796 | 21,654 |
| 256 | 48,422 | 56,868 |

Panel-load order and finish-time order are opposite in 26 paired
individual/shared comparisons. Separately, comparing fixed grouped
and minimum-load traces for the same partitions yields 34 pairs with
equal load counts and distinct completion times. In two cases the
chosen minimum-load trace is slower than the fixed group trace despite
fewer loads.

For example, the 512-resolution head (5, 0), denominator 64, two
row credits and 256 ticks per matrix issue, uses 20 issues in both
orders. The minimum-load order uses 14 panel loads and completes in
5,253 ticks. The fixed grouped order uses 15 panel loads and completes
in 5,251. The fixed order attains the startup-plus-matrix-plus-final
return floor (129+20	imes256+2). The minimum-load order starts a new
query immediately after an earlier query's final issue, so it must also
wait for a two-tick return to release the next output credit. Full
enumeration verifies both best transfer orders for the two issue traces.
This does not rule out a different issue order with the same minimum
load count and a better finish.

## Lower bounds and verification

For each link job, the relaxed precedence graph gives a lower bound
on its release and on the duration from completion to the terminal
return. The relaxation removes mutual exclusion on the shared link
while retaining queue order, buffer credits and matrix dependencies.
For any nonempty set of link jobs, the earliest release among the jobs
plus their total service plus the smallest remaining tail bounds the
finish. Maximizing over the sets defined by release and tail thresholds
strengthens the pure work floor in all 1,080 cases and certifies the
observed finish in 968. Independent precedence replay checks all
1,080 retained witnesses. Exhaustive checks cover 575,190 short-case
merges and 62,202 additional merges for the counterexamples.

The experiment compares declared rates for a chosen numerical
representation, link and buffering policy. It does not jointly optimize
issue order, precision and timing, model physical chip execution, or
estimate task accuracy or energy. The [first hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49839328563)
verified the scheduling comparison. The [expanded audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49839678649)
adds the bound and exact counterexample checks. The [archive index](index.json)
binds the frozen inputs, schedules and job log.
