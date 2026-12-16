# Source-consistent precision decisions in packed im2col

The direct path executes four windows of a dense 3×3 convolution.
At C256 its 36 input tap packets come from 16 distinct source
positions. Choosing one source position for rounding changes
every copy. It saves one array issue per copy when one conditional
K256 issue replaces two logical K128 issues. Each source position
has one, two or four copies. The same saved SANA and LTX activation
slices, synthetic original filters, covering scales, INT4/INT8
rounding, and receiving ReLU or threshold bias apply as in the
[spatial replay](../2026-12-16-conv-shared-spatial-residual).

The previously archived per-window prefix can choose copies
independently. The source prefix uses the first occurrence of
each source position in that earlier packet order and closes
every decision over all its copies. The exact source optimizer
considers all subsets of the 16 positions. It maximizes saved
issues and then minimizes rounded source count. It uses either
the separate preactivation/signed-interval ReLU guarantee over
32-channel groups or the exact realized ReLU error at the same
tolerance. Both yield linear constraints on the selected
positions. The solver indexes one half of the source subsets by
constraint-coordinate bitsets and evaluates the other half.
The independent checker reconstructs coefficient ranges and
uses a checkerboard partition to exclude better choices.

## Admission results

| Comparison, with the same separate interval certificate | More narrow copies | Fewer narrow copies | Tie |
| --- | ---: | ---: | ---: |
| Shared-source prefix versus independent per-window prefix | 44 | 277 | 703 |
| Optimal shared-source subset versus independent per-window prefix | 132 | 187 | 705 |

The 1,024 settings repeat 128 cases across both receivers and
four tolerances. The exact certified shared subset improves its
own shared prefix in 166 settings. The exact realized shared
subset improves the previous realized per-window prefix in 371
and is worse in 19. These families differ in order and copy
consistency. The per-window reference here only explores its
fixed order. The exact shared optimizer is an offline oracle.

The largest certified improvement over the independent prefix
is the SANA positive-filter INT8 case
`["SANA/4", 1, 0, 2, 2, 0, 256]` at ReLU tolerance 1/16.
The independent prefix rounds 10 copies. The shared prefix
rounds 12 from four source positions. The optimal shared
certificate rounds 22 copies from nine positions. The realized
shared comparison allows all 36 copies.

## Conditional matrix service

At INT8 and ordinary ReLU tolerance 1/64:

| Path or policy | Modeled issues | Inline scale records | Source-indexed scale records |
| --- | ---: | ---: | ---: |
| im2col, independent prefix | 3,806 | 802 | 433 |
| im2col, shared prefix | 3,871 | 737 | 363 |
| im2col, exact certified shared subset | 3,828 | 780 | 373 |
| im2col, exact realized shared subset | 2,369 | 2,239 | 994 |
| Winograd, best archived prepared or spatial certificate | 1,739 | — | — |

The matrix-issue and scale counts sum 64 paired cases. Winograd
uses its respective prepared plane scale per selected plane.
With local K accumulation and external inverse, im2col has
lower counted interface traffic for 13 pairs under the original
prefix and 14 under the exact certified shared subset. Both
metadata conventions give those win counts. They charge only
two bytes per scale record and the same padded matrix input
and FP32 returns as the prior comparison. A source-indexed
scale convention can be used even if decision bits differ
between copies. These counts give no energy or latency for
the selector, stores, range observation, lookup or transforms.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49726340412)
verified all 128 source cases and the certified and realized
optimization results at each tolerance. Frozen data, source and
the original compressed log are in the [archive index](index.json).
