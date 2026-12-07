# Narrower correction results still do not pay for cache fills on these samples

Reducing exact sparse-correction cache entries from FP32 to INT16 lowers their
storage/readback cost, but does not produce a lower payload-transfer inventory
on the frozen SANA/LTX endpoint cohorts. Degree-based bypass improves the
comparison, without closing the gap. This is a conditional weak result, not a
physical-energy verdict or a conclusion about complete token streams.

## Extend the previous experiment rather than rediscover it

The [earlier carry-pattern cache screen](2026-12-06-opportunistic-precision.md)
already tested exact signed HIGH patterns, cold contexts and approximately
matched result/weight-row caches. FP32 result reuse was weak. The new screen
changes only result width and admission: INT16 entries and an optional minimum
degree of three. Original endpoint quantization choices remain unchanged.

For one fixed K-group/N128 weight bank, the unscaled correction is
`sum(HIGH[k] * W8[k,:])`. Its result does not depend on the source scale, which
is applied later. With at most eight coefficients of magnitude two and signed
W8 values, every component has magnitude at most 2,048 and fits INT16 exactly.
Current endpoint source rows have degree at most four. The cache model does
not implement a numerical receiver or a target narrowing/cache pipeline.

The state controls are 4 FP32 results with 16-byte tags (2,112B), 8 INT16
results with the same tags (2,176B), and 16 W8 rows with 2-byte tags (2,080B).
Larger controls use 16 INT16 results or 32 W8 rows. All caches are cold LRU;
miss writes, hit reads, comparison counts and state are charged. Low-degree
bypass retains direct computation and reads, with no lookup or allocation.

## Preserve semantic context

The screen verifies all 336 original entries/364 groups before analysis. SANA
contexts retain one transform plane and channel group while traversing sampled
windows. LTX arrays are stored as `[sampled token, K group, K]`: reuse traverses
its four tokens **within one K group**, never K groups of the same token.
Signed coefficients remain part of the key. Each call/plane/K context is cold.

Counts describe one representative active padded N128 bank per context. They
are not multiplied into a full-network traffic estimate; actual weight zeros,
convolution support and complete token/raster scheduling are not inspected.
Every ledger independently matches the separate timestamp implementation.

## Full payload ledger

Numbers include RHS bank reads plus cache value writes and hit readbacks, in
bytes. Tags and lookup activity are separate additional costs. These source
roles must not be added as if they were one equally weighted network workload.

| Configuration | SANA post-F2 | LTX attention output | LTX last FFN |
| --- | ---: | ---: | ---: |
| Direct correction, no cache | 3,569,536 | 45,568 | 7,158,016 |
| 4 FP32 results | 7,864,704 | 99,968 | 17,113,472 |
| 8 INT16 results | 5,441,152 | 64,384 | 12,069,248 |
| 8 INT16 results, degree>=3 | 5,011,840 | 54,528 | 10,306,176 |
| 16 INT16 results, degree>=3 | 4,980,864 | 54,528 | 10,306,176 |
| 16 W8 rows | 4,889,344 | 66,816 | 12,449,920 |
| 32 W8 rows | 4,861,440 | 66,816 | 12,449,920 |

For the 8-entry INT16/degree3 rule:

| Source role | Hits / allocated misses | Sparse vector steps saved / original | Remaining RHS bytes | Cache reads+writes |
| --- | ---: | ---: | ---: | ---: |
| SANA post-F2 | 591 / 6,014 | 1,942 / 27,887 | 3,320,960 | 1,690,880 |
| LTX attention output | 20 / 51 | 72 / 356 | 36,352 | 18,176 |
| LTX last FFN | 106 / 12,365 | 347 / 55,922 | 7,113,600 | 3,192,576 |

The FFN cache saves only 44,416 RHS bytes while adding over 3MB of local value
traffic in this sample inventory. Doubling its capacity does not help within
four-token contexts. SANA has longer sampled contexts, but miss fills still
outweigh the saved raw bytes. These statements do not estimate cache behavior
for a full M128 token cohort from four sampled tokens.

## Width and miss writes set the break-even condition

Let `N=128`, `d_i` be a hit pattern's degree and `M` the number of stored
misses. Direct W8 correction reads `N*d_i` bytes. An INT16 hit reads `2*N`
bytes and each allocated miss writes `2*N` bytes in addition to its direct
work. With equally priced payload-byte actions, improvement requires
`sum_over_hits(d_i - 2) > 2*M`, before tags/control costs. A degree-three entry
needs at least three hits to pay one fill; degree four needs at least two.
Degrees one/two cannot repay these reads/writes. This explains the bypass rule
without fitting it to model statistics.

For a memory-only comparison with different action prices, let `e_W` be energy
per RHS-buffer byte and `e_C` the common cache read/write byte price. Using
baseline RHS bytes `B`, remaining RHS bytes `R` and cache value traffic `L`,
benefit requires `e_C/e_W < (B-R)/L`. The measured thresholds are 0.1470 for
SANA, 0.5070 for attention and 0.01391 for FFN. These are conditional break-even
ratios, not measured SRAM prices. Read/write asymmetry, saved arithmetic, tags,
ports and replacement circuitry alter the complete energy comparison.

Weights are already resident on chip, so saved reads are not avoided DRAM
transfers. Nor does an LHS256-byte interface establish the transaction size of
a sparse RHS gather or cache write. A target bank/port schedule is required.
Final source scaling, affine SUMW compensation, LOW matmul and its 128-FP32
output interface remain unchanged.

## Consequence for further work

Do not expand this result-cache implementation on the current sampled
workload merely because it removes arithmetic. Revisit only with a documented
memory-service advantage or a larger contiguous token capture that directly
addresses the sampling limitation. A resident-weight row-buffer alternative
and direct correction remain required controls. Exact pattern reuse itself is
established prior, including [MCBP](https://arxiv.org/html/2509.10372v1) and
[ISTS](https://arxiv.org/html/2611.34630v1); it is not a new PhD claim.

[Complete statistics and reproduction](statistics/2026-12-07-narrow-carry-cache/README.md)
preserve every configuration, source fingerprint and resource record.
All 129 focused tests pass, including old cache regressions, INT16 range,
fill break-even and context-axis checks. No new models or tensor copies were
needed; numerical work used a 200MiB/no-swap/one-CPU scope with a live host-space
guard. There is no full-model, hardware-cycle or physical-energy measurement.
