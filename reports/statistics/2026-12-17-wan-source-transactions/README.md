# Cold packed source transactions for two convolution lowerings

The replay uses the [Wan VTest frame history](../2026-12-17-wan-cache-publication)
and reproduces the previous 4- and 6-bit publication, frame ownership and
eviction ledgers. It then resolves the external reads into transaction
sets for the actual spatial shapes and recorded raster batches of 1,024
outputs. A historical frame falls within the first temporal output group.
Its full spatial traversal requires the same packed frame as the original
read. The hypothetical spatial Winograd \(F(2,3)\) comparison holds the
same source and temporal taps fixed.

The two physical planes contain packed signed codes and 12-bit range
headers. Each plane starts at a transaction-aligned address. The replay
counts the code and header transactions required by valid indices. It
charges neither a read for padding zeros nor a read for a logical lane used
only to fill an array issue. It retains a separate budget for carrying
raw transactions across batches. When two spilled frames are read in one
call, both share that budget. Current-frame traffic and per-batch working
staging are separate from this pool. All write traffic stays at the
archived spill ledger.

## Shared footprints and minimum reads

For any common slab of complete output tiles, the union of the four direct
\(3\times3\) windows in a tile is the \(4\times4\) Winograd input window.
Removing the padding pixels gives identical requested addresses for either
lowering. This is checked for the native batch and the two- and eight-row
slabs in every external read recorded here.

The full-frame union covers every packed transaction. For each shape
and grouping, every required line appears in a consecutive run of batches.
The replay verifies this property by comparing total duplicate requests
with the sum of adjacent intersections. A line with \(v\) uses and \(r\)
runs contributes \(v-1\) duplicate requests and \(v-r\) adjacent overlaps.
Their difference is nonnegative, so equality of the totals forces one
run per line.

At any boundary, keeping a line in the adjacent intersection saves one
fetch. With \(k\) carry slots and \(a_j\) overlapping transactions at
boundary \(j\), the minimum number of reads is the cold frame union
plus \(\sum_j (a_j-k)_+\). Each boundary can keep any \(\min(a_j,k)\)
transactions because the batch has the complete working set before
releasing the carry set for the next boundary. This gives the exact
minimum under the declared staging model. The replay uses the actual
line intersections, including lines shared by adjacent rows.

## How much traffic comes from the traversal?

The table fixes the 64 MiB cache-only budget, furthest-next-read
eviction, and 256 B backing transactions. Values are bytes read across
the recorded external reads. The 64 B transactions and largest-page
eviction are included in the archive along with the 48 MiB sensitivity.

| Packed width and batching | Cold union | No cross-batch carry | 64 KiB carry | 128 KiB carry |
| --- | ---: | ---: | ---: | ---: |
| 4-bit native batch | 10,731,520 | 13,265,920 | 10,792,960 | 10,731,520 |
| 4-bit two rows | 10,731,520 | 21,376,000 | 10,989,568 | 10,731,520 |
| 6-bit native batch | 38,338,560 | 46,459,392 | 40,419,840 | 38,338,560 |
| 6-bit eight rows | 38,338,560 | 47,262,208 | 40,419,840 | 38,338,560 |
| 6-bit two rows | 38,338,560 | 76,139,008 | 47,079,936 | 38,338,560 |

With the same 64 MiB budget and largest-page eviction, a 6-bit
read can require 199,680 bytes of boundary carry to attain the cold
union. The 128 KiB carry budget leaves 1,029,120 extra bytes for
the native batching across that replay. In the 6-bit next-read
case the corresponding peak requirement is 100,352 bytes, and
128 KiB attains the cold union. The admission policy can therefore
change the required carry even when the spatial lowering is fixed.

A spatial route's reduction in array issues does not, by itself,
remove cold packed reads in this setting. Both routes can use the
same batching and reuse policy if their other stages can meet the
same storage and service constraints. Compare those stages separately
for bank availability, prepared weights, the inverse, and consumer
deadlines. The cold count uses a full source stencil and fixed carrier.
Structured omissions, value-dependent decoding, re-encoding, and
different source or weight representations require new traffic and
numerical contracts.

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50135157733)
checks 216 literal stencil and packing controls, 8 cache-policy cases,
and 48 transaction profiles. The [archive index](index.json) binds the
report, log and 20 frozen source or input files. This is a geometric
backing-read model on captured shapes and cache identities. The bounds
do not include link stalls, GPU memory accesses, measured device energy,
or the numeric output of running a spatial Winograd variant on Wan.
