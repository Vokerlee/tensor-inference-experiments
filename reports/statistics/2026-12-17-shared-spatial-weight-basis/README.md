# Weight storage and receiver support for two hardware convolution paths

Compare hardware implicit im2col and Winograd F(2×2, 3×3) on the same
weights. The audit isolates two costs that depend on the mapping
and receiver: systolic issue count for requested output sites,
and storage plus preparation of the RHS coefficient planes.

## Array issues for a cropped receiver

For a tile with individually requested sites, take the union of
the corresponding dependencies of the Winograd inverse transform.
The assumed direct packer can put all nine taps in contiguous
contraction packets. The Winograd path contracts each transformed
plane independently. The following thresholds apply when the
input channels per temporal slice fit in one contraction packet.

| Sites requested from a 2×2 tile | Needed Winograd planes | First input channel count with fewer Winograd issues, K128 | Same threshold, K256 |
| --- | ---: | ---: | ---: |
| One | 9 | None | None |
| Two adjacent | 12 | 86 | 171 |
| Two diagonal | 14 | 100 | 200 |
| Three | 15 | 72 | 143 |
| All four | 16 | 57 | 114 |

For each case, the direct issue count is the site count times the
ceiling of nine times the input channels divided by the contraction
width. The Winograd count is the plane count times the ceiling of
the input channels divided by the contraction width. A temporal
stack repeats these costs per slice if the two packers keep slices
separate. Feeder banking, transform costs, and latency are outside
this issue count. A consumer that reads a fixed linear projection
instead of individual sites can admit a different lowering.

## Frozen weights and numerical control

The three archived Wan VAE weight panels (layers 14, 17, and 18,
first N128 each) contain 294,912 spatial 3×3 filters. Each panel
contains three temporal slices, 256 input channels and 128 output
channels. The hardware replay views a weight plane as a 256×128
INT8 payload plus 128 four-byte scales, for 33,280 bytes. Original
W8 needs 27 planes or 898,560 bytes. An independently prepared
Winograd view needs 48 planes or 1,597,440 bytes.

| Layer | Exact symmetric basis, one packed width per plane | Exact symmetric basis, ideal per-output packing |
| --- | ---: | ---: |
| 14 | 1,054,208 B | 899,712 B |
| 17 | 1,074,688 B | 884,384 B |
| 18 | 1,062,400 B | 904,224 B |

The symmetric coordinates recover each trained raw and each doubled
Winograd filter exactly. Table widths account for dyadic scale alignment
and one scale word per output lane. The per-output column excludes a
width index and describes a packing floor. None of the three uniform
basis layouts fits within 1 MiB. On a shared integer scale, complete
raw-to-Winograd generation needs 21 additions and 14 shifts per spatial
filter. The symmetric basis requires 28 additions to generate Winograd,
or 12 additions and 12 exact shifts to reconstruct the direct filter.
Bursting only a subset is modeled with shared separable subexpressions.

All 36 Winograd corner planes are exactly representable using direct
codes with a shifted exponent. Only five use the same integer codes as
their independently requantized Winograd planes. A scale-aware layout
that reuses corner blocks can store both route views in 63 planes rather
than 75. Those 63 planes consume 2,096,640 bytes and leave 512 bytes
before LHS and staging reservations in a 2 MiB operand store.

The same exact reconstruction in a separate SANA sample preserves
the planned operands on both routes. On 48 archived learned fragments,
the realized horizontal contrast discrepancy was smaller for Winograd
in 30 A8/W8 and 35 A4/W8 fragments and smaller for direct in the remaining
fragments. This uses a serial FP32 rounding model with per-packet
dyadic weight and activation quantization. It measures two contrast
outputs per fragment, with no full-network quality evaluation.

## Relative cost of serving eight tiles

Run homogeneous, alternating and blocked paths, with equal physical
budgets across storage strategies. Report both LRU and a farthest-next-use
offline cache control. The latter minimizes replacement misses for
equal-size demand blocks under its model. Generation cost is grouped
per tile, so the control is not an oracle for minimum preparation work.

Use nominal capacities 1 MiB and 1.5 MiB, and 1,998,336 bytes after
reserving 64 KiB for LHS and one W8 staging plane from 2 MiB.
Prepared views incur backing reads on misses and can share exact
corners. Regeneration views hold their base coefficients resident,
charge their cold fill once, and generate only missing prepared
planes. Count the separable additions, shifts, output requantization
and packing as well as native array issues. In the following eight
alternating tiles, all strategies issue 624 array operations
under the same packed workload. The last column is a projected
resource floor at 4,096 preparation operations per modeled tick,
4,096 backing bytes per tick and 16,384 preparation-interface
bytes per tick, with ideal overlap.

| N128 panel, 1,998,336 available bytes, offline eviction | Backing traffic | Generated planes | Projected ticks |
| --- | ---: | ---: | ---: |
| Independent prepared views | 3,993,600 B | 0 | 975 |
| Prepared views with exact corner reuse | 2,396,160 B | 0 | 624 |
| Retained raw W8, generate missing Winograd planes | 898,560 B | 45 | 1,320 |
| Retained symmetric basis, generate either view | 1,054,208–1,074,688 B | 216–219 | 4,968–5,016 |

Across 216 layer, cache, schedule, capacity and rate combinations,
the prepared exact-corner strategy is an optimum at the tested
prices, including ties. The raw-regeneration strategy ties it in 54
and the symmetric strategy ties it in six. This shows why saving
backing bytes does not settle the architectural choice. The replay
gives no silicon timing, energy, source-transform throughput, or
end-to-end quality result. It does not impose event-level bank
arbitration, release order, or a particular arrangement for
intermediate reconstruction storage.

## Evidence

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50000954538)
ran at snapshot `snapshot/shared-spatial-weight-basis-v3-20261217`.
The [manifest](index.json) binds all three successful hosted logs,
the final compressed JSON capsule and 57 frozen source and input
blobs. The replay verifies 777 synthetic lossless reconstruction
controls and all 15 nonempty subsets of the output tile. Between
the three runs the shared numerical results and comparable memory
counters agree.
