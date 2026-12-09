# GLUMBConv: low-bit storage versus stronger RAW schedules

The bounded question is whether low-bit storage reduces declared general-memory
traffic after partial RAW caching and spatial RAW fusion are considered for two
recorded SANA-Sprint shapes. A separate diagnostic checks local representation
errors on existing activations. This is not a new quantizer, an optimal dataflow,
a whole-network quality result or a hardware energy measurement.

## Contracts

The inspected diffusers 0.35.2 GLUMBConv order is pointwise expansion, SiLU,
depthwise 3×3 on both halves, split, value × SiLU(gate), pointwise contraction.
SiLU before depthwise prevents treating the sequence as linear. There are 28
blocks, C = 1152, expansion 2H = 5760, H = 2880, and T = 1024 or 64 tokens.

Both matrix products retain BF16 K128/N128 geometry. An issued input vector
occupies 256 bytes; a returned vector contains 128 FP32 values. M streams.
INT4/6/8 here are stored codes decoded to BF16, not lower-bit array arithmetic.
Projection weights retain their original BF16 values.

ARG and RES capacities are each 2 MiB. General memory is 64 MiB **on chip**.
ARG reserves one 32 KiB RHS context, DW line state, DW coefficients/biases and
seven 256-byte staging lines. The remaining cache has 7950 lines at T = 1024
and 8022 at T = 64. Banking and service rates are unvalidated.

## Partial caching and bypass

Each producer N128 panel pairs 64 value and 64 gate channels over all tokens.
The consumer traverses nine output panels, each with 23 contraction slices;
the last slice has a channel tail. Code and scale planes have separate
256-byte alignment. Staging retains line fragments during decoding, including
six-bit rows straddling two lines.

Source reads can bypass the cache. Generated dirty lines can be retained or
written to general memory. Dead lines are discarded without needless stores.
Thus RAW receives partial retention, not an artificial capacity cliff.
The complete source/gated read-plus-write bytes per block are:

| T | Stored bits | LRU | MRU | Reuse credit | Future distance |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 16 | 161,211,392 | 59,296,256 | 62,597,120 | 59,058,176 |
| 1024 | 8 | 132,578,304 | 30,850,560 | 32,440,320 | 30,615,552 |
| 1024 | 6 | 125,189,120 | 23,507,968 | 24,657,920 | 23,275,520 |
| 1024 | 4 | 107,162,112 | 19,914,240 | 20,623,360 | 19,683,328 |
| 64 | All four | 147,456 | 147,456 | 147,456 | 147,456 |

MRU is a strong causal control. The tested read/dirty-credit heuristic loses
to it. Future distance is not an optimal energy oracle for dirty/generated
lines. At T = 64, low-bit storage provides no additional saving here.

At T = 1024, every width issues 626,688 matrix vectors: 160,432,128 LHS bytes
and 320,864,256 FP32 return bytes. These interfaces do not shrink. All eight
cases, six controls per case, 102 small checks, full phase/type counters and
independent cache replay are preserved.

## RAW spatial fusion

The alternative retains a RAW spatial stripe including its DW halo, produces
paired G64 planes, consumes each K128 plane across all nine output panels,
and retains all output-channel partials in RES. It needs vector routing and
RES read/modify/write service. No kernel or throughput is claimed.

All 40 stripe heights across both shapes were enumerated and independently
counted. At T = 1024, one minimum-byte choice uses stripes of 11, 11 and 10
rows. Peak ARG is 1,110,528 bytes; peak RES is 1,835,008 bytes. Halos increase
expansion rows from 1024 to 1152. Matrix-vector count becomes 678,528, and
one-context RHS loading repeats pointwise weights for each stripe.

This table adds full 32 KiB pointwise RHS tile loads to the source/gated ledger.
It compares named components under equal byte prices, not total traffic/energy:

| T = 1024 schedule | Source/gated bytes | Pointwise RHS bytes | Compared bytes | Matrix vectors |
| --- | ---: | ---: | ---: | ---: |
| MRU RAW, materialized | 59,296,256 | 20,054,016 | 79,350,272 | 626,688 |
| MRU 8-bit storage | 30,850,560 | 20,054,016 | 50,904,576 | 626,688 |
| MRU 6-bit storage | 23,507,968 | 20,054,016 | 43,561,984 | 626,688 |
| MRU 4-bit storage | 19,914,240 | 20,054,016 | 39,968,256 | 626,688 |
| Spatially fused RAW | 2,654,208 | 60,162,048 | 62,816,256 | 678,528 |

At T = 64, a whole-image stripe fits: ARG 207,360 bytes, RES 327,680 bytes,
39,168 vectors, and 20,201,472 compared general bytes. It matches the strong
materialized RAW traffic control without compression.

Final output writes are common/excluded. DW coefficient values are common,
but their reload counts **can differ** and are excluded from the subtotal.
Halo vector work, RES partial traffic, real weight programming and SRAM ports
need separate prices. The enumeration records contraction partial writes,
previous-partial reads and scalar adds. Output splits, spilled partials,
retained halos and other orders remain outside this non-exhaustive search.

## Existing-capture error diagnostic

The diagnostic reuses 56 calls: all 28 blocks at two recorded native steps,
16 sampled rows per call, 896 rows total. These are not contiguous tensor
packets. No new model execution, capture or weights were needed.

For each current G64 group, the encoder chooses the smallest power-of-two step
containing the symmetric signed code range, rounds to nearest even and stores
a two-byte signed exponent. Decoding returns BF16. This specifies the header
more precisely than the initial trace's BF16-scale description; the two-byte
footprint is unchanged. No calibration or layer-specific scale is used.

Let z be a saved projection input, z_hat its decoded value, W the projection
weights, g the residual gate, s the skip input and y the native projection
output. Diagnostics use Euclidean row norms:

    source:       ||z_hat - z|| / ||z||,
    projection:   ||W(z_hat - z)|| / ||Wz||,
    residual:     ||g * W(z_hat - z)|| / ||s + g * y||.

Zero reference norms are undefined, with no epsilon. FP64 error products are
offline references, never extra deployed controller GEMMs or certificates of
another device's arithmetic.

| Storage | Median source error | Median projection error | Median residual error | Residual p95 | Residual maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 bits | 1.7068% | 1.5929% | 0.2533% | 0.7092% | 1.3759% |
| 6 bits | 6.6572% | 6.2244% | 1.0103% | 2.7379% | 5.4397% |
| 4 bits | 24.4556% | 23.2495% | 3.7083% | 9.7275% | 17.3353% |

Gates reduce local ratios but do not establish safety through the remaining
network. Uniform six- or four-bit admission is unsupported. The independent
audit unpacks every code without the encoder, checks the minimal scale and
both rounding stages, and verifies 3,096,576 projected error components using
a different reduction order and explicit FP64 dot-product error bounds.
All per-row values and signed error arrays are preserved.

A lossless exponent-stream control needs 12.5054–12.5271 bits/value and restores
every BF16 bit. It lacks a random-access index, so its sequential size is not
a physical cache access rate. This strong control still needs mapping.

## Paid work and interpretation

At T = 1024, materialization decodes 9 × 1024 × 2880 = 26,542,080 values per
block, plus scale/header processing. Six-bit storage avoids 35,788,288 general
bytes versus MRU RAW, before charging observer, encoder, packer and decoder.
Against fused RAW's compared subtotal the difference is 19,254,272 bytes;
fusion has more matrix work. Component prices are required for energy.

Range collection requires maxima over 46,080 G64 groups / 2,949,120 values,
then encoding them. Groups must be retained until scales are known. Bounded
staging reservations do not prove an observer or decoder service rate.

Generic accelerator fusion is prior art, including
[Wu and Huang's locality work](https://past.date-conference.com/proceedings-archive/2019/pdf/0715.pdf).
[FusePlanner](https://research.chalmers.se/publication/543131/file/543131_Fulltext.pdf)
is another precision-dependent fusion comparator.
[FlashMHF v1](https://arxiv.org/html/2512.06989v1) changes the FFN architecture;
its narrow accumulators do not directly establish a spatial GLUMBConv schedule.
Combining an ordinary codec and fusion is not claimed as novel.

The observed residue is specific: smaller storage can reduce selected traffic
after stronger RAW controls at the larger shape, but has nontrivial local
errors and recurring decode work. The smaller shape is a negative case.
A useful further mechanism must improve this joint quality/cost frontier and
beat mapped lossless compression and stronger legal schedules. Repeating the
same width sweep on more models would not establish that mechanism.

See the [complete evidence](statistics/2026-12-09-glu-storage-residency/README.md)
for source versions, resource receipts and rerun boundaries.
