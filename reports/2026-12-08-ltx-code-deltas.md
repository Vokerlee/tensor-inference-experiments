# Contiguous LTX code differences beyond ordinary compression

Exact integer-code differences retain a storage opportunity on existing
contiguous LTX projection inputs: **14.77% beyond the same group compression
applied to raw codes**, including a smaller two-bit raw mode format. This is
source-container capacity, not measured energy or a new differential algorithm.

## Scope and unchanged numerical contract

Reuse twelve old captures from LTX-Video 0.9.7-dev, pinned revision
`2101082f5eb5540770a2df43747feadb6f69b889`: blocks 0/23/47, steps 0/49,
self-attention output projections and final FFN projections. The original short
clip uses nine frames at 256×256, fifty denoising steps, guidance 3 and seed
247019. Each input has two separate CFG branches with 128 native consecutive
token rows, at K4096 or K16384. Branches never share delta state. Stored token
order alone does not establish a geometric or temporal-neighbor mapping.

All twelve archive hashes, BF16 word identities, shapes and original sampled
anchor-match records pass. Anchor matching is an original capture record,
not a repeated model execution here. The first gate uses 32 tokens per branch;
the extension covers all 128. No weights, new capture or tensor-output archive
is needed.

Split features into K256 groups. Retain each current row's containing FP32
amax scale and RNE codes in the symmetric −127…127 range. Reset at each
sixteen-token cohort, K group, branch and call. These are proposed INT codes,
distinct from existing FP8 hardware. Storage controls leave the quantizer and
encoded operator unchanged.

For `d_r = q_r - q_(r-1)`, distinguish two boundaries:

- **Local input reconstruction:** restore the original `q_r` before ordinary
  integer matrix multiplication. The K-value addition is shared across N panels.
- **Differential computation:** multiply `d_r`, add the previous unscaled raw
  product, then apply the **current** row scale. This needs a 128-lane result
  addition per delta row **per N panel**, prefix state and ordered retirement.
  Reusing a preceding scaled output is generally wrong.

Neither requires a decision GEMM. Generic differential storage/execution is
already hardware prior in [Diffy](https://doi.org/10.1109/MICRO.2018.00020);
group-width hardware also exists in [DPRed](https://arxiv.org/abs/1804.06732v3).

## Stronger controls and complete measurements

The first control credits ZERO and same/opposite-code repeats to its baseline.
It uses two-bit modes and RAW8 bodies; DELTA4/6 requires three-bit modes.
Bodies are rounded to 32 bytes. On 128 tokens it saves 2,695,424 of 31,475,712
bytes, 8.56%. Some FFN calls lose after metadata; all are retained.

The stronger control groups sixteen values, with a four-bit exact signed-width
header per group. Its sparse alternative adds a sixteen-bit zero mask and
stores only nonzeros. Headers, masks and values are packed together before
32-byte body alignment. Delta containers support signed widths through nine
bits and compete against the best raw body. This is lossless code compression,
not another quantization step.

The executed generic format reserves three-bit modes on both sides. A stronger
universal baseline needs only RAW8, PACKED, SPARSE and REPEAT+, hence two bits.
ZERO remains representable through PACKED; opposite repeats use an ordinary raw
container. Neither case occurs here, so all observed body sizes stay unchanged.
Adding two delta formats requires three bits. Evidence reprices this baseline
while preserving the original data.

| Complete 128-token sample | Raw group baseline | Delta group candidate |
|---|---:|---:|
| Source rows / sixteen-row episodes | 122,880 / 7,680 | same |
| Body bytes | 24,948,416 | 21,244,704 |
| Mode bytes | 30,720 | 46,080 |
| Total bytes | **24,979,136** | **21,290,784** |

The increment is 3,688,352 bytes, **14.77%**. The unrevised three-bit baseline
would report 14.82%; it is not the final strongest comparison. Attention-output
projections account for 1,383,840 saved bytes and FFN outputs for 2,304,512.
Projection operands must not be confused with the attention core's energy.

There are 48 same-code repeats, no all-zero source rows, and 63,013 additional
delta admissions. If an additional raw-result reuse mechanism is supplied,
both sides can request 122,832 row products per N panel before zero-weight
filtering. Compression-only local input reconstruction instead issues all
122,880 rows: repeated codes do not automatically skip their products.
There is **no additional matrix-call elision** from delta support. Twelve calls of
one short clip and prompt are not a full-model profile or independent media
population.

## Source reconstruction has a different cost from output prefixes

Conditional on N4096 and proposed K256/N128 service, there are 32 output panels.
Input restoration needs 16,131,328 integer scalar additions for admitted deltas.
Differential computation needs 258,101,248 output scalar additions across the
panels, sixteen times as many. Local decode retains full-width array input;
it offers no automatic low-bit array throughput or internal arithmetic benefit.

A sixteen-row decoded cohort occupies 4,096 bytes plus 256 bytes of previous
codes. A K256-by-N4096 INT8 weight slab occupies 1,048,576 bytes. These are
possible staging sizes, not a proved double-buffered schedule, weight-programming
rate or port assignment.

Even the smaller addition count is not free. A dedicated 32-lane unit needs
at least 504,104 lane-service cycles, before ordinary unpacking, observers,
RAW/repeat handling, conflicts and startup. An ideal one-row-product-per-cycle
array would issue 3,932,160 products across 32 panels in the compression-only
route. The archived earlier 3,930,624 count additionally assumes result reuse;
its required state is separate from input-code compression. These are conditional
service units, **not target-chip timings**. Overlap needs proof. Baseline group
unpacking also costs work, and shared vector resources can introduce contention.

Capacity becomes traffic reduction only with physical layout, coalescing,
metadata delivery and legal decoding service. The fixed 256-byte input and
128-FP32 output interfaces remain unchanged. No whole-chip energy or generated
video accuracy follows from these counts.

## Verification and next gate

Independent scalar rules recount all 122,880 bodies and mode overhead. A separate
bitstream implementation verifies 61,440 actual row-container roundtrips across
raw/delta and dense/masked cases, plus 22 signed-width boundary cases, and rejects
66 malformed lengths/padding cases. The source screen verifies recovery of
chosen integer codes; this does not establish a native pipeline or quantization
quality versus BF16.

The [statistics capsule](statistics/2026-12-08-ltx-code-deltas/README.md) preserves
all four complete payloads, prototypes, old-input identities, unfavorable calls
and resource records. The largest campaign peak is 861,024,256 bytes with zero
high/max/OOM events. No new model data was downloaded.

This is a useful representation/control baseline, not a selected PhD contribution.
The [finite source-service sensitivity](2026-12-08-ltx-delta-service.md) now
compares ordinary group decompression and delta decoding with two cohort slots.
It finds both slower and faster conditional cases, rather than a universal
throughput benefit. A specific improvement beyond known differential hardware
is needed for novelty. Output-prefix implementation and another full-network
run remain unnecessary for this local-decode gate.
