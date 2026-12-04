# Packed source storage on native LTX operands — 4 December 2026

The capsule contains 288 saved native calls from one LTX-Video0.9.7-dev trajectory
at 161 frames, 512×704 and 50 denoising steps. Samples cover four rows per call
from all 48 self-attention and FFN output projections at steps 0, 24, 49. There are
11,796,480 source values in 368,640 cells. Checkpoint revision:
`2101082f5eb5540770a2df43747feadb6f69b889`.

## Measured storage and numerical contract

| Representation | Actual array bytes | Reduction from BF16 |
|---|---:|---:|
| BF16 source | 23,592,960 | — |
| Quantizer-only eleven-bit ranks plus maxima | 16,957,440 | 28.125% |
| Lossless ranks, maxima, uint32 offsets and BF16 tails | 21,020,860 | 10.902% |

These are actual packed-container bytes, excluding NPZ compression. No target
memory transactions, energy or latency are measured. Fixed-cell headers,
escape offsets and tails are included. Ports, burst padding, tags for any
future raw bypass and simultaneous alternative views remain unpriced.

Lossless mode preserves every original BF16 bit. Its escape rate is 10.968% of
source values, and 13.965% of cells exceed an uncompressed cell under the stated
local cost accounting. No raw bypass is implemented. Workload dependence matters:
self-attention outputs save 21.011% losslessly, while FFN outputs save 8.375%.

Both original-data and fresh-restoration independent audits verify all
11,796,480 source values and 247,726,080 later integer codes across widths 2–8
and POT/dyadic3/linear grids. The source cell is 32 values and the receiver
group is 256 values, containing whole cells. See the [format contract](../../../docs/bf16-quantizer-storage.md).

**Quantizer-only storage is not a drop-in controller replacement.** Although
fixed-grid integer codes agree, fractional E7 observer values differ at
10,625,306 value/policy coordinates and 723,291 group/policy coordinates.
These counts repeat input coordinates across 21 policies. Raw BF16 fallback,
stochastic probabilities and a transform before quantization require separate
preservation. Lossless mode restores those original source bits.

The elementary retention bound and escape encoding are numerical/reference
components. Existing minifloat, base-relative and exponent-compression methods
are necessary baselines. No new-codec superiority, complete changed-model
quality or dissertation novelty is established by this experiment.

## Preservation and replay

Three exact reports are compressed in `index.json`. `evidence.json` maps 288
packed source containers. They retain the source rows themselves losslessly;
weights, complete trajectory states and generated video are not included.
The original audit additionally compared native capture row bytes. The fresh
restoration audit instead checks their recorded original identities without
requiring the capture directory. Original trajectory validity remains inherited.

```sh
python scripts/archive_selective_reference_evidence.py \
    --output reports/statistics/2026-12-04-bf16-source-storage \
    --restore results/bf16-source-storage-restored
OPENBLAS_NUM_THREADS=1 python scripts/audit_ltx_source_storage.py \
    --evidence results/bf16-source-storage-restored/ltx-source-storage-20261204 \
    --output results/bf16-source-storage-replayed
```

The auditor uses integer byte extraction and independent exact-rational scale
preparation. It imports neither the candidate codec/scale producer nor Torch,
and checks all policy inventories, scalar totals, packed integrity and recorded
source/code identities. This is a storage/arithmetic replay, not a new inference
or task-quality benchmark. A portable producer is documented with explicit
parent inputs in the format contract.
