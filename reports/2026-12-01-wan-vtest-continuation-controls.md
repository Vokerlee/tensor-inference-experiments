# Packed rounding-continuation controls: vtest

Three complete pinned Wan2.2 VAE replays on the recorded nine-frame clip.
These test a source representation before its placement is moved ahead of
im2col; here the encoding is still after spatial lowering. Native input,
latent, checkpoint and original outputs remain in the
[reference archive](statistics/2026-12-01-wan-heldout-baselines).

## Numerical contract tested

Encode BF16 source cells of32 values into signed INT8 codes, one packed
continuation bit per value and one BF16 maximum per cell. The bit retains
the original side of the unique coarser-grid midpoint where an integer code
is ambiguous. Integer receiver recoding plus whole-cell maximum headers
reproduces independently rounded A8/A7/A6 candidates. No extra receiving
GEMM constructs a candidate or chooses precision.

The stored representation does not recover arbitrary original BF16 values
for vector operators. It targets the declared containing-POT/ties-to-even
quantizers; each receiver block must contain whole source cells. Initial
quantization, side-bit formation, packing and recoding have costs.

| Receiving policy, W7 | PSNR vs native, dB | Partial vectors |
|---|---:|---:|
| a8-w7 | 45.074908 | 127,966,737 |
| auto6-w7 | 43.343314 | 108,112,107 |
| auto7-w7 | 44.362814 | 114,099,833 |

Every complete raw/image output is byte-identical to its matched raw-BF16
candidate reference. All90 per-call aggregate path/precision counters also
match. Individual complete controller masks were not archived; aggregate
counter equality is not an independent mask-by-mask audit. Native BF16
inference remains a different, higher-precision result.

## Storage and observation scope

The actual code/side/header representation uses304B per256 supplied source
values versus512B for BF16:9.5bits/value including cell maxima,40.625%less.
INT8 matrix arguments remain byte codes at proposed K256/N128; this is not
the existing FP8 mode. This trial uses BF16 headers, not the subsequently
implemented packed12-bit range classes.

Payload counters sum lowered batches before N reuse. They do not measure
unique producer-cache traffic or a whole live working set. The original raw
reference repeats range observation across precision candidates; a stronger
shared-maximum baseline is required for subsequent early-source comparisons.
This dataset does not attribute an energy gain to that avoidable repetition.

## Preserved evidence

[Cases](2026-12-01-wan-vtest-continuation-controls-cases.csv), [six exact array contrasts](2026-12-01-wan-vtest-continuation-controls-contrasts.csv),
[all270 call ledgers](2026-12-01-wan-vtest-continuation-controls-layers.csv), [audit](2026-12-01-wan-vtest-continuation-controls-summary.json), and
[statistics](statistics/2026-12-01-wan-vtest-continuation-controls). Three complete reports and six logical
output/log attachments, freshly restored and hash-checked. Source snapshot
`snapshot/wan-continuation-cell-controls-2026-12-01` retains original2fca5fd3.
The independent audit recalculates metrics, conversion, source/capture hashes,
geometry and counter domains; it does not rerun intermediate guard tensors.

```sh
.venv/bin/python scripts/report_source_codec.py \
    --capture-archive reports/statistics/2026-12-01-wan-heldout-baselines \
    --reference-archive reports/statistics/2026-12-01-wan-heldout-policies \
    --archive reports/statistics/2026-12-01-wan-vtest-continuation-controls \
    --output results/vtest-continuation-recheck
```

No generative/perceptual population quality, physical packing throughput,
SRAM-bank cost, hardware cycles or energy saving follows from this witness.
