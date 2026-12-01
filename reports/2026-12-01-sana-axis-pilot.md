# Guarded spatial-axis paths on a complete native1024 image

One previously captured SANA-Sprint input is decoded completely. All25 dense
unit-stride3x3 layers are changed, including final RGB. Every source range
is observed live; no activation calibration or model training is performed.
The existing one-axis filtering algebra is reused, not claimed as new.

| Policy, W7 | PSNR vs native, dB | Issued INT8 partial vectors |
|---|---:|---:|
| Fixed A8, five/direct runtime guard | 45.655613 | 104,036,780 |
| Matched fixed A8 direct code reuse | 45.655613 | 122,925,042 |
| Old four-product precision choice plus five-product fallback, minimum7 | 45.390645 | 101,392,434 |
| Same hybrid, minimum6 | 44.933474 | 101,039,744 |

Five-auto and five-direct full raw/image arrays are byte-identical. This
removes15.366% of matched direct partial vectors while preserving its
quantized result. Unsplit im2col geometry requires120,471,552 vectors, so
this five-product count is13.642% smaller than that geometric comparator.
Unsplit quantization groups differ and its source-zero opportunities were
not numerically replayed here. It is not a measured energy denominator.

Hybrid7/6 change source precision and reduce work further with worse pixel
fidelity. This pilot lacks matched full four-product hybrid references;
primitive tests are not silently presented as full-model byte witnesses.
The narrower-gain or worse-quality outcomes are retained alongside fixed A8.

## Strong baselines and scope

The existing two-dimensional F2 scale controls remain required comparators.
Their first matched captured input has52.689815dB with linear scales; their
four-input mean is45.870838dB. Comparing this one-input result with that
mean would be misleading. Moreover those controls change24 layers and
retain final RGB in native arithmetic, whereas this pilot changes25 layers.
A separate minimum-output128 replay is required to align those scopes.
Different weight/activation normalization and transformed precision remain
additional differences even after matching layer scope.

The pilot is a complete image, not independent prompts or a population
quality test. Reconstruction fidelity does not establish FID, GenEval or
semantic quality. Additional weights, source layout conversion, transforms,
range scans, compaction and output routing need a cost model. Streamed M
batch1024 is an oracle batching parameter, not a measured target schedule.
Proposed INT8 K256/N128 differs from native FP8. No CUDA time is chip time.

## Preserved evidence

[Complete report, aggregate and durable single-input arrays/log](statistics/2026-12-01-sana-axis-pilot),
[cases](2026-12-01-sana-axis-pilot-cases.csv),
[per-input metrics](2026-12-01-sana-axis-pilot-inputs.csv),
[100 call ledgers](2026-12-01-sana-axis-pilot-calls.csv),
[byte contrasts](2026-12-01-sana-axis-pilot-contrasts.csv),
[audit](2026-12-01-sana-axis-pilot-summary.json).
All11 logical evidence attachments were hash-verified and restored. Native
outputs match the original captured input container in the existing scale
archive. Numerical source513807e2 is retained by
`snapshot/sana-guarded-spatial-axis-2026-12-01`.

```sh
.venv/bin/python scripts/report_spatial_axis.py \
    --archive reports/statistics/2026-12-01-sana-axis-pilot \
    --reference-archive reports/statistics/2026-12-01-winograd-scale-formats \
    --output results/sana-axis-pilot-recheck
```
