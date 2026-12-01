# Four-input F2 integer reconciliation and matched floating control

## Controlled comparison

Two completed runs use identical four previously captured SANA decoder inputs,
24 eligible convolutions with at least 128 output channels, a disjoint spatial
source grid of size 2, source INT8/G32, operand INT8/K256 and the same prepared
weights and inverse transforms. One reconciles source scales with a proposed
24-bit integer working datapath; the other transforms the same reconstructed
source in FP32. Numerical source is clean commit
`a1764e22a95c0674ffe48dc0de5084947bad6a71` for both runs.

| Quantity | Integer24 | Floating source-transform control |
|---|---:|---:|
| Image PSNR to native reference, dB | 39.518974455 | 39.518977566 |
| Inputs | 4 | 4 |
| Changed convolution calls | 96 | 96 |

Despite nearly equal aggregate PSNR, these paths are not bit-identical. Their
raw output relative MSE is `2.3508128126e-8`, with 27,899 differing values and
maximum absolute difference `0.0147705078125`. After image conversion, relative
MSE is `2.4329014809e-8`, with 6,272 differing values and maximum difference
`0.0078125`.

The integer path records 140 source-value occurrences changed by alignment
out of 29,863,968,768 gathered occurrences. These are repeated window/channel
occurrences, not unique source pixels. The result supports small aggregate
reconciliation effects in this series, not an exactness guarantee for 24-bit
working arithmetic or a quality certificate. Source and operand quantization
remain part of both paths.

## Evidence

`statistics/2026-12-01-f2-four-input-controls` preserves both complete reports,
all four logical aggregate output containers and both logs. Duplicate content
is stored once where possible. Independent audit recomputes 16 per-input
metrics, full-case metrics and both same-source contrasts, verifies 13
declared source files against the common commit, and regenerates conditional
transfer ledgers. Both native references reproduce their captured originals.

```sh
.venv/bin/python scripts/report_producer_grid_decoder.py \
    --archive reports/statistics/2026-12-01-f2-four-input-controls \
    --output results/f2-four-input-controls-independent \
    --source-commit a1764e22
```

These are consumer-local convolution trials. Other readers of the same graph
input retain their original values, unlike the separate shared-block-source
experiments. There is no measured target-chip traffic, latency or energy.
CUDA runtime and mathematical counts must not be interpreted as those
hardware quantities. These inputs are reused development evidence rather
than an independent distributional evaluation.
