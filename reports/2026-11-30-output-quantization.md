# Speculative partial-sum encoding: initial negative throughput result

Exploratory, 2026-11-30. [Complete data](statistics/2026-11-30-output-quantization/README.md),
[24 timing cases](2026-11-30-output-quantization/cases.csv) and
[independent validation](2026-11-30-output-quantization/validation.json) are preserved.

The probe executes the first 128 output channels of SANA decoder.conv_in on
four reused latents. Dense im2col produces reduction length 288, padded to two
K256 groups. Input-row and weight-column POT INT8 quantizers generate exact
integer products; scales convert their 8,192 partial vectors to FP32 before
output compression. Bias and nonlinear operations are outside this boundary.
This is one operator prefix, not complete-network validation.

A previous-retired-vector predictor proposes an INT8 output scale. Constant
threshold guards accept only the exact canonical current-max bin; misses run
the max reduction and encode again from retained raw values. State is separate
for each input/K stream and cannot access the current or future bin. Every
policy produces the same canonical codes. Retained FP32 raw payload, guard
latency, replay work, finite buffers and ordered retirement are explicit.

## Results

Hit fractions range from 54.68% to 62.15%. That reduces max-search frequency,
but increases quantizer passes by 37.85–45.32%. No case improves completion
cycles against the ordinary pipelined max-then-encode baseline under these
assumptions. With one vector/cycle and eight raw slots, the baseline finishes
at cycle 8,199; speculation finishes at 9,096–14,478 and stalls for 896–6,272
cycles. With at least 16 slots, stalls disappear but throughput does not improve.
Two-cycle ingress also gives no completion gain.

The separate common INT8 output compression adds relative MSE 5.04e-5
against the operand-quantized convolution. Operand quantization itself has
relative MSE 4.59e-3 against the FP32 convolution. These local discrepancies
do not establish acceptable final generation quality.

## Interpretation

Simple previous-vector prediction is not a promising throughput optimization
for this stream and FIFO-retirement contract. Fewer max searches alone cannot
justify an energy claim: extra encoding, larger retention, threshold logic,
metadata and replay resources need physical costs. A fused producer or a
different output cadence may change the trade-off, and should be tested as a
separate schedule rather than inferred from CPU/CUDA timing.

[PsumQuant](https://proceedings.mlr.press/v306/hwang26a.html) already predicts
live partial-sum scales using prepared projections and prices max-tree delay
buffers. Exact acceptance here preserves a declared quantized baseline; it
does not establish novelty or a quality advantage over that method.
