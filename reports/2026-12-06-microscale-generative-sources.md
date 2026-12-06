# Integer microfactors are useful in some source roles, not universal

The compact integer-microfactor format improves source error against direct
linear5 on 131 of144 captured LTX final-FFN calls. It improves only four of144
self-attention-output calls and eleven of24 SANA operators per exploratory
input. A universal replacement for linear5 is therefore unsupported, despite
the favorable [complete ConvNeXtV2 runs](2026-12-06-integer-microscale-vision.md).
These source-only comparisons do not determine receiving or task quality.

## Fixed matched-source experiment

All seven quantizers see the same29687808 values in336 captured entries.
SANA contributes existing FP32 post-F2 coefficients; LTX contributes four
sampled native BF16-exact rows per projection call at steps0,24,49 of one old
50-step video trajectory. Every source identity matches the earlier
[source-format campaign](2026-12-06-cross-model-extension-statistics.md).
No new network/trajectory is executed or activation calibration performed.

Uniform5/6/8 use current K256 containing binary scales. Linear5 uses a current
containing FP32 scale and the same LOW4/extension opportunity. Integer FP4 uses
one current K256 binary anchor and nearest or containing G32 factors1..10.
An additional stronger control uses the engine's E2M1/G32 with unquantized
current FP32 scales. This is not the complete NVFP4/MXFP4 recipe; those arbitrary
microgroup scales cannot generally fold into one INT8 K256 product.

## Pooled source errors and declared bytes

The L2 metric pools squared reconstruction errors and reference energy within
each cohort. Most formats use ideal binary64 code*step decoding for evaluation;
free FP32-scale E2M1 uses the existing engine FP32 reconstruction graph.

| Source cohort | POT8 | POT6 | POT5 | Linear5 | Integer FP4 nearest | Integer FP4 containing | Free-scale FP4/G32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SANA input0 | 0.015808 | 0.065918 | 0.122997 | 0.088793 | 0.104914 | 0.121976 | 0.095757 |
| SANA input1 | 0.016419 | 0.067124 | 0.122593 | 0.091095 | 0.114817 | 0.128364 | 0.107370 |
| LTX self-attention output | 0.012603 | 0.050626 | 0.103994 | 0.070786 | 0.104517 | 0.112733 | 0.101099 |
| LTX last FFN projection | 0.025211 | 0.096546 | 0.193185 | 0.131389 | 0.112925 | 0.131499 | 0.096619 |

Nearest integer factors improve pooled source L2 by about14.1% versus linear5
in FFN, but worsen it about47.7% in the attention cohort and18.2%/26.0% in SANA.
Free-scale FP4 improves over the constrained format, but its source scales
and receiving graph have different costs. Comparing only the constrained
format with POT5 would omit a materially stronger established control.

| Cohort | Integer FP4 proposed B | Linear5 proposed B | Free-scale FP4 proposed B |
|---|---:|---:|---:|
| SANA input0 | 4690944 | 5049519 | 5591040 |
| SANA input1 | 4690944 | 5037880 | 5591040 |
| LTX self-attention output | 1234944 | 1418127 | 1474560 |
| LTX last FFN projection | 4939776 | 5063039 | 5898240 |

All relevant headers are included. Logical source counts do not multiply by
receiving N panels or charge physical transaction padding. The observer omits
output-work counters rather than inventing a receiving fanout. Runtime maxima,
encoding, source retention, ROM/scale ports and decoding still cost resources.

## Sparsity and next interpretation boundary

Quantized-zero G32 groups account for46596/46594 of279552 in SANA (about16.7%),
zero of73728 in LTX attention, and406 of294912 in FFN (about0.138%). These are
quantized zeros, not an attribution to structural zeros, padding or a particular
network operation. They contrast with about0.01% during the complete ConvNeXt
runs, but do not alone establish physical skip opportunities. Both integer
factor rules see identical sources here, unlike later hidden activations in
their separate complete-model trajectories.

The result supports role-dependent feasibility checks and runtime format choice,
not an offline layer schedule or a new generic quantization claim. Any selector
must price its observations/score work and validate actual receiving outputs;
lower source SSE does not guarantee smaller output error after multiplication.
The [evidence capsule](statistics/2026-12-06-microscale-generative-source/README.md)
preserves every per-row source error, counter and negative case. Twenty-four
affected source/format tests passed before execution. Artifact checks cover
stored metrics and hashes, not an independent full source encoder replay.
