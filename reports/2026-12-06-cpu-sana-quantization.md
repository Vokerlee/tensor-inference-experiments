# Compact producer inputs stay close in pixel fidelity but require extra products

The complete small-resolution SANA decoder runs with six ordinaryC512 residual
convolutions replaced by either matched post-transformA8 or producer-sidePOT8.
Both use identical preparedW8 banks and early FP32 inverse association. Producer
pixel error remains small in this test, but its actual product work rises by
46.8% at128px and57.0% at256px. The second product is concentrated in the second
convolution of each block. This is a useful numerical gate and cost observation,
not an established energy improvement or completed adaptive policy.

## Controlled execution scope

Each condition is a center crop of the same previously captured32×32 latent:
4×4→128px and8×8→256px. The complete159,223,171-parameter BF16 decoder executes,
including nonlinearities, normalization, residuals and subsequent layers. Only
`up_blocks.2.{1,2,3}.conv{1,2}` change. No activation calibration, fine-tuning or
extra receiving product selects a mode. The fresh CPU original reproduces its
[reference](statistics/2026-12-06-cpu-sana-references/README.md) exactly.

These six layers represent25.236% of observed dense3x3 MACs at either resolution:
14,495,514,624/57,439,420,416 at128px and57,982,058,496/229,757,681,664 at256px.
This denominator excludes other operations; it is not an energy/request share.
The two crops are correlated conditions, not independent samples or1024px image
subtiles. Their geometry and digit frequencies must not be extrapolated to all
resolutions, models or full-image generation quality.

Raw-post8 transforms unchanged BF16 inputs in FP32, then chooses a containing
linearA8 scale per row/K256. Producer-pre8 first encodes each pixel/channel128
cell on a live POT8 grid, reconciles each window/K group with six headroom bits,
normalizes exact trailing zeros and emits low/high radix256 digits as needed.
Both execute actual CPU INT8/INT32 products with K256/N128 padding. Source scales
and identical preparedW8 scales retire before the same inverse. Software patch
batches and prepared banks are oracle workspace, not extra free target SRAM.

## Final fidelity and actual receiving work

PSNR uses BF16 denormalization/clamping and unit-range image MSE against the
fresh original. RelativeL2 uses raw decoder outputs. Original BF16 weights differ
from W8; original-versus-quantized error includes weight and activation changes.
The comparison between the two quantized policies holds prepared weights fixed.

| RGB size | Raw-post8 PSNR | Producer-pre8 PSNR | Raw relativeL2 / producer relativeL2 | Raw / producer issued vectors |
|---|---:|---:|---:|---:|
|128|57.7597dB|57.5118dB|0.0029186 /0.0030226|196,608 /288,684|
|256|58.0332dB|57.6014dB|0.0029832 /0.0031987|786,432 /1,234,728|

Producer image MSE is1.05875× and1.10454× its matched raw control. All observed
coordinate rows need at least one product; no complete-row sparsity saving occurs
in these six layers. Two-product rows total92,076/196,608 at128px and
448,296/786,432 at256px. The old frozen-patch ratio was not extrapolated: these
counts come from activations propagated through each modified decoder.

## Layer role changes the second-product frequency

| Residual block |128px conv1 /conv2|256px conv1 /conv2|
|---|---:|---:|
|up_blocks.2.1|21.56% /72.52%|24.64% /82.43%|
|up_blocks.2.2|23.46% /67.49%|30.11% /82.80%|
|up_blocks.2.3|32.31% /63.65%|43.86% /78.18%|

The pinned implementation has SiLU between conv1 and conv2, and RMS normalization
plus a residual after conv2. Those structural differences help define follow-up
measurements; the table alone does not establish a causal SiLU explanation.
There is also a resolution effect. A single global digit ratio or an offline
fixed layer rule would hide this variability.

The small final error does not prove that every local disturbance contracts,
or identify error cancellation. Such claims require paired local/reference and
propagated-error measurements with compatible normalization, as opposed to
comparing unrelated relative errors at different tensors.

## Evidence and implication

[Complete evidence](statistics/2026-12-06-cpu-sana-quantization/README.md) preserves
two comparisons, independent saved-array/count audits, all modified outputs,
commands/logs and the summary generator. NumPy BF16 RNE independently reproduces
quality; geometry and zero/one/two multiplicities audit737,280 words and1,966,080
coordinate rows. Fifty pipeline tests plus an independent rounding test pass.
Probe peakRSS stays below1,414,720KiB with1800M/no-swap/two-core limits; no model
is downloaded or encoder loaded.

The numerical gate supports further investigation of compact source ownership
for ordinary convolutions. Extra LHS/products/fixed512-byte FP32 returns must
still compete with fewer source/weight transfers and programming actions.
Neither PSNR nor host duration is energy evidence. These tests establish no
population-level task quality, general online policy or independent novelty.
