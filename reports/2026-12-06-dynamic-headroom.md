# Current-window source headroom works numerically, with limited fidelity/work gains

A complete-decoder prototype now chooses source headroom from current metadata,
without per-layer activation calibration or additional receiving products. The
exponent-only observer at a1/32 additional-alignment tolerance reduces issued
vectors by7.28%/5.36% against h6 on the two reused256px conditions, with slightly
better image PSNR. Strong raw-A8 and fixed-h1 controls remain essential: current
source certificates alone do not select a universally superior inference path.

## Executed mechanism

Producer pixel128 cells emit alternative16-bit metadata words. Exponent-only
uses the quantizer's existing exponent/ZERO tags without another code scan. L1
adds absolute-value/reduction/leading-bit observation; energy-log adds squared-code
reduction. Neither needs an original-BF16 residual/error tap. Current headers are
built before gathering overlapping windows, then reused for output-panel visits.

For each source window/K256 group, a metadata certificate selects the first
accepted h0..h6. Only the chosen alignment is executed; one separable integer F2
transform follows. Exact normalization, prepared W8 banks, product retirement,
FP32 inverse and BF16 layer boundaries retain their established contracts.
The current scope's choices use h0..h3. No receiving GEMM or seven candidate
transforms select precision. An uncertified window aborts explicitly; no unchecked
h6 or unpriced BF16 fallback is silently substituted.

One global tolerance of1/16 or1/32 is fixed for all selected layers. It bounds
additional alignment relative to already POT8 encoded source, excluding initial
quantization, weights and subsequent network propagation. It is not a network
accuracy guarantee. Generic norm-based live precision selection has prior art,
including [ResQ](https://arxiv.org/html/2308.09511v1); the current implementation
and inequalities do not by themselves establish novelty.

## Complete256px decoder comparisons

Every run changes only the same six ordinary C512 residual convolutions. Other
layers remain unchanged. Prepared W8 banks match across source policies. Each run
also executes the original CPU decoder and raw post-transform A8 control; raw
output bits remain invariant within a condition/resolution. Conditions are two
previously captured cropped latents, not a new independent generation dataset.

| Source mode | Condition0 vectors | PSNR,dB | Condition1 vectors | PSNR,dB |
|---|---:|---:|---:|---:|
|Raw post-transform A8|786432|58.03324|786432|50.22530|
|Fixed h1|1071516|57.75145|1110060|50.48349|
|Fixed h6|1234728|57.60143|1237660|50.45315|
|Exponent-only,1/16|1102616|57.68696|1092832|50.10121|
|Exponent-only,1/32|1144868|57.85943|1171328|50.53100|
|L1 plus peak,1/16|1095368|57.68765|1074868|50.08621|
|L1 plus peak,1/32|1136520|57.57479|1146472|50.49197|
|Energy-log,1/16|940400|56.23304|925348|48.25935|
|Energy-log,1/32|1101316|57.78932|1077324|50.15153|

Fixed h1 comes from the earlier [fourteen fixed-mode controls](2026-12-06-propagated-headroom.md).
The new h6 repeats preserve previous final bits, quality and logical work exactly.
The128px L1/1/16 pilot has263412 vectors and57.38847dB, versus h6's288684 and
57.51176dB. Thus even the sign of a fidelity change must not be extrapolated
between correlated resolutions.

## What the stronger controls show

For condition0 at both measured resolutions, raw A8 has fewer issued vectors and
smaller image MSE than every measured producer variant. On condition1 the partial
vector/image-MSE frontier includes raw A8, fixed h1, L1/1/32 and exponent-only/1/32.
The summary also retains all h0..h6 fixed controls and other dominated variants.
This is not an energy frontier: frontend work, memory/reuse and observer costs
are excluded from those two axes.

Compared with exponent-only, L1 saves0.66–2.12% of its issued vectors in the four
matched256px comparisons. It adds observer work and does not consistently improve
fidelity. Energy-log/1/16 cuts h6 vectors by roughly24–25%, but loses1.37/2.19dB.
A certified source bound can therefore coexist with an unattractive final-network
tradeoff; the certificate has not failed, its error domain is different.

Exponent-only/1/32 avoids a new code-moment observer. Its12288 source windows
require29153/26992 candidate-bound checks in the two conditions before transformation.
Those checks and metadata service still need a paid target implementation. The
reference's221184 producer-cell visits include overlapping patch grids, versus
98304 geometrically distinct input pixel128 cells across the six layers. These
counts are neither interchangeable nor physical SRAM accesses. Window metadata
and decision-cache reuse do not establish free hardware retention.

Every extra matrix vector still carries256 LHS bytes and128 FP32 output scalars.
Exponent-only/1/32 uses45.58%/48.94% more vectors than raw A8, despite its reductions
from h6. Source representation, frontend arithmetic or reuse must demonstrably
pay that difference before claiming an accelerator-level benefit.

## Representation must respect other consumers

These runs preserve BF16 tensors for all nonmatrix consumers. Inspection of the
hash-bound Diffusers0.35.2 `ResBlock` shows its input also reaches residual addition;
its SiLU output feeds the second convolution. Replacing the whole block input
with dequantized producer codes would additionally change the residual branch,
and is not the algorithm validated here. A compact feeder copy does not by itself
remove the original tensor or halve the graph's memory footprint.

A representation comparison must therefore account for consumer graph, tensor
lifetime and actual release conditions, as well as local source/weight/result
capacity. This is separate from changing alignment headroom. It provides a
concrete next control for the existing shared-memory comparison, without another
round of tolerance tuning solely to improve one captured condition.

## Verification and retained evidence

Eighty-five affected pipeline tests and five independent-audit tests pass. Tests
cover channel tails, exact fixed-mode controls, batching invariance, one transform
after selection, exponent-only operation without code scans, unavailable-bound
rejection and tampered/nonminimal decisions.

Fifteen saved-output audits recompute8404992 output words and22413312 logical
rows. Thirteen independent metadata audits decode packets and replay150528
current-window choices without the producing selector or receiver. Neither audit
independently re-executes the full neural network or source encoder. All measured
choices are certified; no fallback work is omitted.

The [complete evidence capsule](statistics/2026-12-06-dynamic-headroom/README.md)
retains44 compressed reports,81 attachment references, current packet/decision
records, output arrays and execution/summary code. Maximum RSS is1439776KiB under
a1800M/no-swap/two-CPU scope. No model is downloaded/copied. CPU duration is a
research diagnostic, not target latency. No target energy or full-generation
quality is measured, and the six modified layers'25.24% dense3x3 MAC share is not
an energy or complete-request fraction.
