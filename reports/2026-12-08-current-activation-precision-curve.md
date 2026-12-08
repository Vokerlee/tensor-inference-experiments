# Current decoder precision curve with fixed prepared weights

On the reused 128×128 decoder crop, current8 gives pixel PSNR 49.94 dB,
the stronger component8 control gives 50.05 dB, component6 gives 41.33 dB,
and component4 gives 30.52 dB. All four complete forwards succeed. These are
accuracy/cost reference points, not a chosen acceptable quality budget or a new
adaptive algorithm.

## Controlled current execution

Modify the same 24 ordinary 3×3 convolutions. Keep their prepared W8 codes,
FP16 coordinate state, K/column order, inverse and bias order fixed. Other
decoder operations remain native. Each case recomputes scales from its own
propagated inputs; no per-network activation calibration or selected-layer
precision tuning is used.

The original current8 control uses the coherent signed-difference A8 guard
with the integrated packed receiver. Component8 uses the full component range
for statically admitted two-product orbits. Component6 and component4 apply
the corresponding universal activation widths, with the original coherent
form on fallbacks. These are the same fixed controls as the earlier frozen
[headroom screen](2026-12-08-activation-precision-headroom.md).

Native CPU output matches the preserved reference exactly. Current8 also
matches its historical full-current output words and all 24 layer input/output
paths. The other cases deliberately change activation grids. Every case retains
all 24 current layer records and work counters; no output tensor is archived.
Exploratory source overrides use a different logical grid, including two forms
for selected orbits. Old three-code headers are not exported or advertised as audited.

| Policy | Raw relative L2 | Maximum raw error | Pixel MSE | Pixel PSNR, dB |
|---|---:|---:|---:|---:|
| current8 | 0.007895 | 0.073730 | 0.0000101302 | 49.9438 |
| component8 | 0.007843 | 0.060547 | 0.0000098882 | 50.0488 |
| component6 | 0.021852 | 0.236816 | 0.0000735888 | 41.3319 |
| component4 | 0.077360 | 0.486328 | 0.0008875440 | 30.5181 |

Pixel conversion uses the established BF16 scale/offset/clamp before comparison
with the same native reference. Local operator SSE ratios from frozen inputs
do not substitute for this current trajectory. Conversely, these crop-level
pixel metrics do not establish perceptual, semantic or population-level quality.
Lower precision may still be useful under a declared tolerance; it is not free.

## Hardware and evidence limits

Every case still executes native INT8 K256/N128 products. Smaller activation
integers do not automatically pack source storage, double K or change the
physical input/output interface. A deployable lower-bit mode would need paid
packing/decoding, an explicit matrix datapath and control/service costs. Neither
CPU duration nor pixel quality establishes target energy or inference speed.

The cached decoder alone is loaded through meta/per-tensor assignment. No new
checkpoint, encoder, denoiser, capture or output tensor archive is created.
The run peaks at 2,684,874,752 bytes and records 570 soft `memory.high` events,
with zero hard-limit or OOM events under the 3 GiB cap. Future work should reuse
these statistics and repeat a complete forward only for a new justified policy.

[Complete campaign, prototypes and resources](statistics/2026-12-08-current-activation-precision-curve/README.md)
preserve the four outputs' identities, 96 layer records, source/input hashes
and the exact historical-control checks.
