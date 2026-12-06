# LTX-Video0.9.7 decoder

Pinned configuration and shape-only evidence for the decoder component.


## Decode-path profile,2026-11-30

Checkpoint: `Lightricks/LTX-Video-0.9.7-dev` at `2101082f5eb5540770a2df43747feadb6f69b889`.
Meta input: `[1, 128, 3, 8, 8]`; output: `[1, 3, 17, 256, 256]`.
The complete executed decode path contains751,526,215,680 dense matrix/convolution
MACs and45 convolution events. Spatial3x3 shape
candidates account for99.9968%; full3x3x3
candidates account for99.9968%.

These percentages are decoder-only mathematical work, not whole-generator
energy or speed. Independent Torch dispatch FLOPs agree with the inventory.
No weights or activation values were executed. Repeated causal chunks remain
separate; shape candidacy alone does not prove transform legality/efficiency
across cache boundaries or acceptable quantization error.

[Complete immutable profile](../../reports/statistics/2026-11-30-decoder-geometry/ltx-decoder-meta-20261130-clean.json.gz),
[archive and hashes](../../reports/statistics/2026-11-30-decoder-geometry/README.md),
[reproduction](../../docs/generative-decoder-profiles.md).


## Conditional bank-read geometry

The [four-decoder bank model](../../reports/statistics/2026-12-02-decoder-banked-feeder) records all layouts/packing cases from the pinned geometry. These address-only phase counts do not measure numerical quality, traffic, latency or energy.

## Native activation evidence,2026-12-02

[Native convolution captures](../../reports/statistics/2026-12-02-ltx-native-convolution-captures)
add real BF16 encode/decode observations using the same pinned checkpoint and
one nine-frame media-test clip at128×128 and256×256. Native outputs have shapes
`[1,3,9,128,128]` and `[1,3,9,256,256]`; corresponding latents are
`[1,128,2,4,4]` and `[1,128,2,8,8]`.

The45executedConv3d calls contribute105.829G and423.314G mathematical MACs,
respectively. These counts cover convolutions, whereas the older meta inventory
also counts explicit matrix/attention work and uses17output frames. Actual
sampled activations, native regions, positions and tails are retained; all
captured weights can be rehydrated exactly from the local checkpoint. Both
byte-checked repeats and independently audited fresh-restoration inputs pass.

The pinned decoder is noncausal. At256resolution, paired2×4×4region counts
include C1024/R4, C512/R16, C256/R128 and C128/R4orR1024. The number R counts
streamable common output regions, not a physical matrix-array M limit. Complete
paired regions account for83.5741% of convolution MACs; only up to eight regions
per call are numerically sampled. No whole-model optimization, energy or
representative video-generation quality is established by these native captures.

## Sampled encoded convolution controls, 2026-12-02

[Five fixed encoded paths](../../reports/statistics/2026-12-02-ltx-encoded-convolution-controls)
use the same 128×128 native capture, current per-group INT8 activation scales,
fixed prepared weights and common 2×4×4 output regions. Direct im2col, spatial
F2/SFC46, full 3D F2 and temporal F2 × spatial SFC46 preserve actual encoded
operands, products, inverse outputs and local errors. Both flat and temporal
factorized hybrid inverses are evaluated. This is a sampled operation study;
a complete modified decoder has not been evaluated by this capsule.

The hybrid reduces sampled dense N128 partial vectors from 326,784 for spatial
SFC46 to 223,744, but its local relative RMS improves in only 3 of 45 operations.
Unweighted median local relative RMS against FP64 convolution is 0.007415 for
spatial SFC46 and 0.009279 for the hybrid. These values do not summarize final
video quality. Extra transformed weights, inverse work, buffer lifetimes and
transfers must enter a hardware comparison before selecting either path.

Independent NumPy replay passes 297,027,584 bounded integer-dot results,
2,666,496 reference values and 15,998,976 inverse values. A fresh archive
restoration passes again, using checkpoint-rehydrated native weights and
fingerprint-checked external encoded weights. Fixed weight arrays are excluded
from the compact archive and can be regenerated with the documented producer.
Conditional zero-gated vector counts, array payloads and CUDA execution do not
establish executed gating, physical traffic, target speed or energy.

## Complete fixed-path decoder controls, 2026-12-02

[Full decoder evidence](../../reports/statistics/2026-12-02-ltx-full-encoded-decoder)
now executes all 45 eligible Conv3d calls on both captured latents, with original
outputs first reproduced byte for byte. Spatial SFC46 handles individual frames;
a second 256px control selects temporal F2 × spatial SFC46 for the 11 C256
convolutions and uses the spatial path for their odd temporal tails.

At 256×256 the spatial/hybrid controls issue 4,810,496/4,480,768 dense N128
partial vectors: a 6.8543% reduction. Native-reference pixel PSNR is
47.480708/47.189458 dB. Source-RGB reconstruction PSNR is 31.062539/31.065478 dB,
versus 31.175954 dB for the native decoder; the small difference between
quantized paths is not a validated quality improvement. The 128px spatial
control reaches 44.350389 dB native-reference fidelity and 26.898462 dB source
reconstruction fidelity, versus 26.940547 dB native source reconstruction.

Primary plus tail prepared code inventory increases by 6.2196% for the hybrid;
this is not physical traffic or target residency. Five full outputs, 225 call
records and 292 weight identities pass NumPy geometry/metric checks and fresh
restoration audits. Reconstruction errors retain their cross terms with the
native reconstruction error. These are one clip's fixed-path decoder controls,
not a live quality controller, representative video-generation assessment or
whole-generator energy improvement. Weight/transform/port costs remain required.

## Complete-request scope, 2026-12-02

[Configuration-only full request profiles](../../reports/statistics/2026-12-02-ltx-complete-request-work)
retain the text encoder, actual packed-latent transformer shapes and decoder,
with independently checked projection/convolution/attention counts. The pinned
transformer has 13,042,569,344 parameters; no numerical weights are loaded by
this profile. All 3,150 linear projection records include M/K/N and declared
BF16/FP8 interface capacities.

At the installed default 50 denoiser calls with classifier-free doubled batch,
128-token positive/negative prompt encoding and one decode, decoder MAC shares
are 0.180522% for 9×128×128, 0.251560% for 9×256×256 and 0.346181% for
161×512×704. Decoder counts include 24,379,392 conditioning projection MACs
beyond the convolution-only native capture counts. A decoder-only improvement
cannot therefore be treated as the same percentage of the complete request.

These dense mathematical work shares are not energy shares or proof of
compute-bound execution. Cold/cached prompt and 1/2/4/8/50-step variants remain
explicit; shorter scenarios do not establish valid distilled models. Both
independent shape-formula checks and fresh-restoration audits pass. Numerical
quality remains covered only by the separate native and fixed-path decoder
experiments, rather than by these meta profiles.


## Residual-branch projection scope in the complete generator

The [last-projection subset](last-projection-scope-2026-12-02.json), extracted by
`scripts/report_ltx_projection_scope.py` from the independently audited complete
request profile, contains48 FFN output projections and48 self-attention output
projections per denoiser call. Their outputs feed the installed transformer's
residual gates. Cross-attention output projections are separately listed and
are not included in the gated subset.

At50 denoising steps and guidance batch2, the gated subset covers21.974% of
cold-request matrix/convolution MACs for9×128²,30.626% for9×256² and28.134% for
the default161×512×704 video shape. This differs substantially from the small
complete-request decoder fraction. These are geometric coverage figures;
activation ranges, precision acceptance, generated-output quality and energy
are not measured by this subset report.

The FFN output weights have K16384,N4096 and self-attention output weights have
K4096,N4096. A full N128 FFN weight panel in INT8 already occupies2MiB before
source operands or metadata, so the shared2MiB argument memory cannot retain
that full panel together with the source. A K-strip schedule remains necessary.
No INT8 support, storage residency or cycle saving follows from MAC coverage.

## Native denoiser operands and local bounds, 2026-12-02

[Current-input projection evidence](../../reports/statistics/2026-12-02-ltx-causal-projection-risk)
adds real native positive/negative prompt encoding and a complete50-step,
9-frame256×256 generation trajectory. All50 states repeat byte for byte after
removing capture hooks. Steps0,24,49 retain four evenly spaced source/output,
gate and carried-residual rows for every gated projection:288 invocations,
1,152 sampled rows and96 fixed receiving weights.

Fixed W8/POT preparation uses checkpoint values without activation calibration;
current activation ranges determine K256 source scales. At a5% local
residual-relative norm budget, the stochastic bound accepts30,941 of36,864
output panels, whereas an actual-RNE-source-error deterministic bound accepts
14,192. These are different guarantee contracts, rather than a measured ranking
of rounding accuracy. The region, failure budget, source code realizations and
all four tested local norm budgets remain explicit in the capsule.

The portable numerical producer reproduces384 discovery array containers byte
for byte. Independent original and fresh-restoration replays each check96
weights,288 calls and94,371,840 code/RNG values. Portable native text encoding
also reproduces its container exactly; the corrected complete native producer
reproduces all390 capture containers. No model weights are stored in the131MiB
capsule. These sampled local bounds do not establish complete quantized-model
quality, source-traffic reduction, statistical PRNG independence or energy.

## Scale-format and receiving-arithmetic sensitivity, 2026-12-04

A [local receiver diagnostic](../../reports/statistics/2026-12-04-projection-scale-error-alignment)
uses48 sampled rows from12 native calls at the default161-frame512×704 geometry.
With fixed W8/POT receiving weights, a contained linear source grid reduces
ideal activation-output error relative to POT in all 48 rows, but reduces total
error relative to native weights in only42. Six rows lose part of the previous
weight/activation error compensation. After declared INT32 K256 partials, FP32
rescaling, bias and BF16 storage, the corresponding counts are44 and43.

These are local observations from one input, not a universal advantage or final
quality result. The first/last block selection, branch gates, receiving arithmetic
and native/fixed-weight references must remain explicit when reusing the finding.
The diagnostic report is archived; its full-resolution parent arrays are currently
local and are not supplied by the earlier small-input public evidence capsule.

## Native-source storage dispersion, 2026-12-04

The [packed source-storage capsule](../../reports/statistics/2026-12-04-bf16-source-storage)
contains all 288 sampled receiver calls from the default-sized native trajectory.
A max-relative eleven-bit reference preserves containing integer RNE codes, but
quantizer-only storage changes fractional observers. Optional BF16 escapes
restore the original source exactly.

Escape density differs sharply: self-attention output sources have 0.852% escaped
values and save 21.011% losslessly; FFN output sources have 13.497% escapes and
save 8.375%. These measurements describe the declared 32-value cells and one input,
not universal activation distributions. Headers, uint32 cell offsets and escapes
are included. A wider range, another cell shape or a calibrated lossless baseline
could change the ranking. There is no model-quality or physical-energy claim.

An [uncalibrated exponent-window control](../../reports/statistics/2026-12-04-bf16-storage-baselines)
changes the aggregate ranking on exactly those source rows. At 32 values per
cell it saves 14.410% losslessly versus 10.902% for ranks. Self-attention output
sources still favor ranks (21.011% versus 15.604%), whereas FFN sources favor
exponents (14.112% versus 8.375%). Increasing the exponent cell to 256 values
raises its storage saving to 21.897%, with different access granularity. These
are packed-byte measurements on one input, not a hardware energy ranking.

A [tail-power diagnostic](../../reports/statistics/2026-12-04-bf16-tail-power)
shows why preserving integer codes does not automatically preserve a controller.
For linear INT8 at a 2% relative source-error budget, original-source FP64
screening accepts 37,241 of 46,080 groups; a compact-source header/count bound
accepts 32,436. A separately stored, exactly audited tail-power upper recovers
all reference decisions in this diagnostic. The statistic costs producer work
and bytes; it does not certify receiving-output error or complete-model quality.

A [uint16 lookup/shift alternative](../../reports/statistics/2026-12-04-bf16-integer-tail-power)
avoids FP32 tail squaring in its producer recipe. With three retained mantissa
fraction bits and directed integer group alignment, the same linear INT8/2%
diagnostic accepts 37,193 groups, losing 48 source-reference choices rather
than the header/count bound's 4,805. All-finite-BF16 unit bounds and native
cell/group enclosures are exact-audited. This reduces statistic payload but
does not establish a complete hardware controller, model quality or energy gain.

A [direct linear precision-pair replay](../../reports/statistics/2026-12-04-linear-pair-storage)
preserves both INT8 and one chosen lower query in nine bits per source value.
However, a cheaper fine-only requantizer adds only 0.4995% summed source squared
error for INT4 on these same rows, while exact pair storage costs 12.403% more
bytes than fine-only INT8 with the same maximum headers. INT6/INT7 differences
are larger. At INT2, code differences coexist with equal summed source error.
These observations support comparing practical quality and physical costs;
exact code preservation alone does not establish an advantage.


## Transform-axis and output-work geometry, 2026-12-04

In the pinned17-frame meta profile, changing K128 toK256 increases the F2 full3D-no-advantage region from0% to42.616% of eligible MACs. A complete C1282×2×2 region atK256 uses64 partial vectors for either spatial or full3D F2, but80 versus112 external accumulation/inverse additions. This motivates charging the output path; it is not measured energy or new numerical quality evidence.

[Complete comparison and assumptions](../../reports/2026-12-04-winograd-reduction-and-output-cost.md),
[all per-operator statistics](../../reports/statistics/2026-12-04-winograd-reduction-axis-costs/README.md).

## Native projection roles have different sparse-extension coverage — 6 December

The [source-only format comparison](../../reports/2026-12-06-cross-model-extension-statistics.md)
uses 288 existing calls from the nine-frame, 256×256 native trajectory, with four
sampled rows per call at steps 0, 24 and 49. The global degree-eight A9 rule
refines 89.77% of last-FFN groups but only 7.78% of self-attention-output groups.
For FFN the fractions change from 94.90% to 88.26% and 86.14% over these steps;
attention fractions are 6.58%, 10.32% and 6.45%. These sampled steps are not
consecutive-time prediction evidence.

Full-A9 index/bitmap headers occupy 3.68% of LOW bytes for FFN and 11.07% for
attention. Avoiding failed S8 encoding trials can save source work, but all
captured consumers have 4096 outputs: extra precision also increases potential
resident-weight correction work. Source errors and packet bytes cannot decide
that joint tradeoff or predict generated-video quality. Every packet and source
statistic was independently reconstructed; compact errors, masks and headers
are preserved without new model downloads or receiving-weight copies.
