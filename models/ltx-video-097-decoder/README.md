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
