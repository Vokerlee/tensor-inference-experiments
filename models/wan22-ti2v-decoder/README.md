# Wan2.2 TI2V decoder

[Lane-composed filters](../../reports/2026-12-09-lane-composed-filters.md)
save only 288 further products for single-row cohorts, four for one four-row
cohort, and none for larger tested cohorts. Explicit weight rebuilding requires
213.3 times the avoided issue/return payload. These are retained weak-variant
results under the declared common-fine-grid rule, not a general impossibility.

[Bounded short-filter catalogue](../../reports/2026-12-09-bounded-filter-catalogue.md)
reproduces all 126 prior native calls and row decisions from clean public source.
Forty additional entries save 2,544 products (0.548%) beyond the augmented menu,
but every adopted row adds three source additions per lane and a seventh output
contribution relative to direct execution. These are source opportunities before
bank, observation and reconstruction costs, not measured energy.

[One-mixed-source filtering](../../reports/2026-12-09-single-mix-filters.md)
reuses 126 native calls from 18 available layers over three clips. All recorded
within-call pairs are re-encoded as current A8/POT/G256 source views; this is
not the earlier P6/G128 cache grid or a changed-state replay. The added family
saves 6,332–6,344 N128-weighted vectors, 1.344–1.349% beyond the specified
strong menus, before guard/bank costs. Every row plan and per-clip count is
retained; no additional generation, task-quality or energy result is claimed.

Pinned configuration and shape-only evidence for the decoder component.


## Decode-path profile,2026-11-30

Checkpoint: `Wan-AI/Wan2.2-TI2V-5B-Diffusers` at `b8fff7315c768468a5333511427288870b2e9635`.
Meta input: `[1, 48, 3, 16, 16]`; output: `[1, 3, 9, 256, 256]`.
The complete executed decode path contains5,568,657,555,456 dense matrix/convolution
MACs and116 convolution events. Spatial3x3 shape
candidates account for98.7201%; full3x3x3
candidates account for85.3578%.

These percentages are decoder-only mathematical work, not whole-generator
energy or speed. Independent Torch dispatch FLOPs agree with the inventory.
No weights or activation values were executed. Repeated causal chunks remain
separate; shape candidacy alone does not prove transform legality/efficiency
across cache boundaries or acceptable quantization error.

[Complete immutable profile](../../reports/statistics/2026-11-30-decoder-geometry/wan22-decoder-meta-20261130-clean.json.gz),
[archive and hashes](../../reports/statistics/2026-11-30-decoder-geometry/README.md),
[reproduction](../../docs/generative-decoder-profiles.md).

## Real encoded-video integer controls,2026-12-01

[Complete measured controls](../../reports/2026-12-01-wan-temporal-controls.md)
use nine resized256x256 RGB frames from a real short clip, its encoded
posterior mode, and actual pretrained weights. Native instrumentation is
bit-identical to the unmodified decode. All100 decoder Conv3d call shapes/MACs
match the archived complete-path meta profile; that earlier profile also
includes other operations. Within-call temporal pairs cover70.9983% of its
full matrix/convolution MAC denominator, not an energy share.

| Current source / prepared weights | Image PSNR vs native, dB | Fewer partial vectors vs matched zero-aware direct |
|---|---:|---:|
| INT6 / INT7 | 38.9229 | 15.8300% |
| INT7 / INT7 | 44.3883 | 10.9706% |
| INT8 / INT7 | 47.9898 | 0.2337% |

Guarded/forced-direct full raw and image arrays are byte-identical at each
source precision. Narrower source formats trade fidelity for representable
transforms. Conditional work excludes no transform/queue/weight cost by
assertion: those costs remain unpriced, so the percentages are not energy
or speedups. One clip is a feasibility witness, not a population/task-quality
evaluation. [Preserved inputs, outputs, masks and hashes](../../reports/statistics/2026-12-01-wan-temporal-controls)
include all nine complete video cases and unfavorable outcomes.

## Dynamic precision/path controls,2026-12-01

[Actual full-video co-selection and causal controls](../../reports/2026-12-01-wan-headroom-controls.md)
retain INT8 direct input unless a lower precision permits a cheaper exact
temporal transform. Seven-bit-floor co-selection gives47.5100dB/114,222,573
partial vectors; the simple A7-paired/A8-singleton control gives46.3988dB/
114,229,954. Six-bit-floor co-selection gives46.3786dB, versus42.6205dB for
that causal shape-only control at similar conditional work. Full selected-
direct raw/images match byte for byte. Extra candidate encoding, range checks
and memory/queue costs remain separate.

## Stronger controls and another input,2026-12-01

[Prepared-weight-only controls](../../reports/2026-12-01-wan-weight-controls.md)
reduce the apparent incremental benefit: dynamic7/6 gains0.4453/1.5597dB
over weight-only precision at nearly matched vector work on the development
clip. Singleton INT8 alone explains part of the earlier uniform comparison.

[Independent OpenCV video](../../reports/2026-12-01-wan-heldout-controls.md),
frames120–128 resized/cropped256-square, repeats unchanged policies and all90
selected convolutions. Dynamic7/6 gives44.3628/43.3433dB vs native, adding
0.4092/1.6779dB over prepared-weight-only7/6. Conditional partial vectors
fall11.0758%/15.7423% relative to A8 direct; use exact report/CSV values.
This remains a two-clip numerical witness, without population task quality.

The original-RGB reconstruction is a separate denominator. Native/A8/dynamic7
PSNR is36.3278/36.1456/36.0923dB on the development clip and
30.4804/30.3921/30.3265dB on the other clip. Stored per-frame results and
temporal first-difference diagnostics do not substitute for perceptual video
quality, generation FID or semantic scores. All media/RGB/latent/output
arrays, source snapshots and complete counters are preserved in linked reports.
No device energy or current FP8-mode speedup follows from proposed INT8 work.


## Native producer-codec and product validation, 2026-12-01

[Complete development-clip evidence](../../reports/statistics/2026-12-01-wan-bear-native-complete) preserves explicit native GEMM and integer CUDA source encoding with unchanged full A8/min7 outputs. Packed continuation payload is 974,217,654 bytes versus 1,722,946,944 raw BF16 bytes for supplied padded call sources. This is a representation count, not measured physical traffic, graph-cache retention or energy. Strict hybrid backend comparisons also preserve all arithmetic/source counters.

[Second-clip native evidence](../../reports/statistics/2026-12-01-wan-vtest-native-complete) independently repeats all four complete modes, 360 changed calls and exact original-precision output comparisons. Pixel PSNR remains a reconstruction diagnostic, not population video quality.

[Complete native receiving, bear](../../reports/statistics/2026-12-01-wan-bear-native-receiver) additionally validates the indexed integer receiver in fixed-five/min7 execution: full outputs and arithmetic/source counters match the earlier Torch receiver, with explicit cumulative temporary index capacity. This establishes backend semantics, not hardware scheduling or energy.

[Complete native receiving, vtest](../../reports/statistics/2026-12-01-wan-vtest-native-receiver) additionally validates the indexed integer receiver in fixed-five/min7 execution: full outputs and arithmetic/source counters match the earlier Torch receiver, with explicit cumulative temporary index capacity. This establishes backend semantics, not hardware scheduling or energy.

## Native temporal dependency horizon,2026-12-01

[Version-pinned structural analysis](../../reports/statistics/2026-12-01-wan-temporal-structural-support) reaches39 latent frames (lag38); an interior latent frame can affect154 output frames. Dependency propagation agrees with three impulses executed through the installed decoder's actual cached control flow in a reduced positive linear surrogate. This describes possible temporal reach, not pretrained error amplification. A161-frame clip barely extends beyond startup influence, and stateful precision controllers require a separate extended graph.


## Conditional bank-read geometry

The [four-decoder bank model](../../reports/statistics/2026-12-02-decoder-banked-feeder) records all layouts/packing cases from the pinned geometry. These address-only phase counts do not measure numerical quality, traffic, latency or energy.


## Transform-axis and output-work geometry, 2026-12-04

In the pinned causal-chunk profile, spatial F2 is no worse than full3D on16.823% of the full3D-eligible MACs for both K128 andK256. An all-axis-subset screen provides negligible additional partial-vector benefit over direct/spatial/full3D. Per-call tails, input transforms, weight representations and external output arithmetic remain essential costs.

[Complete comparison and assumptions](../../reports/2026-12-04-winograd-reduction-and-output-cost.md),
[all per-operator statistics](../../reports/statistics/2026-12-04-winograd-reduction-axis-costs/README.md).

## Exact-code cache comparison

[Unchanged P6 cache-code differences](../../reports/2026-12-08-wan-cache-code-deltas.md)
cover 126 sampled calls in eighteen layers across bear, vtest and long vtest.
Strong raw compression leaves a 3.87% horizontal / 3.46% temporal increment.
Padding is excluded. Layer-weighted projections remain estimates from native
windows, rather than complete measurements of a changed P6 cache.

[Predictive cache pairs](../../reports/2026-12-08-wan-predictive-cache.md) improve
selected matched-rate source-error curves. A bounded integer observer enforces
local source SSE, but its strict-P6 storage budget loses after metadata. These
are native-input samples; receiving error, video quality and energy are unmeasured.
