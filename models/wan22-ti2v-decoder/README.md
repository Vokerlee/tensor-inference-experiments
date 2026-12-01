# Wan2.2 TI2V decoder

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
direct raw/images match byte for byte. Prepared-weight-only controls and
independent video conditions remain outstanding; one reused clip does not
establish generality or target energy savings. Extra candidate encoding,
range checks and memory/queue costs remain separate.
