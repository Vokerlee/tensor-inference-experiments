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
