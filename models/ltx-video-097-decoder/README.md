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
