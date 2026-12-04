# SDXL image decoder

Pinned configuration and shape-only evidence for the decoder component.


## Decode-path profile,2026-11-30

Checkpoint: `stabilityai/stable-diffusion-xl-base-1.0` at `462165984030d82259a11f4367a4eed129e94a7b`.
Meta input: `[1, 4, 128, 128]`; output: `[1, 3, 1024, 1024]`.
The complete executed decode path contains5,235,196,297,216 dense matrix/convolution
MACs and36 convolution events. Spatial3x3 shape
candidates account for93.1086%; full3x3x3
candidates account for0.0000%.

These percentages are decoder-only mathematical work, not whole-generator
energy or speed. Independent Torch dispatch FLOPs agree with the inventory.
No weights or activation values were executed. Repeated causal chunks remain
separate; shape candidacy alone does not prove transform legality/efficiency
across cache boundaries or acceptable quantization error.

[Complete immutable profile](../../reports/statistics/2026-11-30-decoder-geometry/sdxl-decoder-meta-20261130-clean.json.gz),
[archive and hashes](../../reports/statistics/2026-11-30-decoder-geometry/README.md),
[reproduction](../../docs/generative-decoder-profiles.md).


## Conditional bank-read geometry

The [four-decoder bank model](../../reports/statistics/2026-12-02-decoder-banked-feeder) records all layouts/packing cases from the pinned geometry. These address-only phase counts do not measure numerical quality, traffic, latency or energy.


## Transform-axis and output-work geometry, 2026-12-04

Adding one-axis F2 alternatives atK256 leaves the row-primary partial-vector total unchanged in the pinned shapes, but lowers external accumulation/inverse additions11.137% and input-transform additions8.889%. These counts assume packed dense taps and source-transform reuse across output panels; no target energy or quantized inference was evaluated.

[Complete comparison and assumptions](../../reports/2026-12-04-winograd-reduction-and-output-cost.md),
[all per-operator statistics](../../reports/statistics/2026-12-04-winograd-reduction-axis-costs/README.md).
