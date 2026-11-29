# Spatial quantization before integer Winograd transforms

Exploratory, 2026-11-30. [Complete evidence](statistics/2026-11-30-winograd-integer-input/README.md)
and [regenerated tables](2026-11-30-winograd-integer-input/decoder-cases.csv)
preserve the numerical results, including weaker variants. This comparison
reuses one captured SANA decoder input; it is not a held-out quality study.

## Numerical contract

The new path quantizes a complete spatial window before a fixed integer
shift/add input transform, then rounds transformed coefficients to INT8.
Source groups may contain 256 or 32 channels. Fine groups are reconciled into
one power-of-two scale per final physical K256 operand group. Integer codes
feed the consumer directly without a second floating-point observation.
Transformed weights use the existing integer preparation; inverse transforms
remain FP32. This is not a fully integer convolution pipeline.

The K256 consumer is a proposed INT8 contract, not an assertion that FP8
support implements integer arithmetic. Executed Torch/CUDA time does not
represent hardware cycles or energy.

## Observations

All rows alter 24 eligible convolutions. PSNR compares final clipped images
against the unchanged decoder at unit range; higher is closer.

| Transform | Activation preparation | Image PSNR, dB | Issued partial vectors |
|---|---|---:|---:|
| F2 | Existing post-transform INT8 | 49.7638 | 62,423,040 |
| F2 | Spatial INT8, group256 | 48.5664 | 62,423,040 |
| F2 | Spatial INT8, group32 | 49.1476 | 62,423,040 |
| F2 | Spatial INT4, group32; INT8 operands | 33.5034 | 62,423,040 |
| F4 | Existing post-transform INT8 | 42.2367 | 35,112,960 |
| F4 | Spatial INT8, group256 | 41.8046 | 35,112,960 |
| F4 | Spatial INT8, group32 | 41.9482 | 35,112,960 |

Finer source scales partly recover the F2 fidelity lost by coarse spatial
quantization. They require more scale observations, metadata and reconciliation.
Source INT4 substantially increases output error on this input and does not
reduce the final INT8 operand-vector count. F4 uses fewer issued partial
vectors but has a larger numerical discrepancy than F2 in these runs.
Neither observation establishes task-quality acceptability or energy savings.

## Storage and transfer boundary

The current source encoding is window-local: overlapping pixels are quantized
again in each window. Recorded source payload includes those repeated windows
and channel padding. It is not unique-source SRAM traffic or a compressed
producer buffer. A reusable producer-grid representation needs separate
alignment and traffic evaluation.

The [conditional transfer table](2026-11-30-winograd-integer-input/conditional-transfers.csv)
includes INT16 scale metadata and fixed 256-byte transactions. Group-aligned
INT8 with a scale may occupy as many transactions as BF16; concatenating groups
can recover savings but needs buffering and a compatible consumer. The source
and final-operand rows describe alternative materialized edges. They are not a
complete load/transform/store schedule and must not be added as measured traffic.

## Reproduction limits

The archive contains two complete reports, nine case containers including
the duplicate unchanged reference, and eighteen logical attachments. The
report generator independently recalculates aggregate and per-input metrics.
The four-input followup is a separate campaign; its results are not
included in this discovery table. No FID, perceptual acceptance,
complete-generator energy share, bank-conflict schedule or chip measurement
is established here. Quantization before Winograd itself is an existing
technique; these experiments test a specific numerical contract.
