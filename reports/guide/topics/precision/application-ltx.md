# Precision · application · ltx

[Quantization, formats and numerical precision](../precision.md) · [Reading order](../../README.md#reading-order) · [Day links](../../../catalogue/README.md)

| Read | Role | Report | Finding or title | Basis |
|---|---|---|---|---|
| P1 | application | [2026-12-20-ltx-silu-conv-precision-transfer](../../../statistics/2026-12-20-ltx-silu-conv-precision-transfer/README.md) | LTX precision transfer across SiLU and convolution. Check downstream retention and the imposed tolerance. | reviewed |
| P2 | application | [2026-12-07-ltx-error-factors.md](../../../2026-12-07-ltx-error-factors.md) | LTX FFN refinement gains survive the fixed-weight-grid ablation | limits |
| P2 | application | [2026-12-20-ltx-inplace-format-handoff](../../../statistics/2026-12-20-ltx-inplace-format-handoff/README.md) | In-place BF16-to-E4M3 handoff in an exact RMS receiver | comparison |
| P2 | application | [2026-12-20-ltx-spatial-precision-masks](../../../statistics/2026-12-20-ltx-spatial-precision-masks/README.md) | Position-dependent precision under overlapping LTX readers | comparison |
| P2 | application | [2026-12-20-ltx-stencil-precision-table](../../../statistics/2026-12-20-ltx-stencil-precision-table/README.md) | A static precision table for LTX source stencil classes | comparison |
| P3 | application | [2026-12-04-bf16-integer-tail-power](../../../statistics/2026-12-04-bf16-integer-tail-power/README.md) | Lookup/shift tail-power statistics on native LTX rows — 4 December 2026 | title |
| P3 | application | [2026-12-07-ltx-affine-step-quality.md](../../../2026-12-07-ltx-affine-step-quality.md) | Complete-step affine precision and branch-coordinate controls | title |
| P3 | application | [2026-12-07-ltx-error-factors](../../../statistics/2026-12-07-ltx-error-factors/README.md) | Fixed-W8 versus remaining LTX error | title |
| P3 | application | [2026-12-07-ltx-folded-mean-step](../../../statistics/2026-12-07-ltx-folded-mean-step/README.md) | Complete-step floating-offset mean variants | title |
| P3 | application | [2026-12-07-ltx-fp32-range-step](../../../statistics/2026-12-07-ltx-fp32-range-step/README.md) | Complete-step FP32 range/reciprocal variants | title |
| P3 | application | [2026-12-07-ltx-unequal-coordinate-quality](../../../statistics/2026-12-07-ltx-unequal-coordinate-quality/README.md) | Unequal coordinate precision: complete LTX step | title |
| P3 | application | [2026-12-07-ltx-unequal-coordinate-quality.md](../../../2026-12-07-ltx-unequal-coordinate-quality.md) | Unequal branch-coordinate precision on a complete LTX step | title |
| P3 | application | [2026-12-08-ltx-code-deltas](../../../statistics/2026-12-08-ltx-code-deltas/README.md) | Contiguous LTX code differences and strong lossless controls | title |
| P3 | application | [2026-12-08-ltx-code-deltas.md](../../../2026-12-08-ltx-code-deltas.md) | Contiguous LTX code differences beyond ordinary compression | title |
| P3 | application | [2026-12-08-ltx-hysteresis.md](../../../2026-12-08-ltx-hysteresis.md) | Deadband holds trade source error for fewer operand changes | title |
| P3 | application | [2026-12-16-ltx-fp8-exception-prefix](../../../statistics/2026-12-16-ltx-fp8-exception-prefix/README.md) | Causal FP8 exception descriptors on retained LTX panels | title |
| P3 | application | [2026-12-18-ltx-refinement](../../../statistics/2026-12-18-ltx-refinement/README.md) | Reversible early return for a guarded Winograd inverse | title |
