# Quantization, formats and numerical precision

[Key and first reads](../README.md) · [Cross-references by day](../../catalogue/README.md)

**Finding.** An activation format that passes a local test can fail at the next convolution. Freeze the choice and test the receiving computation on held inputs.

**Limit.** The LTX tolerance was imposed. It does not establish an acceptable end-to-end video error.

**Evidence.** [activation representations](../../2026-11-22-activation-representations.md) · [ltx silu conv precision transfer](../../statistics/2026-12-20-ltx-silu-conv-precision-transfer/README.md)

Read P1 first. Historical descriptions marked title, comparison or limits use report headings. Check the linked study before drawing conclusions.

| Read | Role | Report | Finding or title | Basis |
|---|---|---|---|---|
| P1 | application | [2026-11-22-activation-representations.md](../../2026-11-22-activation-representations.md) | Compare activation representations and inspect 2:4 sparsity accuracy losses under the recorded inputs. | reviewed |
| P1 | application | [2026-12-20-ltx-silu-conv-precision-transfer](../../statistics/2026-12-20-ltx-silu-conv-precision-transfer/README.md) | LTX precision transfer across SiLU and convolution. Check downstream retention and the imposed tolerance. | reviewed |
| P2 | case | [2026-11-23-adaptive](../../statistics/2026-11-23-adaptive/README.md) | Adaptive precision and complete request statistics — 2026-11-23 | limits |
| P2 | case | [2026-11-23-decoder-feedback.md](../../2026-11-23-decoder-feedback.md) | Source feedback in a modern image decoder — 2026-11-23 | limits |
| P2 | case | [2026-11-23-paired-precision.md](../../2026-11-23-paired-precision.md) | Paired precision on modern models — 2026-11-23 | limits |
| P2 | case | [2026-11-23-spatial-feedback.md](../../2026-11-23-spatial-feedback.md) | Source activation feedback — 2026-11-23 | limits |
| P2 | case | [2026-11-24-activation-rounding.md](../../2026-11-24-activation-rounding.md) | Shared activation rounding: local error and complete-model behavior | limits |
| P2 | case | [2026-12-06-compatible-integer-modes.md](../../2026-12-06-compatible-integer-modes.md) | Compatible operator replay: exactness succeeds, mode diversity does not | limits |
| P2 | foundation | [2026-12-07-affine9-state-control.md](../../2026-12-07-affine9-state-control.md) | Strong input precision with plain FP16 state is a necessary joint control | limits |
| P2 | case | [2026-12-07-fp32-retirement.md](../../2026-12-07-fp32-retirement.md) | Bounded sparse correction preserves the FP32 array-output interface | limits |
| P2 | application | [2026-12-07-ltx-error-factors.md](../../2026-12-07-ltx-error-factors.md) | LTX FFN refinement gains survive the fixed-weight-grid ablation | limits |
| P2 | case | [2026-12-07-metadata-state-envelope.md](../../2026-12-07-metadata-state-envelope.md) | Encoded exponent feedback works locally, but does not beat plain FP16 here | limits |
| P2 | case | [2026-12-07-nested-binary-precision.md](../../2026-12-07-nested-binary-precision.md) | One shared binary encoder exposes a quality/work tradeoff | limits |
| P2 | case | [2026-12-19-activation-tie-routing](../../statistics/2026-12-19-activation-tie-routing/README.md) | When a component removed by normalization still controls a decision | comparison |
| P2 | application | [2026-12-20-convnext-full-panel-feedback](../../statistics/2026-12-20-convnext-full-panel-feedback/README.md) | ConvNeXt full-panel feedback with a reusable result slot | comparison |
| P2 | case | [2026-12-20-feedback-exact-lanes](../../statistics/2026-12-20-feedback-exact-lanes/README.md) | Can sparse exact lanes reduce the size of matrix feedback? | comparison |
| P2 | case | [2026-12-20-fp32-feedback-transport](../../statistics/2026-12-20-fp32-feedback-transport/README.md) | Exact FP32 feedback at a 256-byte transfer boundary | comparison |
| P2 | application | [2026-12-20-grn-fc2-feedback-precision](../../statistics/2026-12-20-grn-fc2-feedback-precision/README.md) | Repeated rounding of FC2 feedback records | comparison |
| P2 | application | [2026-12-20-grn-fixed-format-tail](../../statistics/2026-12-20-grn-fixed-format-tail/README.md) | Fixed and adaptive format choice inside the paid GRN tail | comparison |
| P2 | application | [2026-12-20-grn-half-beat-feedback](../../statistics/2026-12-20-grn-half-beat-feedback/README.md) | Do two half-beat feedback records change the FC2 schedule? | comparison |
| P2 | application | [2026-12-20-ltx-inplace-format-handoff](../../statistics/2026-12-20-ltx-inplace-format-handoff/README.md) | In-place BF16-to-E4M3 handoff in an exact RMS receiver | comparison |
| P2 | application | [2026-12-20-ltx-spatial-precision-masks](../../statistics/2026-12-20-ltx-spatial-precision-masks/README.md) | Position-dependent precision under overlapping LTX readers | comparison |
| P2 | application | [2026-12-20-ltx-stencil-precision-table](../../statistics/2026-12-20-ltx-stencil-precision-table/README.md) | A static precision table for LTX source stencil classes | comparison |
| P2 | application | [2026-12-20-sana-fc2-feedback-precision](../../statistics/2026-12-20-sana-fc2-feedback-precision/README.md) | Narrow feedback on the captured SANA FC2 branch | comparison |
| P2 | application | [2026-12-20-sana-feedback-exception-budget](../../statistics/2026-12-20-sana-feedback-exception-budget/README.md) | How many wide feedback exceptions fit in the SANA cohort? | comparison |
| P2 | application | [2026-12-20-sana-feedback-fifo](../../statistics/2026-12-20-sana-feedback-fifo/README.md) | In-order packet staging for SANA feedback exceptions | comparison |
| P2 | application | [2026-12-20-sana-feedback-format-menu](../../statistics/2026-12-20-sana-feedback-format-menu/README.md) | A fixed panel format for SANA feedback | comparison |
| P2 | application | [2026-12-20-sana-joint-skip-feedback](../../statistics/2026-12-20-sana-joint-skip-feedback/README.md) | Does a shared residual budget improve SANA skip and feedback formats? | comparison |
| P2 | application | [2026-12-20-sdxl-format-granularity](../../statistics/2026-12-20-sdxl-format-granularity/README.md) | A wider K packet has a different group-readiness condition | comparison |
| P3 | case | [2026-11-24-activation-rounding](../../statistics/2026-11-24-activation-rounding/README.md) | Activation rounding: preserved evidence | title |
| P3 | case | [2026-11-24-contracts](../../statistics/2026-11-24-contracts/README.md) | Complete cost and arithmetic-contract records — 2026-11-24 | title |
| P3 | case | [2026-11-30-output-quantization](../../statistics/2026-11-30-output-quantization/README.md) | Output quantization and speculative retirement evidence | title |
| P3 | case | [2026-11-30-output-quantization.md](../../2026-11-30-output-quantization.md) | Speculative partial-sum encoding: initial negative throughput result | title |
| P3 | case | [2026-12-01-f2-four-input-controls.md](../../2026-12-01-f2-four-input-controls.md) | Four-input F2 integer reconciliation and matched floating control | title |
| P3 | application | [2026-12-01-wan-bear-affine-temporal](../../statistics/2026-12-01-wan-bear-affine-temporal/README.md) | Affine temporal integer-transform screen: bear | title |
| P3 | application | [2026-12-01-wan-bear-common-scales.md](../../2026-12-01-wan-bear-common-scales.md) | Header-certified common temporal scales: bear | title |
| P3 | application | [2026-12-01-wan-bear-hybrid.md](../../2026-12-01-wan-bear-hybrid.md) | Four/five/direct hybrid with unchanged precision: bear | title |
| P3 | application | [2026-12-01-wan-headroom-controls.md](../../2026-12-01-wan-headroom-controls.md) | Live precision and temporal path co-selection | title |
| P3 | application | [2026-12-01-wan-vtest-affine-temporal](../../statistics/2026-12-01-wan-vtest-affine-temporal/README.md) | Affine temporal integer-transform screen: vtest | title |
| P3 | application | [2026-12-01-wan-vtest-common-scales.md](../../2026-12-01-wan-vtest-common-scales.md) | Header-certified common temporal scales: vtest | title |
| P3 | application | [2026-12-01-wan-vtest-hybrid.md](../../2026-12-01-wan-vtest-hybrid.md) | Four/five/direct hybrid with unchanged precision: vtest | title |
| P3 | application | [2026-12-02-wan-bear-posterior-activation-all-paired](../../statistics/2026-12-02-wan-bear-posterior-activation-all-paired/README.md) | Posterior activation-precision screen: bear, all-paired | title |
| P3 | application | [2026-12-02-wan-bear-posterior-activation-pilot](../../statistics/2026-12-02-wan-bear-posterior-activation-pilot/README.md) | Posterior activation-precision screen: bear, pilot | title |
| P3 | application | [2026-12-02-wan-bear-w8-affine-int32-plain8](../../statistics/2026-12-02-wan-bear-w8-affine-int32-plain8/README.md) | bear: w8-affine-int32-plain8 complete native affine replay | title |
| P3 | application | [2026-12-02-wan-vtest-posterior-activation-all-paired](../../statistics/2026-12-02-wan-vtest-posterior-activation-all-paired/README.md) | Posterior activation-precision screen: vtest, all-paired | title |
| P3 | application | [2026-12-02-wan-vtest-w8-affine-int32-plain8](../../statistics/2026-12-02-wan-vtest-w8-affine-int32-plain8/README.md) | vtest: w8-affine-int32-plain8 complete native affine replay | title |
| P3 | case | [2026-12-04-arithmetic-polarity](../../statistics/2026-12-04-arithmetic-polarity/README.md) | Arithmetic polarity: preserved activity characterization | title |
| P3 | case | [2026-12-04-arithmetic-polarity.md](../../2026-12-04-arithmetic-polarity.md) | Arithmetic polarity: a weak whole-vector activity result | title |
| P3 | application | [2026-12-04-bf16-integer-tail-power](../../statistics/2026-12-04-bf16-integer-tail-power/README.md) | Lookup/shift tail-power statistics on native LTX rows — 4 December 2026 | title |
| P3 | case | [2026-12-04-bf16-tail-power](../../statistics/2026-12-04-bf16-tail-power/README.md) | Tail-power summaries for later source quantization — 4 December 2026 | title |
| P3 | application | [2026-12-04-code-budget-vision](../../statistics/2026-12-04-code-budget-vision/README.md) | Code-only budgets in complete ConvNeXtV2 inference — 4 December 2026 | title |
| P3 | case | [2026-12-04-crossplane-scale-control](../../statistics/2026-12-04-crossplane-scale-control/README.md) | Cross-coordinate scale-sharing control | title |
| P3 | application | [2026-12-04-grn-precision-families.md](../../2026-12-04-grn-precision-families.md) | Runtime source precision at a global-normalization storage boundary | title |
| P3 | case | [2026-12-04-lossless-integer-partials.md](../../2026-12-04-lossless-integer-partials.md) | Lossless partial-vector storage with explicit rescale ordering | title |
| P3 | case | [2026-12-04-spatial-integer-resources](../../statistics/2026-12-04-spatial-integer-resources/README.md) | Spatial inverse resources and full-network integer evidence | title |
| P3 | case | [2026-12-04-spatial-integer-resources.md](../../2026-12-04-spatial-integer-resources.md) | Spatial inverse costs and matched full-network integer arithmetic | title |
| P3 | case | [2026-12-04-spatial-joint-modes](../../statistics/2026-12-04-spatial-joint-modes/README.md) | Joint source-row and precision allocation | title |
| P3 | case | [2026-12-04-spatial-joint-source-costs.md](../../2026-12-04-spatial-joint-source-costs.md) | Source preparation weakens the joint precision payback | title |
| P3 | case | [2026-12-04-spatial-precision](../../statistics/2026-12-04-spatial-precision/README.md) | Local spatial precision: complete model controls and audits | title |
| P3 | case | [2026-12-04-spatial-precision.md](../../2026-12-04-spatial-precision.md) | Local spatial precision, row elision and inverse placement | title |
| P3 | case | [2026-12-05-affine-source-controls.md](../../2026-12-05-affine-source-controls.md) | Current affine sources against matched scale baselines | title |
| P3 | application | [2026-12-05-grn-paired-inference](../../statistics/2026-12-05-grn-paired-inference/README.md) | Audited whole-network GRN precision comparisons | title |
| P3 | case | [2026-12-05-one-sided-post-precision](../../statistics/2026-12-05-one-sided-post-precision/README.md) | Executed one-sided post-transform precision controls | title |
| P3 | case | [2026-12-05-one-sided-post-precision.md](../../2026-12-05-one-sided-post-precision.md) | Stronger one-sided precision reaches a W8-limited numerical plateau | title |
| P3 | case | [2026-12-05-producer-clip-scores](../../statistics/2026-12-05-producer-clip-scores/README.md) | Live producer clipping score evidence | title |
| P3 | case | [2026-12-05-regional-wide-source](../../statistics/2026-12-05-regional-wide-source/README.md) | Wider current-region source precision | title |
| P3 | case | [2026-12-05-regional-wide-source.md](../../2026-12-05-regional-wide-source.md) | Wider pre-transform source precision improves error and increases digit work | title |
| P3 | case | [2026-12-05-spatial-digit-quality](../../statistics/2026-12-05-spatial-digit-quality/README.md) | Complete regional digit-F2 output quality | title |
| P3 | case | [2026-12-05-spatial-digit-quality.md](../../2026-12-05-spatial-digit-quality.md) | Complete frozen-operator quality limits the initial digit-F2 candidate | title |
| P3 | case | [2026-12-05-spatial-linear-controls.md](../../2026-12-05-spatial-linear-controls.md) | Current linear scales recover quality at additional digit work | title |
| P3 | case | [2026-12-06-activation-high-correction](../../statistics/2026-12-06-activation-high-correction/README.md) | Executed sparse HIGH-activation correction | title |
| P3 | case | [2026-12-06-activation-high-correction.md](../../2026-12-06-activation-high-correction.md) | Sparse HIGH-activation correction executes exactly, with mixed quality controls | title |
| P3 | case | [2026-12-06-adaptive-headroom](../../statistics/2026-12-06-adaptive-headroom/README.md) | Pre-Winograd headroom: source evidence and independent replay | title |
| P3 | case | [2026-12-06-adaptive-headroom.md](../../2026-12-06-adaptive-headroom.md) | Pre-transform headroom: a weak compact selector and a sparse activation lead | title |
| P3 | case | [2026-12-06-compatible-integer-modes](../../statistics/2026-12-06-compatible-integer-modes/README.md) | Matched integer convolution modes: complete local evidence | title |
| P3 | application | [2026-12-06-cpu-sana-quantization](../../statistics/2026-12-06-cpu-sana-quantization/README.md) | Propagated CPU decoder quality and actual digit work | title |
| P3 | application | [2026-12-06-cpu-sana-quantization.md](../../2026-12-06-cpu-sana-quantization.md) | Compact producer inputs stay close in pixel fidelity but require extra products | title |
| P3 | application | [2026-12-06-dinov3-integer-feature-task](../../statistics/2026-12-06-dinov3-integer-feature-task/README.md) | DINOv3 integer task and partial inventories | title |
| P3 | application | [2026-12-06-dinov3-integer-feature-task.md](../../2026-12-06-dinov3-integer-feature-task.md) | DINOv3: input precision, task fidelity and integer result widths | title |
| P3 | case | [2026-12-06-dynamic-headroom](../../statistics/2026-12-06-dynamic-headroom/README.md) | Current-window source selection in complete decoder forwards | title |
| P3 | case | [2026-12-06-dynamic-headroom.md](../../2026-12-06-dynamic-headroom.md) | Current-window source headroom works numerically, with limited fidelity/work gains | title |
| P3 | case | [2026-12-06-integer-microscale-vision](../../statistics/2026-12-06-integer-microscale-vision/README.md) | Current-source integer microscaling: complete-model evidence | title |
| P3 | case | [2026-12-06-integer-microscale-vision.md](../../2026-12-06-integer-microscale-vision.md) | Integer microfactors improve a live low-bit source component | title |
| P3 | case | [2026-12-06-lattice-format-selection](../../statistics/2026-12-06-lattice-format-selection/README.md) | Live integer format selection: complete-model evidence | title |
| P3 | case | [2026-12-06-lattice-format-selection.md](../../2026-12-06-lattice-format-selection.md) | Integer source-error gates work, but their cost weakens the gain | title |
| P3 | case | [2026-12-06-lowbit-extension-vision](../../statistics/2026-12-06-lowbit-extension-vision/README.md) | Full-model 4/5-bit extension controls | title |
| P3 | case | [2026-12-06-lowbit-extension-vision.md](../../2026-12-06-lowbit-extension-vision.md) | Whole-model low-bit extension: useful component, small adaptive byte gain | title |
| P3 | foundation | [2026-12-06-microscale-generative-sources.md](../../2026-12-06-microscale-generative-sources.md) | Integer microfactors are useful in some source roles, not universal | title |
| P3 | case | [2026-12-06-microscale-source-controls.md](../../2026-12-06-microscale-source-controls.md) | Live FP4 scale folding works, but direct linear5 is a stronger control | title |
| P3 | case | [2026-12-06-opportunistic-precision.md](../../2026-12-06-opportunistic-precision.md) | Opportunistic A9 improves frozen operators at baseline A8 matrix work | title |
| P3 | case | [2026-12-06-post-affine-controls.md](../../2026-12-06-post-affine-controls.md) | Current-range affine8 narrows the adaptive precision accuracy margin | title |
| P3 | case | [2026-12-06-prefix-refinement](../../statistics/2026-12-06-prefix-refinement/README.md) | Early rejection of fine encoding trials | title |
| P3 | case | [2026-12-06-prefix-refinement.md](../../2026-12-06-prefix-refinement.md) | Early trial rejection preserves the old adaptive result with less encoding | title |
| P3 | case | [2026-12-06-propagated-headroom](../../statistics/2026-12-06-propagated-headroom/README.md) | Propagated fixed-headroom controls | title |
| P3 | foundation | [2026-12-06-propagated-headroom.md](../../2026-12-06-propagated-headroom.md) | Complete-decoder headroom controls: useful h1, but no universal winner | title |
| P3 | case | [2026-12-06-radix-pair-retirement](../../statistics/2026-12-06-radix-pair-retirement/README.md) | Paired FP32 retirement arithmetic control | title |
| P3 | case | [2026-12-06-radix-pair-retirement.md](../../2026-12-06-radix-pair-retirement.md) | Exact radix256 reconstruction can use the existing FP32 output interface | title |
| P3 | case | [2026-12-06-range-carry-precision.md](../../2026-12-06-range-carry-precision.md) | A current-range gate reduces correction work but hides layer regressions | title |
| P3 | case | [2026-12-06-range-format-selection](../../statistics/2026-12-06-range-format-selection/README.md) | Range-only activation format selection: complete evidence | title |
| P3 | case | [2026-12-06-range-format-selection.md](../../2026-12-06-range-format-selection.md) | Range-only selection removes score work but loses to stronger quality controls | title |
| P3 | foundation | [2026-12-06-refinement-error-components](../../statistics/2026-12-06-refinement-error-components/README.md) | Four selected refinement regressions: finite error components | title |
| P3 | case | [2026-12-06-refinement-error-components.md](../../2026-12-06-refinement-error-components.md) | Width-budget regressions mainly increase activation error | title |
| P3 | case | [2026-12-06-source-statistics](../../statistics/2026-12-06-source-statistics/README.md) | Source diagnostics with unchanged frozen and propagated arithmetic | title |
| P3 | case | [2026-12-07-affine9-state-control](../../statistics/2026-12-07-affine9-state-control/README.md) | Strong affine9 input control crossed with feedback-state formats | title |
| P3 | case | [2026-12-07-compatible-integer-stream](../../statistics/2026-12-07-compatible-integer-stream/README.md) | Compatible integer stream — 7 December 2026 | title |
| P3 | case | [2026-12-07-compatible-integer-stream.md](../../2026-12-07-compatible-integer-stream.md) | Exact per-K reconstruction trades scaling work for retained state | title |
| P3 | case | [2026-12-07-folded-mean-bypass](../../statistics/2026-12-07-folded-mean-bypass/README.md) | Folded floating-offset source-mean bypass | title |
| P3 | case | [2026-12-07-folded-mean-fp32-range.md](../../2026-12-07-folded-mean-fp32-range.md) | Folded mean correction and explicit FP32 range arithmetic | title |
| P3 | case | [2026-12-07-fp32-affine-range](../../statistics/2026-12-07-fp32-affine-range/README.md) | FP32 affine source preparation: twelve pinned receivers | title |
| P3 | case | [2026-12-07-fp32-retirement](../../statistics/2026-12-07-fp32-retirement/README.md) | Exact correction using the fixed FP32 array-output port | title |
| P3 | case | [2026-12-07-live-high-state](../../statistics/2026-12-07-live-high-state/README.md) | Live HIGH state and fixed-precision controls | title |
| P3 | application | [2026-12-07-ltx-affine-step-quality.md](../../2026-12-07-ltx-affine-step-quality.md) | Complete-step affine precision and branch-coordinate controls | title |
| P3 | application | [2026-12-07-ltx-error-factors](../../statistics/2026-12-07-ltx-error-factors/README.md) | Fixed-W8 versus remaining LTX error | title |
| P3 | application | [2026-12-07-ltx-folded-mean-step](../../statistics/2026-12-07-ltx-folded-mean-step/README.md) | Complete-step floating-offset mean variants | title |
| P3 | application | [2026-12-07-ltx-fp32-range-step](../../statistics/2026-12-07-ltx-fp32-range-step/README.md) | Complete-step FP32 range/reciprocal variants | title |
| P3 | application | [2026-12-07-ltx-unequal-coordinate-quality](../../statistics/2026-12-07-ltx-unequal-coordinate-quality/README.md) | Unequal coordinate precision: complete LTX step | title |
| P3 | application | [2026-12-07-ltx-unequal-coordinate-quality.md](../../2026-12-07-ltx-unequal-coordinate-quality.md) | Unequal branch-coordinate precision on a complete LTX step | title |
| P3 | case | [2026-12-07-nested-binary-precision](../../statistics/2026-12-07-nested-binary-precision/README.md) | Shared binary precision: frozen-source quality gate — 2026-12-07 | title |
| P3 | case | [2026-12-08-activation-precision-headroom](../../statistics/2026-12-08-activation-precision-headroom/README.md) | Activation precision headroom screen | title |
| P3 | case | [2026-12-08-activation-precision-headroom.md](../../2026-12-08-activation-precision-headroom.md) | Uniform activation precision: a negative frozen headroom screen | title |
| P3 | case | [2026-12-08-bf16-controls](../../statistics/2026-12-08-bf16-controls/README.md) | BF16 convolution control evidence | title |
| P3 | case | [2026-12-08-bf16-controls.md](../../2026-12-08-bf16-controls.md) | BF16 Winograd controls: quality and resource tradeoffs | title |
| P3 | case | [2026-12-08-coherent-affine-ranges.md](../../2026-12-08-coherent-affine-ranges.md) | Live affine ranges: useful source-error control, weak precision ceiling | title |
| P3 | case | [2026-12-08-coherent-equality](../../statistics/2026-12-08-coherent-equality/README.md) | Equal-code complex reconstruction and fixed signed control | title |
| P3 | case | [2026-12-08-coherent-equality.md](../../2026-12-08-coherent-equality.md) | Equal-code complex reconstruction and a stronger fixed signed control | title |
| P3 | case | [2026-12-08-current-activation-precision-curve](../../statistics/2026-12-08-current-activation-precision-curve/README.md) | Complete current activation precision curve | title |
| P3 | case | [2026-12-08-current-activation-precision-curve.md](../../2026-12-08-current-activation-precision-curve.md) | Current decoder precision curve with fixed prepared weights | title |
| P3 | case | [2026-12-08-exact-code-deltas](../../statistics/2026-12-08-exact-code-deltas/README.md) | Exact code-delta opportunity screens | title |
| P3 | case | [2026-12-08-exact-code-deltas.md](../../2026-12-08-exact-code-deltas.md) | Exact integer-code deltas: locality and a stronger reuse baseline | title |
| P3 | case | [2026-12-08-fused-integer-center](../../statistics/2026-12-08-fused-integer-center/README.md) | Integer-center fusion — 8 December 2026 | title |
| P3 | case | [2026-12-08-fused-integer-center.md](../../2026-12-08-fused-integer-center.md) | Complement restoration can reuse the ordinary integer-center correction | title |
| P3 | application | [2026-12-08-ltx-code-deltas](../../statistics/2026-12-08-ltx-code-deltas/README.md) | Contiguous LTX code differences and strong lossless controls | title |
| P3 | application | [2026-12-08-ltx-code-deltas.md](../../2026-12-08-ltx-code-deltas.md) | Contiguous LTX code differences beyond ordinary compression | title |
| P3 | application | [2026-12-08-ltx-hysteresis.md](../../2026-12-08-ltx-hysteresis.md) | Deadband holds trade source error for fewer operand changes | title |
| P3 | case | [2026-12-08-spatial-source-envelopes.md](../../2026-12-08-spatial-source-envelopes.md) | Source format can hide joint precision savings | title |
| P3 | case | [2026-12-08-supported-inverse](../../statistics/2026-12-08-supported-inverse/README.md) | Supported inverse and combined-scale evidence | title |
| P3 | case | [2026-12-08-switching-aware-rounding](../../statistics/2026-12-08-switching-aware-rounding/README.md) | Source rounding and bus-invert statistics | title |
| P3 | case | [2026-12-08-switching-aware-rounding.md](../../2026-12-08-switching-aware-rounding.md) | Bounded-error rounding versus lossless bus inversion | title |
| P3 | case | [2026-12-09-exact-local-scales](../../statistics/2026-12-09-exact-local-scales/README.md) | Exact scale absorption and historical POT controls | title |
| P3 | case | [2026-12-09-exact-local-scales.md](../../2026-12-09-exact-local-scales.md) | Exact scale absorption does not remove the early INT8 tradeoff | title |
| P3 | case | [2026-12-09-quantized-reference-prefixes](../../statistics/2026-12-09-quantized-reference-prefixes/README.md) | Quantized-reference prefix pilot records | title |
| P3 | case | [2026-12-09-quantized-reference-prefixes.md](../../2026-12-09-quantized-reference-prefixes.md) | Quantized-reference prefix checks: correct pilot, unpaid savings do not survive | title |
| P3 | case | [2026-12-11-precision-granularity.md](../../2026-12-11-precision-granularity.md) | What the existing BF16/FP8 decisions and packing experiments measure | title |
| P3 | case | [2026-12-11-saved-headroom](../../statistics/2026-12-11-saved-headroom/README.md) | Complete saved-headroom evidence | title |
| P3 | case | [2026-12-11-saved-headroom.md](../../2026-12-11-saved-headroom.md) | What limits the saved precision decisions? | title |
| P3 | foundation | [2026-12-11-saved-mgf](../../statistics/2026-12-11-saved-mgf/README.md) | Complete finite-law exponential screen | title |
| P3 | case | [2026-12-12-consumer-group-refinement](../../statistics/2026-12-12-consumer-group-refinement/README.md) | Complete constructed consumer-group refinement evidence | title |
| P3 | case | [2026-12-12-consumer-group-refinement.md](../../2026-12-12-consumer-group-refinement.md) | Consumer-aware group refinement: exact selection, limited additional opportunity | title |
| P3 | case | [2026-12-12-copy-frame-application.md](../../2026-12-12-copy-frame-application.md) | Most archived rows trigger the two-copy INT4 exclusion diagnostic | title |
| P3 | case | [2026-12-12-copy-frame-floor.md](../../2026-12-12-copy-frame-floor.md) | A two-copy source grid still has a receiving-error floor | title |
| P3 | case | [2026-12-12-coupled-ingress-opportunity.md](../../2026-12-12-coupled-ingress-opportunity.md) | Known paired ingress improves independent SR but loses to nearest rounding | title |
| P3 | case | [2026-12-12-covariance-bias-correction.md](../../2026-12-12-covariance-bias-correction.md) | Grouped bias correction is locally safe; nearest rounding remains stronger | title |
| P3 | foundation | [2026-12-12-deterministic-bias-control.md](../../2026-12-12-deterministic-bias-control.md) | Corrected nearest rounding is a necessary stronger control | title |
| P3 | foundation | [2026-12-12-dyadic-continuation](../../statistics/2026-12-12-dyadic-continuation/README.md) | Complete finite dyadic-continuation evidence | title |
| P3 | case | [2026-12-12-dyadic-continuation.md](../../2026-12-12-dyadic-continuation.md) | A retained bit preserves a restricted future quantization menu | title |
| P3 | case | [2026-12-12-empirical-precision-transfer](../../statistics/2026-12-12-empirical-precision-transfer/README.md) | Complete empirical operator-held-out precision readouts | title |
| P3 | case | [2026-12-12-empirical-precision-transfer.md](../../2026-12-12-empirical-precision-transfer.md) | Cheap current-input scores carry information, but training maxima do not certify transfer | title |
| P3 | case | [2026-12-12-intrinsic-roundoff](../../statistics/2026-12-12-intrinsic-roundoff/README.md) | Complete intrinsic-roundoff information screen | title |
| P3 | case | [2026-12-12-intrinsic-roundoff.md](../../2026-12-12-intrinsic-roundoff.md) | Intrinsic rounding information helps, but exact metadata is not a cheap monitor | title |
| P3 | case | [2026-12-13-cofinal-quantizer-sources](../../statistics/2026-12-13-cofinal-quantizer-sources/README.md) | Complete critical-grid cofinal-source evidence | title |
| P3 | case | [2026-12-13-cofinal-quantizer-sources.md](../../2026-12-13-cofinal-quantizer-sources.md) | Two retained source witnesses for a declared worst-fallback query | title |
| P3 | case | [2026-12-13-common-adverse-source.md](../../2026-12-13-common-adverse-source.md) | When one source realizes every unsafe quantizer choice | title |
| P3 | foundation | [2026-12-13-continuation-summary.md](../../2026-12-13-continuation-summary.md) | Context-independent rounded-block summaries: finite verification | title |
| P3 | case | [2026-12-13-dyadic-error-profile](../../statistics/2026-12-13-dyadic-error-profile/README.md) | Complete late-tolerance dyadic profile evidence | title |
| P3 | case | [2026-12-13-dyadic-error-profile.md](../../2026-12-13-dyadic-error-profile.md) | Late-tolerance error queries with bounded dyadic profiles | title |
| P3 | foundation | [2026-12-13-native-grouping](../../statistics/2026-12-13-native-grouping/README.md) | Finite-format numerical restriction and physical-source evidence | title |
| P3 | case | [2026-12-13-quantized-resource-topology](../../statistics/2026-12-13-quantized-resource-topology/README.md) | Complete numerical resource-topology evidence | title |
| P3 | case | [2026-12-13-quantized-resource-topology.md](../../2026-12-13-quantized-resource-topology.md) | Shared source topology changes the difficulty of a resource observation | title |
| P3 | case | [2026-12-13-quantizer-error-envelope](../../statistics/2026-12-13-quantizer-error-envelope/README.md) | Complete adaptive-quantizer error-envelope evidence | title |
| P3 | case | [2026-12-13-quantizer-error-envelope.md](../../2026-12-13-quantizer-error-envelope.md) | Adaptive quantizer error envelopes and their source-model limits | title |
| P3 | case | [2026-12-13-quantizer-safety-composition](../../statistics/2026-12-13-quantizer-safety-composition/README.md) | Complete typed safety-composition evidence | title |
| P3 | case | [2026-12-13-quantizer-safety-composition.md](../../2026-12-13-quantizer-safety-composition.md) | Exact local safety composition with internal source correlations | title |
| P3 | case | [2026-12-13-relational-rejoin](../../statistics/2026-12-13-relational-rejoin/README.md) | Reproduce the directed native feedback rejoin | title |
| P3 | foundation | [2026-12-13-tight-absmax-envelope.md](../../2026-12-13-tight-absmax-envelope.md) | Tight dynamic scales require their own error and composition contract | title |
| P3 | case | [2026-12-13-word-interval-envelopes.md](../../2026-12-13-word-interval-envelopes.md) | Exact local error envelopes from complete native source intervals | title |
| P3 | foundation | [2026-12-14-fp8-squared-budget-triage.md](../../2026-12-14-fp8-squared-budget-triage.md) | FP8 squared-budget triage: first independent finite gate | title |
| P3 | case | [2026-12-14-safe-retargeting](../../statistics/2026-12-14-safe-retargeting/README.md) | Original-source error preservation under native-code retargeting | title |
| P3 | case | [2026-12-14-scale-transition-control.md](../../2026-12-14-scale-transition-control.md) | Scale-state control with an output-restoration alternative | title |
| P3 | foundation | [2026-12-14-segmented-radix-returns.md](../../2026-12-14-segmented-radix-returns.md) | Segmented radix returns: finite software-contract validation | title |
| P3 | case | [2026-12-15-balanced-fp8](../../statistics/2026-12-15-balanced-fp8/README.md) | Complete balanced-FP8 evidence | title |
| P3 | case | [2026-12-15-balanced-fp8.md](../../2026-12-15-balanced-fp8.md) | Identical local FP8 statistics can conceal different full receiving losses | title |
| P3 | case | [2026-12-15-coarse-choice-laws.md](../../2026-12-15-coarse-choice-laws.md) | Permitted coarse outputs change exact receiving-error guarantees | title |
| P3 | case | [2026-12-15-code-space-repair.md](../../2026-12-15-code-space-repair.md) | Exact code-space recovery and boundary-limited reference work | title |
| P3 | case | [2026-12-15-dense-feasibility-cube.md](../../2026-12-15-dense-feasibility-cube.md) | Dense full-rank and SPD precision feasibility profiles | title |
| P3 | foundation | [2026-12-15-directed-precision-order.md](../../2026-12-15-directed-precision-order.md) | Directed precision order: finite sharp-boundary verification | title |
| P3 | case | [2026-12-15-heterogeneous-refinement.md](../../2026-12-15-heterogeneous-refinement.md) | Heterogeneous source grids and subset precision refinement | title |
| P3 | case | [2026-12-15-late-budget-precision.md](../../2026-12-15-late-budget-precision.md) | Exact late-budget precision state: complete first-run verification | title |
| P3 | case | [2026-12-15-precision-feasibility-cube.md](../../2026-12-15-precision-feasibility-cube.md) | Fixed-receiver precision patterns with unchanged source statistics | title |
| P3 | case | [2026-12-15-source-scale-congruence.md](../../2026-12-15-source-scale-congruence.md) | Source--scale congruence: the criterion changes with the numerical contract | title |
| P3 | case | [2026-12-16-bf16-common-lattice](../../statistics/2026-12-16-bf16-common-lattice/README.md) | Exact common-lattice eligibility of archived BF16 activations | title |
| P3 | case | [2026-12-16-decoder-late-scale](../../statistics/2026-12-16-decoder-late-scale/README.md) | Late-scale consumers in recorded decoder paths | title |
| P3 | case | [2026-12-16-late-window-phase-tags](../../statistics/2026-12-16-late-window-phase-tags/README.md) | Deferred FP8 phase tag verification | title |
| P3 | application | [2026-12-16-ltx-fp8-exception-prefix](../../statistics/2026-12-16-ltx-fp8-exception-prefix/README.md) | Causal FP8 exception descriptors on retained LTX panels | title |
| P3 | case | [2026-12-16-native-statistical-closure.md](../../2026-12-16-native-statistical-closure.md) | Native rounding errors are not determined by input covariance and scalar marginals | title |
| P3 | application | [2026-12-16-sana-cell-refinement](../../statistics/2026-12-16-sana-cell-refinement/README.md) | Decoded cells and exact coordinate refinement on SANA operands | title |
| P3 | application | [2026-12-16-sana-late-format-carrier](../../statistics/2026-12-16-sana-late-format-carrier/README.md) | Late format carrier, receiving tolerance, and joint repair budget | title |
| P3 | case | [2026-12-16-scale-profile-moment-cuts](../../statistics/2026-12-16-scale-profile-moment-cuts/README.md) | Scale-profile moment bounds and retained state | title |
| P3 | foundation | [2026-12-16-universal-window-menus](../../statistics/2026-12-16-universal-window-menus/README.md) | Universal rounding window menus | title |
| P3 | case | [2026-12-17-bracket-error-feedback](../../statistics/2026-12-17-bracket-error-feedback/README.md) | Feedback rounding within the original activation codebook | title |
| P3 | case | [2026-12-17-dyadic-phase-demand](../../statistics/2026-12-17-dyadic-phase-demand/README.md) | Demand-local phase checks at a matrix return | title |
| P3 | case | [2026-12-17-paired-activation-rounding](../../statistics/2026-12-17-paired-activation-rounding/README.md) | Paired rounding on native activation code grids | title |
| P3 | case | [2026-12-17-paired-float-cover](../../statistics/2026-12-17-paired-float-cover/README.md) | Packet-peak and bracket-gap certificates on fractional activation grids | title |
| P3 | case | [2026-12-17-quantizer-cell-risk](../../statistics/2026-12-17-quantizer-cell-risk/README.md) | Quantizer cells as a receiving-error constraint | title |
| P3 | foundation | [2026-12-18-e4m3-cell-reachability](../../statistics/2026-12-18-e4m3-cell-reachability/README.md) | Finite E4M3 packet ambiguity at two vector receivers | title |
| P3 | application | [2026-12-18-ltx-refinement](../../statistics/2026-12-18-ltx-refinement/README.md) | Reversible early return for a guarded Winograd inverse | title |
| P3 | case | [2026-12-18-spatial-error-support](../../statistics/2026-12-18-spatial-error-support/README.md) | Directional error information at a common convolution receiver | title |
| P4 | artifact | [2026-11-22-activation-provenance.json](../../2026-11-22-activation-provenance.json) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-23-decoder-feedback.calls.csv](../../2026-11-23-decoder-feedback.calls.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-23-decoder-feedback.csv](../../2026-11-23-decoder-feedback.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-23-decoder-feedback.images.csv](../../2026-11-23-decoder-feedback.images.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-23-decoder-feedback.provenance.json](../../2026-11-23-decoder-feedback.provenance.json) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-23-paired-precision.csv](../../2026-11-23-paired-precision.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-23-paired-precision.layers.csv](../../2026-11-23-paired-precision.layers.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-23-paired-precision.validation.json](../../2026-11-23-paired-precision.validation.json) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-23-spatial-feedback.csv](../../2026-11-23-spatial-feedback.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-23-spatial-feedback.layers.csv](../../2026-11-23-spatial-feedback.layers.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-23-spatial-feedback.provenance.json](../../2026-11-23-spatial-feedback.provenance.json) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-24-activation-rounding](../../2026-11-24-activation-rounding/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-30-output-quantization](../../2026-11-30-output-quantization/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-wan-bear-common-scales](../../statistics/2026-12-01-wan-bear-common-scales/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-wan-bear-common-scales-cases.csv](../../2026-12-01-wan-bear-common-scales-cases.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-wan-bear-common-scales-contrasts.csv](../../2026-12-01-wan-bear-common-scales-contrasts.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-wan-bear-common-scales-frames.csv](../../2026-12-01-wan-bear-common-scales-frames.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-wan-bear-common-scales-metrics.json](../../2026-12-01-wan-bear-common-scales-metrics.json) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-wan-bear-common-scales-quality.csv](../../2026-12-01-wan-bear-common-scales-quality.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-wan-bear-common-scales-summary.json](../../2026-12-01-wan-bear-common-scales-summary.json) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-wan-headroom-controls](../../statistics/2026-12-01-wan-headroom-controls/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-wan-headroom-controls-contrasts.csv](../../2026-12-01-wan-headroom-controls-contrasts.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-wan-headroom-controls.csv](../../2026-12-01-wan-headroom-controls.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-wan-vtest-common-scales](../../statistics/2026-12-01-wan-vtest-common-scales/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-wan-vtest-common-scales-cases.csv](../../2026-12-01-wan-vtest-common-scales-cases.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-wan-vtest-common-scales-contrasts.csv](../../2026-12-01-wan-vtest-common-scales-contrasts.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-wan-vtest-common-scales-frames.csv](../../2026-12-01-wan-vtest-common-scales-frames.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-wan-vtest-common-scales-metrics.json](../../2026-12-01-wan-vtest-common-scales-metrics.json) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-wan-vtest-common-scales-quality.csv](../../2026-12-01-wan-vtest-common-scales-quality.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-wan-vtest-common-scales-summary.json](../../2026-12-01-wan-vtest-common-scales-summary.json) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-04-grn-precision-families](../../statistics/2026-12-04-grn-precision-families/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-06-opportunistic-precision](../../statistics/2026-12-06-opportunistic-precision/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-06-range-carry-precision](../../statistics/2026-12-06-range-carry-precision/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-14-fp8-squared-triage](../../statistics/2026-12-14-fp8-squared-triage/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-14-nested-precision-dominance](../../statistics/2026-12-14-nested-precision-dominance/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-14-scale-transition-control](../../statistics/2026-12-14-scale-transition-control/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-14-segmented-radix-returns](../../statistics/2026-12-14-segmented-radix-returns/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-15-code-space-repair](../../statistics/2026-12-15-code-space-repair/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-15-directed-precision-order](../../statistics/2026-12-15-directed-precision-order/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-15-heterogeneous-refinement](../../statistics/2026-12-15-heterogeneous-refinement/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-15-late-budget-precision](../../statistics/2026-12-15-late-budget-precision/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-15-precision-feasibility-cube](../../statistics/2026-12-15-precision-feasibility-cube/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-15-source-scale-congruence](../../statistics/2026-12-15-source-scale-congruence/) | Data only. Follow the day catalogue for reports using these files. | files |
