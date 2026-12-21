# Attention and token selection

[Key and first reads](../README.md) · [Cross-references by day](../../catalogue/README.md)

**Finding.** Keeping SANA normalized rows for QKV can save repeated work. One wide-DMA comparison saved 448 modeled ticks while increasing reserved result storage from 333,312 to 2,095,872 B.

**Limit.** The retained prefix stays reserved throughout QKV. Compare alternative ways to regenerate the same inputs before reserving it.

**Evidence.** [sana retained qkv](../../statistics/2026-12-20-sana-retained-qkv/README.md) · [sana qkv stat rematerialization](../../statistics/2026-12-20-sana-qkv-stat-rematerialization/README.md)

Read P1 first. Historical descriptions marked title, comparison or limits use report headings. Check the linked study before drawing conclusions.

| Read | Role | Report | Finding or title | Basis |
|---|---|---|---|---|
| P1 | application | [2026-12-20-sana-retained-qkv](../../statistics/2026-12-20-sana-retained-qkv/README.md) | SANA QKV. Compare retaining normalized rows with windowed input under the same transfer budget. | reviewed |
| P2 | case | [2026-11-24-attention-task.md](../../2026-11-24-attention-task.md) | Complete recognition check of attention activation rounding | limits |
| P2 | case | [2026-12-19-attention-joint-decision](../../statistics/2026-12-19-attention-joint-decision/README.md) | Joint schedules for a protected attention decision | comparison |
| P2 | case | [2026-12-19-attention-prefetch-lead](../../statistics/2026-12-19-attention-prefetch-lead/README.md) | Prefetch lead versus the attention ingress boundary | comparison |
| P2 | case | [2026-12-19-attention-protected-path](../../statistics/2026-12-19-attention-protected-path/README.md) | Protecting a fixed fallback during attention packet selection | comparison |
| P2 | case | [2026-12-20-attention-cohort-value-reuse](../../statistics/2026-12-20-attention-cohort-value-reuse/README.md) | Exact V reuse across consecutive query cohorts | comparison |
| P2 | case | [2026-12-20-attention-common-panel-prefetch](../../statistics/2026-12-20-attention-common-panel-prefetch/README.md) | A shared value transfer before a P/V route decision | comparison |
| P2 | case | [2026-12-20-attention-deferred-exact](../../statistics/2026-12-20-attention-deferred-exact/README.md) | A deferred exact request trades sender retention for shared-link service | comparison |
| P2 | case | [2026-12-20-attention-fallback-prefetch-transfer](../../statistics/2026-12-20-attention-fallback-prefetch-transfer/README.md) | Does fallback-first value prefetch transfer to other attention heads? | comparison |
| P2 | case | [2026-12-20-attention-finalization](../../statistics/2026-12-20-attention-finalization/README.md) | Finishing the P/V certificate after the last packet | comparison |
| P2 | case | [2026-12-20-attention-finalizer-transfer](../../statistics/2026-12-20-attention-finalizer-transfer/README.md) | Does the fixed P/V finalizer transfer across heads? | comparison |
| P2 | case | [2026-12-20-attention-ingress-deadline](../../statistics/2026-12-20-attention-ingress-deadline/README.md) | The decision deadline for a P/V observer on the incoming stream | comparison |
| P2 | case | [2026-12-20-attention-key-mean-mass](../../statistics/2026-12-20-attention-key-mean-mass/README.md) | A lower mass estimate from prepared key means | comparison |
| P2 | case | [2026-12-20-attention-late-reader](../../statistics/2026-12-20-attention-late-reader/README.md) | A second exact reader changes the attention prefetch condition | comparison |
| P2 | case | [2026-12-20-attention-late-summary-state](../../statistics/2026-12-20-attention-late-summary-state/README.md) | A late attention reader can require a function instead of a tensor | comparison |
| P2 | case | [2026-12-20-attention-mass-calendar](../../statistics/2026-12-20-attention-mass-calendar/README.md) | Does an exact attention summary leave room for runtime format selection? | comparison |
| P2 | case | [2026-12-20-attention-mass-oracles](../../statistics/2026-12-20-attention-mass-oracles/README.md) | Separating mass information from greedy precision placement | comparison |
| P2 | case | [2026-12-20-attention-paid-value-source](../../statistics/2026-12-20-attention-paid-value-source/README.md) | Pay the value producer before deciding what to keep | comparison |
| P2 | foundation | [2026-12-20-attention-prefix-mass](../../statistics/2026-12-20-attention-prefix-mass/README.md) | Causal mass and finite certificate state on captured attention rows | comparison |
| P2 | case | [2026-12-20-attention-rank-reader-retention](../../statistics/2026-12-20-attention-rank-reader-retention/README.md) | Does an attention reader set naturally arrive in time to release V? | comparison |
| P2 | case | [2026-12-20-attention-receiver-contract](../../statistics/2026-12-20-attention-receiver-contract/README.md) | The exact sibling contract can change the best P/V packet format | comparison |
| P2 | case | [2026-12-20-attention-runtime-certificate](../../statistics/2026-12-20-attention-runtime-certificate/README.md) | Pricing an online P/V certificate after fallback prefetch | comparison |
| P2 | foundation | [2026-12-20-attention-scale-envelope](../../statistics/2026-12-20-attention-scale-envelope/README.md) | A one-pass P/V error bound before the packet scale is known | comparison |
| P2 | case | [2026-12-20-attention-shared-zero-release](../../statistics/2026-12-20-attention-shared-zero-release/README.md) | Exact zero readers under shared QK/PV and value-port service | comparison |
| P2 | case | [2026-12-20-attention-static-guards](../../statistics/2026-12-20-attention-static-guards/README.md) | Attention P/V with a stronger static fallback | comparison |
| P2 | case | [2026-12-20-attention-task-receiver](../../statistics/2026-12-20-attention-task-receiver/README.md) | Preserving a class vote without preserving its nearest neighbors | comparison |
| P2 | case | [2026-12-20-attention-task-shared-error](../../statistics/2026-12-20-attention-task-shared-error/README.md) | Common descriptor geometry at a classifier vote | comparison |
| P2 | case | [2026-12-20-attention-window-packets](../../statistics/2026-12-20-attention-window-packets/README.md) | Choosing precision at a K256 transport boundary | comparison |
| P2 | case | [2026-12-20-online-softmax-numerator](../../statistics/2026-12-20-online-softmax-numerator/README.md) | Causal numerator precision before the final softmax denominator | comparison |
| P2 | application | [2026-12-20-sana-attention-consumer](../../statistics/2026-12-20-sana-attention-consumer/README.md) | Carrying SANA's QKV placement through linear attention | comparison |
| P2 | application | [2026-12-20-sana-attention-output](../../statistics/2026-12-20-sana-attention-output/README.md) | The SANA output projection after the attention quotient | comparison |
| P2 | application | [2026-12-20-sana-centered-score](../../statistics/2026-12-20-sana-centered-score/README.md) | Centered score encoding through a linear-attention quotient | comparison |
| P2 | application | [2026-12-20-sana-cohort-qkv-release](../../statistics/2026-12-20-sana-cohort-qkv-release/README.md) | Does an exact cohort boundary survive the next SANA QKV? | comparison |
| P2 | application | [2026-12-20-sana-late-denominator](../../statistics/2026-12-20-sana-late-denominator/README.md) | Late admission after a centered attention GEMM | comparison |
| P2 | application | [2026-12-20-sana-linear-heads](../../statistics/2026-12-20-sana-linear-heads/README.md) | Pack SANA linear-attention heads through the quotient receiver | comparison |
| P2 | application | [2026-12-20-sana-qkv-boundary-exchange](../../statistics/2026-12-20-sana-qkv-boundary-exchange/README.md) | Temporary QKV exchange between activation and weight ranges | comparison |
| P2 | application | [2026-12-20-sana-qkv-coupled-transfer](../../statistics/2026-12-20-sana-qkv-coupled-transfer/README.md) | Coupled result and argument ports for exact SANA QKV input | comparison |
| P2 | application | [2026-12-20-sana-qkv-feeder-banks](../../statistics/2026-12-20-sana-qkv-feeder-banks/README.md) | Addressed banks for the SANA LayerNorm-to-QKV route | comparison |
| P2 | application | [2026-12-20-sana-qkv-feeder-threshold](../../statistics/2026-12-20-sana-qkv-feeder-threshold/README.md) | A finite exact-regeneration feeder for SANA LayerNorm and QKV | comparison |
| P2 | application | [2026-12-20-sana-qkv-lease-reuse](../../statistics/2026-12-20-sana-qkv-lease-reuse/README.md) | Keeping a QKV argument across weight groups | comparison |
| P2 | application | [2026-12-20-sana-qkv-prefix-issue](../../statistics/2026-12-20-sana-qkv-prefix-issue/README.md) | A declared weight prefix before first QKV issue | comparison |
| P2 | application | [2026-12-20-sana-qkv-route-screen](../../statistics/2026-12-20-sana-qkv-route-screen/README.md) | A static route screen with first QKV and raw-skip deadlines | comparison |
| P2 | application | [2026-12-20-sana-qkv-stat-rematerialization](../../statistics/2026-12-20-sana-qkv-stat-rematerialization/README.md) | Reusing the residual and the LayerNorm state for SANA QKV | comparison |
| P2 | application | [2026-12-20-sana-repeated-qkv-codec](../../statistics/2026-12-20-sana-repeated-qkv-codec/README.md) | Does an exact retained codec pay for repeated SANA QKV reads? | comparison |
| P3 | case | [2026-11-24-attention-task](../../statistics/2026-11-24-attention-task/README.md) | Complete frozen-feature attention task evidence | title |
| P3 | case | [2026-12-04-attention-mass-transfer](../../statistics/2026-12-04-attention-mass-transfer/README.md) | Sampled native attention: probability mass and transferred error | title |
| P3 | case | [2026-12-04-attention-mass-transfer.md](../../2026-12-04-attention-mass-transfer.md) | Probability mass does not determine attention-output error | title |
| P3 | application | [2026-12-09-positive-attention-scope](../../statistics/2026-12-09-positive-attention-scope/README.md) | Saved SANA positive-attention scope | title |
| P3 | application | [2026-12-09-positive-attention-scope.md](../../2026-12-09-positive-attention-scope.md) | Is SANA's linear-attention core a large matrix-interface opportunity? | title |
| P3 | case | [2026-12-16-attention-common-path-guard](../../statistics/2026-12-16-attention-common-path-guard/README.md) | A compact numerical guard for common attention packet paths | title |
| P3 | case | [2026-12-16-attention-joint-packets](../../statistics/2026-12-16-attention-joint-packets/README.md) | Joint attention packets and shared-link schedules | title |
| P3 | foundation | [2026-12-16-attention-mass-preserving](../../statistics/2026-12-16-attention-mass-preserving/README.md) | Finite-format mass compensation in attention tiles | title |
| P3 | case | [2026-12-16-attention-native-coalescing](../../statistics/2026-12-16-attention-native-coalescing/README.md) | Exact coalescing of selected low-bit attention probabilities | title |
| P3 | case | [2026-12-16-attention-packet-selection](../../statistics/2026-12-16-attention-packet-selection/README.md) | Attention packet selection with shared value panels | title |
| P3 | case | [2026-12-16-attention-pivot-rounding](../../statistics/2026-12-16-attention-pivot-rounding/README.md) | Mass and value-direction constraints in low-bit probability rounding | title |
| P3 | case | [2026-12-16-attention-selective-precision](../../statistics/2026-12-16-attention-selective-precision/README.md) | Selective probability precision under a joint value-product budget | title |
| P3 | case | [2026-12-16-attention-shared-staging](../../statistics/2026-12-16-attention-shared-staging/README.md) | Attention staging and FP32 return on a shared link | title |
| P3 | case | [2026-12-16-attention-suffix-certificate](../../statistics/2026-12-16-attention-suffix-certificate/README.md) | Attention value readout with an exact unobserved suffix | title |
| P3 | foundation | [2026-12-16-attention-two-anchor](../../statistics/2026-12-16-attention-two-anchor/README.md) | Two-key correction and a protected receiving bound | title |
| P3 | case | [2026-12-16-attention-value-certificate](../../statistics/2026-12-16-attention-value-certificate/README.md) | Admission of 4-bit and 8-bit probability operands before the value product | title |
| P3 | case | [2026-12-18-attention-anchor-envelope](../../statistics/2026-12-18-attention-anchor-envelope/README.md) | Conditional attention value output under uncertain block gains | title |
| P3 | case | [2026-12-18-attention-pivot-slot](../../statistics/2026-12-18-attention-pivot-slot/README.md) | Low-bit attention corrections in a reused pivot slot | title |
| P4 | artifact | [2026-11-24-attention-task](../../2026-11-24-attention-task/) | Data only. Follow the day catalogue for reports using these files. | files |
