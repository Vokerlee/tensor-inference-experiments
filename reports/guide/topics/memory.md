# Storage, reuse and compression

[Key and first reads](../README.md) · [Cross-references by day](../../catalogue/README.md)

**Finding.** Simultaneous readers determine the useful storage bound. A raw GRN schedule needs 49,152 B while an alternative fits at 48,960 B. Exact packing can remove traffic yet delay the first output.

**Limit.** The capacity example uses slower ingress. Compare identical deadlines, recovery and arithmetic before ruling out a device.

**Evidence.** [grn relative capacity](../../statistics/2026-12-20-grn-relative-capacity/README.md) · [grn selective packing](../../statistics/2026-12-21-grn-selective-packing/README.md)

Read P1 first. Historical descriptions marked title, comparison or limits use report headings. Check the linked study before drawing conclusions.

| Read | Role | Report | Finding or title | Basis |
|---|---|---|---|---|
| P1 | application | [2026-12-20-grn-relative-capacity](../../statistics/2026-12-20-grn-relative-capacity/README.md) | GRN needs 49,152 B on the raw route. Compare early projection before extending this requirement to the graph. | reviewed |
| P1 | foundation | [2026-12-20-ingress-release-screen](../../statistics/2026-12-20-ingress-release-screen/README.md) | Compulsory input and delayed release bound the Winograd peak. Test that separate cuts admit one history. | reviewed |
| P1 | application | [2026-12-21-grn-selective-packing](../../statistics/2026-12-21-grn-selective-packing/README.md) | Selective GRN packing removes traffic but misses the first-output deadline of the strengthened raw alternative. | reviewed |
| P2 | case | [2026-11-23-resize-folding.md](../../2026-11-23-resize-folding.md) | Resize folding and source quantization placement — 2026-11-23 | limits |
| P2 | case | [2026-12-06-compatible-mode-packing.md](../../2026-12-06-compatible-mode-packing.md) | Packed tap baseline changes winners but yields little selection headroom | limits |
| P2 | case | [2026-12-06-spatial-lattice-weights.md](../../2026-12-06-spatial-lattice-weights.md) | Fixed-scale compatible weights: rounding headroom is nearly exhausted | limits |
| P2 | case | [2026-12-07-cohort-header-reuse.md](../../2026-12-07-cohort-header-reuse.md) | First-panel headers remove repeated range observation without full code caching | limits |
| P2 | case | [2026-12-07-common-k-factor-controls.md](../../2026-12-07-common-k-factor-controls.md) | Sharing K scales saves output work but degrades these frozen convolutions | limits |
| P2 | case | [2026-12-07-compact-query-retention.md](../../2026-12-07-compact-query-retention.md) | Extra center admission is weak; compact retention needs a physical schedule | limits |
| P2 | case | [2026-12-07-current-affine-source-lifetimes.md](../../2026-12-07-current-affine-source-lifetimes.md) | Current-source preparation preserves bits and trades cache capacity for work | limits |
| P2 | case | [2026-12-07-narrow-carry-cache.md](../../2026-12-07-narrow-carry-cache.md) | Narrower correction results still do not pay for cache fills on these samples | limits |
| P2 | case | [2026-12-07-partial-state-storage.md](../../2026-12-07-partial-state-storage.md) | Input refinement and stored partial sums: quality versus capacity | limits |
| P2 | case | [2026-12-07-shared-affine-portability.md](../../2026-12-07-shared-affine-portability.md) | Shared affine refinement has a role-dependent source-quality frontier | limits |
| P2 | case | [2026-12-07-shared-affine-refinement.md](../../2026-12-07-shared-affine-refinement.md) | One affine normalization improves the measured sparse-refinement frontier | limits |
| P2 | case | [2026-12-18-weight-aligned-pilot-cut](../../statistics/2026-12-18-weight-aligned-pilot-cut/README.md) | Weight-aligned pilots before a saved GEMM operand is discarded | comparison |
| P2 | case | [2026-12-19-format-and-last-read](../../statistics/2026-12-19-format-and-last-read/README.md) | Input format and the next write to a result buffer | comparison |
| P2 | case | [2026-12-19-fused-retained-narrow-access](../../statistics/2026-12-19-fused-retained-narrow-access/README.md) | Streaming late E4M3 access from reversible history | comparison |
| P2 | application | [2026-12-19-grn-common-arena](../../statistics/2026-12-19-grn-common-arena/README.md) | A common live arena for archived GRN/FC2 | comparison |
| P2 | case | [2026-12-19-inverse-pair-reuse](../../statistics/2026-12-19-inverse-pair-reuse/README.md) | In-place inverse pair replay | comparison |
| P2 | case | [2026-12-19-last-read-static-controls](../../statistics/2026-12-19-last-read-static-controls/README.md) | Last read and the best static schedule | comparison |
| P2 | application | [2026-12-19-wan-reused-tail-check](../../statistics/2026-12-19-wan-reused-tail-check/README.md) | Reusing observed projections at the Wan tail decision | comparison |
| P2 | application | [2026-12-19-wan-reversible-packets](../../statistics/2026-12-19-wan-reversible-packets/README.md) | Reversible Wan history packets with late wide or narrow GEMM | comparison |
| P2 | case | [2026-12-20-consumer-group-forwarding](../../statistics/2026-12-20-consumer-group-forwarding/README.md) | Forwarding incoming stripes into the consumer's operand groups | comparison |
| P2 | application | [2026-12-20-convnext-dual-backward](../../statistics/2026-12-20-convnext-dual-backward/README.md) | ConvNeXt weight and input gradients on the same matrix engine | comparison |
| P2 | application | [2026-12-20-convnext-overlapping-retention](../../statistics/2026-12-20-convnext-overlapping-retention/README.md) | Two live ConvNeXt cohorts before backward | comparison |
| P2 | case | [2026-12-20-dual-sram-grants](../../statistics/2026-12-20-dual-sram-grants/README.md) | Does an exact BF16 bridge need synchronized SRAM grants? | comparison |
| P2 | case | [2026-12-20-glu-halo-layout](../../statistics/2026-12-20-glu-halo-layout/README.md) | Exact spatial carry across GLUMBConv stripes | comparison |
| P2 | application | [2026-12-20-grn-checkpoint-recompute](../../statistics/2026-12-20-grn-checkpoint-recompute/README.md) | Checkpointing the narrow producer input for a late ConvNeXt GEMM | comparison |
| P2 | application | [2026-12-20-grn-late-reader](../../statistics/2026-12-20-grn-late-reader/README.md) | A late GRN reader changes both the format reservation and the fallback | comparison |
| P2 | application | [2026-12-20-grn-shared-producer](../../statistics/2026-12-20-grn-shared-producer/README.md) | GRN/FC2 admission once producer service is charged | comparison |
| P2 | application | [2026-12-20-ltx-exact-ingress-fifo](../../statistics/2026-12-20-ltx-exact-ingress-fifo/README.md) | Exact ingress storage crosses the LTX weight-reuse threshold | comparison |
| P2 | application | [2026-12-20-ltx-panel-retention-cut](../../statistics/2026-12-20-ltx-panel-retention-cut/README.md) | The retention choice changes with output-panel fanout | comparison |
| P2 | application | [2026-12-20-ltx-physical-result-layout](../../statistics/2026-12-20-ltx-physical-result-layout/README.md) | LTX result addresses keep four weight passes without residual relocation | comparison |
| P2 | application | [2026-12-20-ltx-producer-lease](../../statistics/2026-12-20-ltx-producer-lease/README.md) | Finite producer leases and declared late readers | comparison |
| P2 | application | [2026-12-20-ltx-result-fifo-lease](../../statistics/2026-12-20-ltx-result-fifo-lease/README.md) | Leasing an unused LTX result range to raw ingress | comparison |
| P2 | application | [2026-12-20-ltx-reversible-format-layers](../../statistics/2026-12-20-ltx-reversible-format-layers/README.md) | A fast E4M3 layer and a reversible late-reader layer | comparison |
| P2 | case | [2026-12-20-range-ownership-handoff](../../statistics/2026-12-20-range-ownership-handoff/README.md) | Returning independent address ranges at the last read | comparison |
| P2 | case | [2026-12-20-result-release-contract](../../statistics/2026-12-20-result-release-contract/README.md) | When a last-reader release can carry a deadline | comparison |
| P2 | case | [2026-12-20-result-sram-mandatory-work](../../statistics/2026-12-20-result-sram-mandatory-work/README.md) | Mandatory work before a reader tightens the result-SRAM placement test | comparison |
| P2 | case | [2026-12-20-retention-address-forecast](../../statistics/2026-12-20-retention-address-forecast/README.md) | Which transfers do freed result addresses replace? | comparison |
| P2 | application | [2026-12-20-sana-coupled-codec](../../statistics/2026-12-20-sana-coupled-codec/README.md) | Exact SANA storage with shared argument-port service | comparison |
| P2 | application | [2026-12-20-sana-feedback-capacity-choice](../../statistics/2026-12-20-sana-feedback-capacity-choice/README.md) | Packed SANA feedback under a smaller result SRAM budget | comparison |
| P2 | application | [2026-12-20-sana-late-reader-prefix](../../statistics/2026-12-20-sana-late-reader-prefix/README.md) | A shared prefix for an undisclosed exact SANA reader | comparison |
| P2 | application | [2026-12-20-sana-output-feedback-lease](../../statistics/2026-12-20-sana-output-feedback-lease/README.md) | The SANA output projection with several live accumulators | comparison |
| P2 | application | [2026-12-20-sana-post-fence-codec](../../statistics/2026-12-20-sana-post-fence-codec/README.md) | Exact BF16 packets at the SANA post-fence copy | comparison |
| P2 | application | [2026-12-20-sana-post-fence-placement](../../statistics/2026-12-20-sana-post-fence-placement/README.md) | Reusing the result arena after SANA normalization | comparison |
| P2 | application | [2026-12-20-sana-relative-capacity](../../statistics/2026-12-20-sana-relative-capacity/README.md) | Live capacity and static address reuse at the SANA residual | comparison |
| P2 | application | [2026-12-20-sana-reusable-address-pool](../../statistics/2026-12-20-sana-reusable-address-pool/README.md) | Bank-local reassignment after a SANA residual's last read | comparison |
| P2 | application | [2026-12-20-sana-skip-compact-lease](../../statistics/2026-12-20-sana-skip-compact-lease/README.md) | Can an exact SANA skip release capacity for a concurrent client? | comparison |
| P2 | application | [2026-12-20-sana-skip-continuation-budget](../../statistics/2026-12-20-sana-skip-continuation-budget/README.md) | The late rounded addition limits post-use SANA skip compression | comparison |
| P2 | application | [2026-12-20-sana-skip-prefix-window](../../statistics/2026-12-20-sana-skip-prefix-window/README.md) | Does an existing matrix prefix arrive in time to compress the SANA skip? | comparison |
| P2 | application | [2026-12-20-sdxl-barrier-allocation](../../statistics/2026-12-20-sdxl-barrier-allocation/README.md) | The SDXL spatial barrier makes retention a shared allocation | comparison |
| P2 | application | [2026-12-20-sdxl-checkpoint-range-spill](../../statistics/2026-12-20-sdxl-checkpoint-range-spill/README.md) | A split FP32 checkpoint beside an untouched SDXL neighbor | comparison |
| P2 | application | [2026-12-20-sdxl-checkpoint-slice-reuse](../../statistics/2026-12-20-sdxl-checkpoint-slice-reuse/README.md) | SDXL checkpoint reuse at two last-read boundaries | comparison |
| P2 | application | [2026-12-20-sdxl-late-tail-binding](../../statistics/2026-12-20-sdxl-late-tail-binding/README.md) | Late destination binding for two SDXL checkpoint returns | comparison |
| P2 | application | [2026-12-20-sdxl-shared-bridge-window](../../statistics/2026-12-20-sdxl-shared-bridge-window/README.md) | The SDXL shortcut across a shared DMA window | comparison |
| P2 | case | [2026-12-20-shared-original-capture](../../statistics/2026-12-20-shared-original-capture/README.md) | Can an existing read capture the old value for a later reader? | comparison |
| P2 | application | [2026-12-20-wan-cache-phase-formats](../../statistics/2026-12-20-wan-cache-phase-formats/README.md) | A cache-depth hint for the Wan same-site format split | comparison |
| P2 | application | [2026-12-20-wan-common-physical-prefix](../../statistics/2026-12-20-wan-common-physical-prefix/README.md) | A shared physical prefix for two Wan continuations | comparison |
| P2 | application | [2026-12-20-wan-conflict-placement](../../statistics/2026-12-20-wan-conflict-placement/README.md) | Which bank placements can realize a fixed Wan schedule? | comparison |
| P2 | application | [2026-12-20-wan-history-preparation](../../statistics/2026-12-20-wan-history-preparation/README.md) | Preparation lead for a reversible two-reader history | comparison |
| P2 | application | [2026-12-20-wan-inverse-shared-state](../../statistics/2026-12-20-wan-inverse-shared-state/README.md) | One retained vector at the late Winograd subtraction | comparison |
| P2 | application | [2026-12-20-wan-joint-frame-window](../../statistics/2026-12-20-wan-joint-frame-window/README.md) | Joint exact placement at overlapping Wan windows | comparison |
| P2 | application | [2026-12-20-wan-launch-overwrite](../../statistics/2026-12-20-wan-launch-overwrite/README.md) | Can Wan write its result over a retired source word? | comparison |
| P2 | application | [2026-12-20-wan-shared-line-readers](../../statistics/2026-12-20-wan-shared-line-readers/README.md) | A shared line stays live through every Wan matrix reader | comparison |
| P2 | application | [2026-12-20-wan-subframe-last-read](../../statistics/2026-12-20-wan-subframe-last-read/README.md) | Wan subframe release depends on both the next operand and the intake cadence | comparison |
| P2 | application | [2026-12-21-grn-lossless-root-barrier](../../statistics/2026-12-21-grn-lossless-root-barrier/README.md) | Exact packed storage across the GRN reciprocal barrier | comparison |
| P3 | case | [2026-11-30-producer-grid-input.md](../../2026-11-30-producer-grid-input.md) | Reusable producer-grid encoding: first-operator comparison | title |
| P3 | application | [2026-11-30-wan22-temporal-weights](../../statistics/2026-11-30-wan22-temporal-weights/README.md) | Wan2.2 temporal-transform weight screen | title |
| P3 | application | [2026-11-30-wan22-temporal-weights.md](../../2026-11-30-wan22-temporal-weights.md) | Temporal-transform weight headroom in Wan2.2 | title |
| P3 | case | [2026-12-01-five-weight-setup.md](../../2026-12-01-five-weight-setup.md) | Five-product setup versus saved interface capacity | title |
| P3 | application | [2026-12-01-sana-both-axis-weights.md](../../2026-12-01-sana-both-axis-weights.md) | Both one-axis layouts on real SANA weights | title |
| P3 | application | [2026-12-01-sana-common-weight-dyadic363](../../statistics/2026-12-01-sana-common-weight-dyadic363/README.md) | Common post-block weight scales: dyadic363 | title |
| P3 | application | [2026-12-01-sana-common-weight-linear42](../../statistics/2026-12-01-sana-common-weight-linear42/README.md) | Common post-block weight scales: linear42 | title |
| P3 | application | [2026-12-01-sana-common-weight-linear63](../../statistics/2026-12-01-sana-common-weight-linear63/README.md) | Common post-block weight scales: linear63 | title |
| P3 | application | [2026-12-01-sana-own-engine-complete](../../statistics/2026-12-01-sana-own-engine-complete/README.md) | Complete SANA decoder replay on the native numerical GEMM backend | title |
| P3 | case | [2026-12-01-shared-source-adaptive.md](../../2026-12-01-shared-source-adaptive.md) | A simple live source-error gate gives little additional compression | title |
| P3 | case | [2026-12-01-shared-source-decoder.md](../../2026-12-01-shared-source-decoder.md) | One quantized input for convolution and shortcut | title |
| P3 | case | [2026-12-01-shared-source-f2-elision.md](../../2026-12-01-shared-source-f2-elision.md) | Shared-source F2: exact plane elision, limited whole-request scope | title |
| P3 | application | [2026-12-01-wan-bear-cache-error-proxy](../../statistics/2026-12-01-wan-bear-cache-error-proxy/README.md) | Local cache-precision proxy screen: bear | title |
| P3 | application | [2026-12-01-wan-bear-continuation-controls.md](../../2026-12-01-wan-bear-continuation-controls.md) | Packed rounding-continuation controls: bear | title |
| P3 | application | [2026-12-01-wan-bear-five-budget](../../statistics/2026-12-01-wan-bear-five-budget/README.md) | Runtime setup-budget replay: bear | title |
| P3 | application | [2026-12-01-wan-bear-five.md](../../2026-12-01-wan-bear-five.md) | Fixed-precision five-product video replay: bear | title |
| P3 | application | [2026-12-01-wan-bear-native-complete](../../statistics/2026-12-01-wan-bear-native-complete/README.md) | Complete native GEMM and producer-codec replays: bear | title |
| P3 | application | [2026-12-01-wan-bear-native-packed-cache](../../statistics/2026-12-01-wan-bear-native-packed-cache/README.md) | Direct packed causal-cache receiving: bear | title |
| P3 | application | [2026-12-01-wan-bear-packed-cache](../../statistics/2026-12-01-wan-bear-packed-cache/README.md) | Complete packed causal cache: bear | title |
| P3 | application | [2026-12-01-wan-bear-plain-int8-cache](../../statistics/2026-12-01-wan-bear-plain-int8-cache/README.md) | Ordinary INT8 causal-cache control: bear | title |
| P3 | application | [2026-12-01-wan-bear-plain-int8-hybrid-cache](../../statistics/2026-12-01-wan-bear-plain-int8-hybrid-cache/README.md) | Ordinary INT8 cache with adaptive A7/A8 receiving: bear | title |
| P3 | application | [2026-12-01-wan-bear-producer-source.md](../../2026-12-01-wan-bear-producer-source.md) | Early packed producer source: bear | title |
| P3 | application | [2026-12-01-wan-bear-shared-cache-moments-all-paired](../../statistics/2026-12-01-wan-bear-shared-cache-moments-all-paired/README.md) | Shared cache residual moments: bear, all-paired | title |
| P3 | application | [2026-12-01-wan-bear-shared-cache-moments-v0](../../statistics/2026-12-01-wan-bear-shared-cache-moments-v0/README.md) | Shared cache residual moments: bear, v0 | title |
| P3 | application | [2026-12-01-wan-heldout-controls.md](../../2026-12-01-wan-heldout-controls.md) | Independent real-video replay of temporal precision controls | title |
| P3 | application | [2026-12-01-wan-long-vtest-packed4](../../statistics/2026-12-01-wan-long-vtest-packed4/README.md) | Long causal-cache comparison: packed4 | title |
| P3 | application | [2026-12-01-wan-long-vtest-packed6](../../statistics/2026-12-01-wan-long-vtest-packed6/README.md) | Long causal-cache comparison: packed6 | title |
| P3 | application | [2026-12-01-wan-vtest-cache-error-proxy](../../statistics/2026-12-01-wan-vtest-cache-error-proxy/README.md) | Local cache-precision proxy screen: vtest | title |
| P3 | application | [2026-12-01-wan-vtest-continuation-controls.md](../../2026-12-01-wan-vtest-continuation-controls.md) | Packed rounding-continuation controls: vtest | title |
| P3 | application | [2026-12-01-wan-vtest-five-budget](../../statistics/2026-12-01-wan-vtest-five-budget/README.md) | Runtime setup-budget replay: vtest | title |
| P3 | application | [2026-12-01-wan-vtest-five.md](../../2026-12-01-wan-vtest-five.md) | Fixed-precision five-product video replay: vtest | title |
| P3 | application | [2026-12-01-wan-vtest-native-complete](../../statistics/2026-12-01-wan-vtest-native-complete/README.md) | Complete native GEMM and producer-codec replays: vtest | title |
| P3 | application | [2026-12-01-wan-vtest-native-packed-cache](../../statistics/2026-12-01-wan-vtest-native-packed-cache/README.md) | Direct packed causal-cache receiving: vtest | title |
| P3 | application | [2026-12-01-wan-vtest-packed-cache](../../statistics/2026-12-01-wan-vtest-packed-cache/README.md) | Complete packed causal cache: vtest | title |
| P3 | application | [2026-12-01-wan-vtest-plain-int8-cache](../../statistics/2026-12-01-wan-vtest-plain-int8-cache/README.md) | Ordinary INT8 causal-cache control: vtest | title |
| P3 | application | [2026-12-01-wan-vtest-plain-int8-hybrid-cache](../../statistics/2026-12-01-wan-vtest-plain-int8-hybrid-cache/README.md) | Ordinary INT8 cache with adaptive A7/A8 receiving: vtest | title |
| P3 | application | [2026-12-01-wan-vtest-producer-source.md](../../2026-12-01-wan-vtest-producer-source.md) | Early packed producer source: vtest | title |
| P3 | application | [2026-12-01-wan-vtest-shared-cache-moments-all-paired](../../statistics/2026-12-01-wan-vtest-shared-cache-moments-all-paired/README.md) | Shared cache residual moments: vtest, all-paired | title |
| P3 | application | [2026-12-01-wan-weight-controls.md](../../2026-12-01-wan-weight-controls.md) | Prepared-weight precision control and original-video reconstruction | title |
| P3 | application | [2026-12-02-wan-bear-affine-costed-source9](../../statistics/2026-12-02-wan-bear-affine-costed-source9/README.md) | bear: affine-costed-source9 complete native affine replay | title |
| P3 | application | [2026-12-02-wan-bear-affine-plain8](../../statistics/2026-12-02-wan-bear-affine-plain8/README.md) | bear: affine-plain8 complete native affine replay | title |
| P3 | application | [2026-12-02-wan-bear-affine-source9](../../statistics/2026-12-02-wan-bear-affine-source9/README.md) | bear: affine-source9 complete native affine replay | title |
| P3 | application | [2026-12-02-wan-vtest-affine-costed-source9](../../statistics/2026-12-02-wan-vtest-affine-costed-source9/README.md) | vtest: affine-costed-source9 complete native affine replay | title |
| P3 | application | [2026-12-02-wan-vtest-affine-plain8](../../statistics/2026-12-02-wan-vtest-affine-plain8/README.md) | vtest: affine-plain8 complete native affine replay | title |
| P3 | application | [2026-12-02-wan-vtest-affine-source9](../../statistics/2026-12-02-wan-vtest-affine-source9/README.md) | vtest: affine-source9 complete native affine replay | title |
| P3 | case | [2026-12-04-accumulator-metadata-cache](../../statistics/2026-12-04-accumulator-metadata-cache/README.md) | Accumulator metadata cache evidence | title |
| P3 | application | [2026-12-04-bf16-source-storage](../../statistics/2026-12-04-bf16-source-storage/README.md) | Packed source storage on native LTX operands — 4 December 2026 | title |
| P3 | application | [2026-12-04-bf16-storage-baselines](../../statistics/2026-12-04-bf16-storage-baselines/README.md) | Lossless BF16 storage baselines on native LTX rows — 4 December 2026 | title |
| P3 | case | [2026-12-04-code-budget-fixed-weights](../../statistics/2026-12-04-code-budget-fixed-weights/README.md) | Fixed INT8 weights, full-model controls and conditional source traffic | title |
| P3 | case | [2026-12-04-crossplane-scale-sharing.md](../../2026-12-04-crossplane-scale-sharing.md) | Current coordinate-scale sharing: little additional INT8 gating | title |
| P3 | application | [2026-12-04-grn-gain-placement](../../statistics/2026-12-04-grn-gain-placement/README.md) | Actual integer GRN gain placement and strong post-normalization controls | title |
| P3 | application | [2026-12-04-grn-gain-placement.md](../../2026-12-04-grn-gain-placement.md) | Current channel-gain placement across an integer receiving operator | title |
| P3 | application | [2026-12-04-grn-retention](../../statistics/2026-12-04-grn-retention/README.md) | GRN source-retention numerical controls | title |
| P3 | case | [2026-12-04-integer-partial-codec](../../statistics/2026-12-04-integer-partial-codec/README.md) | Lossless integer partial-vector storage | title |
| P3 | case | [2026-12-04-integer-partial-codec-recheck](../../statistics/2026-12-04-integer-partial-codec-recheck/README.md) | Direct replay from the archived integer partials | title |
| P3 | case | [2026-12-04-linear-pair-storage](../../statistics/2026-12-04-linear-pair-storage/README.md) | Exact linear precision pairs versus fine-only requantization — 4 December 2026 | title |
| P3 | case | [2026-12-04-pooled-accumulator-capacity.md](../../2026-12-04-pooled-accumulator-capacity.md) | Fixed bases with bounded fourth-word exceptions | title |
| P3 | case | [2026-12-04-shared-scale-packet-validation.md](../../2026-12-04-shared-scale-packet-validation.md) | Shared-scale precision cells: full-model and disjoint-holdout controls | title |
| P3 | case | [2026-12-04-shared-zero-cohorts](../../statistics/2026-12-04-shared-zero-cohorts/README.md) | Shared-zero cohorts and unified-range controls | title |
| P3 | case | [2026-12-04-shared-zero-cohorts.md](../../2026-12-04-shared-zero-cohorts.md) | Scalar zeros, common masks and range coalescence | title |
| P3 | case | [2026-12-04-spatial-cohort-capacity](../../statistics/2026-12-04-spatial-cohort-capacity/README.md) | Spatial packet capacity and weight programming controls | title |
| P3 | case | [2026-12-04-spatial-cohort-capacity.md](../../2026-12-04-spatial-cohort-capacity.md) | Source compression can change weight reuse, but direct 5-bit weakens the case | title |
| P3 | case | [2026-12-04-spatial-source-packets](../../statistics/2026-12-04-spatial-source-packets/README.md) | Spatial source packets: wire evidence and independent audit | title |
| P3 | case | [2026-12-04-spatial-source-packets.md](../../2026-12-04-spatial-source-packets.md) | Concrete spatial source packing and K-major access | title |
| P3 | foundation | [2026-12-05-finite-window-feeder.md](../../2026-12-05-finite-window-feeder.md) | Finite source feeder: stronger reuse removes a large apparent F2 advantage | title |
| P3 | foundation | [2026-12-05-scale-cohort-reader](../../statistics/2026-12-05-scale-cohort-reader/README.md) | Finite concurrent scale-packet reader evidence | title |
| P3 | case | [2026-12-05-scale-memory-layout](../../statistics/2026-12-05-scale-memory-layout/README.md) | Live code/scale placement microcontract evidence | title |
| P3 | case | [2026-12-05-scale-memory-layout.md](../../2026-12-05-scale-memory-layout.md) | Live scale placement: bank conflicts, stronger mappings and cold metadata | title |
| P3 | foundation | [2026-12-05-scale-reader-lookahead.md](../../2026-12-05-scale-reader-lookahead.md) | Finite packet lookahead in a once-through source reader | title |
| P3 | case | [2026-12-05-spatial-linear-controls](../../statistics/2026-12-05-spatial-linear-controls/README.md) | Current source/weight scale ablations | title |
| P3 | case | [2026-12-06-coincident-lattice-scores](../../statistics/2026-12-06-coincident-lattice-scores/README.md) | Scalar and packet score-activity evidence | title |
| P3 | case | [2026-12-06-compatible-integer-modes-packed](../../statistics/2026-12-06-compatible-integer-modes-packed/README.md) | Packed K256 matched modes: complete evidence | title |
| P3 | case | [2026-12-06-context-source-orders.md](../../2026-12-06-context-source-orders.md) | Source reuse must be compatible with receiving weight contexts | title |
| P3 | case | [2026-12-06-frozen-source-storage](../../statistics/2026-12-06-frozen-source-storage/README.md) | Frozen source storage eligibility | title |
| P3 | case | [2026-12-06-frozen-source-storage.md](../../2026-12-06-frozen-source-storage.md) | BF16 is an exact raw-source control on the current frozen activations | title |
| P3 | case | [2026-12-06-producer-zero-headers.md](../../2026-12-06-producer-zero-headers.md) | Zero-aware metadata closes one producer readiness obligation | title |
| P3 | case | [2026-12-06-quarter-lattice-queries](../../statistics/2026-12-06-quarter-lattice-queries/README.md) | Shared quarter-lattice source query evidence | title |
| P3 | case | [2026-12-06-raw-column-cache](../../statistics/2026-12-06-raw-column-cache/README.md) | Window-local FP32 transform and final INT8 column cache | title |
| P3 | case | [2026-12-06-raw-column-cache.md](../../2026-12-06-raw-column-cache.md) | A strong raw-source control needs only four FP32 scratch vectors | title |
| P3 | case | [2026-12-06-raw-coordinate-stream.md](../../2026-12-06-raw-coordinate-stream.md) | A raw coordinate can be quantized and emitted without an M-row code cache | title |
| P3 | case | [2026-12-06-raw-retention-geometry](../../statistics/2026-12-06-raw-retention-geometry/README.md) | Conditional raw-cache retention geometry | title |
| P3 | case | [2026-12-06-raw-retention-geometry.md](../../2026-12-06-raw-retention-geometry.md) | Raw-cache retention needs whole-layer geometry and a result-buffer control | title |
| P3 | case | [2026-12-06-representation-costs.md](../../2026-12-06-representation-costs.md) | Representation capacity interacts with weights, output state and recomputation | title |
| P3 | case | [2026-12-06-shared-lattice-frontend.md](../../2026-12-06-shared-lattice-frontend.md) | A complete model now uses the shared integer-query frontend | title |
| P3 | case | [2026-12-06-shared-lattice-vision](../../statistics/2026-12-06-shared-lattice-vision/README.md) | Complete-model shared lattice frontend evidence | title |
| P3 | case | [2026-12-06-six-vs-twelve-retention](../../statistics/2026-12-06-six-vs-twelve-retention/README.md) | Verified six-plane versus conservative twelve-plane result storage | title |
| P3 | case | [2026-12-06-six-vs-twelve-retention.md](../../2026-12-06-six-vs-twelve-retention.md) | Result retention changes the raw-source baseline before quantization claims | title |
| P3 | case | [2026-12-06-spatial-lattice-weights](../../statistics/2026-12-06-spatial-lattice-weights/README.md) | Spatial lattice preparation and exact fixed-scale bounds | title |
| P3 | case | [2026-12-06-virtual-nearest-source.md](../../2026-12-06-virtual-nearest-source.md) | Virtual nearest sources remove an apparent precision/residency advantage | title |
| P3 | case | [2026-12-07-cohort-header-reuse](../../statistics/2026-12-07-cohort-header-reuse/README.md) | First-panel affine header reuse evidence | title |
| P3 | case | [2026-12-07-common-k-factor-controls](../../statistics/2026-12-07-common-k-factor-controls/README.md) | Common-K quantization and scale-placement factor controls | title |
| P3 | case | [2026-12-07-compact-query-retention](../../statistics/2026-12-07-compact-query-retention/README.md) | Compact shared-query and matched-retention evidence | title |
| P3 | case | [2026-12-07-compact-source-streaming-inverse](../../statistics/2026-12-07-compact-source-streaming-inverse/README.md) | Compact source cache and eight-plane late-inverse verification | title |
| P3 | application | [2026-12-07-contiguous-high-state.md](../../2026-12-07-contiguous-high-state.md) | Consecutive LTX tokens change the correction-reuse result | title |
| P3 | case | [2026-12-07-current-affine-source-lifetimes](../../statistics/2026-12-07-current-affine-source-lifetimes/README.md) | Current affine F2 source lifetime evidence | title |
| P3 | application | [2026-12-07-ltx-native-step-reentry](../../statistics/2026-12-07-ltx-native-step-reentry/README.md) | Complete native LTX step reentry with streamed weights | title |
| P3 | case | [2026-12-07-metadata-state-envelope](../../statistics/2026-12-07-metadata-state-envelope/README.md) | Encoded exponent feedback: functional replay and header placement | title |
| P3 | case | [2026-12-07-narrow-carry-cache](../../statistics/2026-12-07-narrow-carry-cache/README.md) | Narrow exact-correction cache screen | title |
| P3 | case | [2026-12-07-owned-source](../../statistics/2026-12-07-owned-source/README.md) | Writer-owned source placement and graph-route controls | title |
| P3 | case | [2026-12-07-owned-source.md](../../2026-12-07-owned-source.md) | Writer-owned activations preserve decoder bits; source lifetime still limits capacity | title |
| P3 | application | [2026-12-07-partial-state-storage](../../statistics/2026-12-07-partial-state-storage/README.md) | Stored-state precision on twelve frozen LTX projections | title |
| P3 | case | [2026-12-07-shared-affine-portability](../../statistics/2026-12-07-shared-affine-portability/README.md) | Shared affine source portability evidence | title |
| P3 | case | [2026-12-07-shared-affine-refinement](../../statistics/2026-12-07-shared-affine-refinement/README.md) | Shared affine-normalized refinement evidence | title |
| P3 | case | [2026-12-07-tagged-high-stream.md](../../2026-12-07-tagged-high-stream.md) | HIGH reuse after removing the intermediate-product FIFOs | title |
| P3 | foundation | [2026-12-08-axis-scale-sharing](../../statistics/2026-12-08-axis-scale-sharing/README.md) | Current inverse-axis scaling and prepared-bound controls | title |
| P3 | foundation | [2026-12-08-axis-scale-sharing.md](../../2026-12-08-axis-scale-sharing.md) | Current inverse-axis scale sharing: numerical gain, prepared-bound counterexample | title |
| P3 | case | [2026-12-08-byte-window-packets](../../statistics/2026-12-08-byte-window-packets/README.md) | 2026-12-08-byte-window-packets | title |
| P3 | case | [2026-12-08-coordinate-state](../../statistics/2026-12-08-coordinate-state/README.md) | Narrow coordinate-state numerical and placement evidence | title |
| P3 | case | [2026-12-08-isolated-axis-inverse.md](../../2026-12-08-isolated-axis-inverse.md) | Isolated-coordinate inverse: executed arithmetic, storage and full-model gates | title |
| P3 | case | [2026-12-08-isolated-weight-execution](../../statistics/2026-12-08-isolated-weight-execution/README.md) | Executed isolated-weight receiver evidence | title |
| P3 | case | [2026-12-08-isolated-weight-execution.md](../../2026-12-08-isolated-weight-execution.md) | Compatible isolated-weight scales: executed quality and packet controls | title |
| P3 | case | [2026-12-08-isolated-weight-grid](../../statistics/2026-12-08-isolated-weight-grid/README.md) | Prepared weight-grid control evidence | title |
| P3 | case | [2026-12-08-isolated-weight-grid.md](../../2026-12-08-isolated-weight-grid.md) | Finer prepared-weight scales: stronger control for the packed receiver | title |
| P3 | application | [2026-12-08-ltx-deferred-return](../../statistics/2026-12-08-ltx-deferred-return/README.md) | Exact prefix retention before a fixed-width result interface | title |
| P3 | application | [2026-12-08-ltx-tie-holds.md](../../2026-12-08-ltx-tie-holds.md) | Nearest-tie choices add little operand reuse on contiguous LTX inputs | title |
| P3 | case | [2026-12-08-mixed-inverse-state](../../statistics/2026-12-08-mixed-inverse-state/README.md) | Mixed inverse arithmetic and exact integer-state storage | title |
| P3 | case | [2026-12-08-packed-complex-products](../../statistics/2026-12-08-packed-complex-products/README.md) | Packed complex products: native gate and common-budget projections | title |
| P3 | case | [2026-12-08-packed-complex-products.md](../../2026-12-08-packed-complex-products.md) | Packed complex products: fewer fixed issues, more valid arithmetic | title |
| P3 | case | [2026-12-08-packed-complex-state](../../statistics/2026-12-08-packed-complex-state/README.md) | Packed real Winograd coordinate-state evidence | title |
| P3 | case | [2026-12-08-packed-complex-state.md](../../2026-12-08-packed-complex-state.md) | Conjugate-packed Winograd state with typed retention and a real-only inverse | title |
| P3 | case | [2026-12-08-packed-component-range-screen](../../statistics/2026-12-08-packed-component-range-screen/README.md) | Supplementary component-range screen | title |
| P3 | case | [2026-12-08-packed-inverse](../../statistics/2026-12-08-packed-inverse/README.md) | Packed inverse evidence | title |
| P3 | case | [2026-12-08-packed-inverse.md](../../2026-12-08-packed-inverse.md) | Packed integer inverse roles: exact outputs and conditional traffic savings | title |
| P3 | foundation | [2026-12-08-packet-batch-dominance](../../statistics/2026-12-08-packet-batch-dominance/README.md) | Weight-stationary counterexample to packet-batch reload savings | title |
| P3 | case | [2026-12-08-panel-representations](../../statistics/2026-12-08-panel-representations/README.md) | Paid panel reuse across three source representations | title |
| P3 | case | [2026-12-08-panel-representations.md](../../2026-12-08-panel-representations.md) | Prepared-row reuse after charging source and result buffers | title |
| P3 | case | [2026-12-08-raw-scale-lifetime](../../statistics/2026-12-08-raw-scale-lifetime/README.md) | Raw/scale lifetime execution evidence | title |
| P3 | case | [2026-12-08-raw-scale-lifetime.md](../../2026-12-08-raw-scale-lifetime.md) | Reusing raw-result storage for live scales | title |
| P3 | case | [2026-12-08-source-correction-and-escape.md](../../2026-12-08-source-correction-and-escape.md) | Fixed-grid repair and escape storage: weak source-only gates | title |
| P3 | case | [2026-12-08-supported-inverse.md](../../2026-12-08-supported-inverse.md) | Known-zero inverse and shared scale products are stronger baselines | title |
| P3 | case | [2026-12-08-three-plus-one-sources.md](../../2026-12-08-three-plus-one-sources.md) | Isolate one coordinate before sharing the other three scales | title |
| P3 | application | [2026-12-08-wan-cache-code-deltas](../../statistics/2026-12-08-wan-cache-code-deltas/README.md) | Exact differences inside the unchanged six-bit Wan cache grid | title |
| P3 | application | [2026-12-08-wan-cache-code-deltas.md](../../2026-12-08-wan-cache-code-deltas.md) | Exact code differences inside the P6 video cache: a weak increment | title |
| P3 | case | [2026-12-09-bf16-query-storage](../../statistics/2026-12-09-bf16-query-storage/README.md) | BF16 query-storage observations | title |
| P3 | case | [2026-12-09-bf16-query-storage.md](../../2026-12-09-bf16-query-storage.md) | Late integer queries from packed BF16 activation windows | title |
| P3 | case | [2026-12-09-glu-storage-residency](../../statistics/2026-12-09-glu-storage-residency/README.md) | GLUMBConv storage, local errors and RAW fusion control | title |
| P3 | case | [2026-12-09-glu-storage-residency.md](../../2026-12-09-glu-storage-residency.md) | GLUMBConv: low-bit storage versus stronger RAW schedules | title |
| P3 | case | [2026-12-09-paired-rounding-reuse](../../statistics/2026-12-09-paired-rounding-reuse/README.md) | Paired-rounding support and probability evidence | title |
| P3 | case | [2026-12-09-paired-rounding-reuse.md](../../2026-12-09-paired-rounding-reuse.md) | Paired stochastic rounding: scalar agreement versus native vector reuse | title |
| P3 | case | [2026-12-09-prefix-tie-layout-cost.md](../../2026-12-09-prefix-tie-layout-cost.md) | Ordered-prefix follow-up: charge the input-layout conversion | title |
| P3 | case | [2026-12-09-query-bitplane-reads](../../statistics/2026-12-09-query-bitplane-reads/README.md) | Query-conditioned bitplane read evidence | title |
| P3 | case | [2026-12-09-query-bitplane-reads.md](../../2026-12-09-query-bitplane-reads.md) | Exact query certificates do not imply useful fine-bit read gating | title |
| P3 | case | [2026-12-09-unary-sharing](../../statistics/2026-12-09-unary-sharing/README.md) | Exact unary sharing and prefix evidence | title |
| P3 | case | [2026-12-09-unary-sharing-contract.md](../../2026-12-09-unary-sharing-contract.md) | Unary stream sharing: exact covariance and prefix semantics | title |
| P3 | case | [2026-12-09-weight-reuse-opportunity](../../statistics/2026-12-09-weight-reuse-opportunity/README.md) | Saved-geometry weight-reuse evidence | title |
| P3 | case | [2026-12-09-weight-reuse-opportunity.md](../../2026-12-09-weight-reuse-opportunity.md) | Weight reuse: distinguish interfaces and price the alternative loop order | title |
| P3 | foundation | [2026-12-10-coupled-codec](../../statistics/2026-12-10-coupled-codec/README.md) | Finite coupling and paired-codec evidence | title |
| P3 | foundation | [2026-12-10-coupled-codec.md](../../2026-12-10-coupled-codec.md) | Finite rounding coupling against a strong paired-code container | title |
| P3 | foundation | [2026-12-11-support-algebra.md](../../2026-12-11-support-algebra.md) | Finite support algebra passes independent hosted replay | title |
| P3 | foundation | [2026-12-12-finite-dual-correction.md](../../2026-12-12-finite-dual-correction.md) | Fixed-direction correction retains modest gains with a finite FP32 epilogue | title |
| P3 | case | [2026-12-12-pairing-class-floor](../../statistics/2026-12-12-pairing-class-floor/README.md) | Complete packet-local pairing-class comparison | title |
| P3 | case | [2026-12-12-pairing-class-floor.md](../../2026-12-12-pairing-class-floor.md) | A packet-local pair-class limit, with an enclosed RNE reference | title |
| P3 | case | [2026-12-13-directed-packing](../../statistics/2026-12-13-directed-packing/README.md) | Complete directed native source and packing-control evidence | title |
| P3 | case | [2026-12-13-directed-packing.md](../../2026-12-13-directed-packing.md) | Native matrix-source changes, packing comparisons and tolerance controls | title |
| P3 | foundation | [2026-12-13-finite-source-composition.md](../../2026-12-13-finite-source-composition.md) | Finite source spacing can change the worst optimal packet count | title |
| P3 | case | [2026-12-13-future-rescale.md](../../2026-12-13-future-rescale.md) | Exact retained state for future rescaling | title |
| P3 | foundation | [2026-12-13-packet-grouping](../../statistics/2026-12-13-packet-grouping/README.md) | Complete finite packet-grouping evidence | title |
| P3 | case | [2026-12-13-packet-grouping.md](../../2026-12-13-packet-grouping.md) | Grouping phase can preserve or amplify a resource discrepancy | title |
| P3 | case | [2026-12-13-packing-comparison](../../statistics/2026-12-13-packing-comparison/README.md) | Complete native packing and source-identity compilation evidence | title |
| P3 | case | [2026-12-13-packing-comparison.md](../../2026-12-13-packing-comparison.md) | Native reconstruction, record bytes and aliased feeder comparisons | title |
| P3 | case | [2026-12-13-positive-response-storage-failure](../../statistics/2026-12-13-positive-response-storage-failure/README.md) | Positive response evidence: first storage failure | title |
| P3 | case | [2026-12-13-positive-response-storage-failure-v2](../../statistics/2026-12-13-positive-response-storage-failure-v2/README.md) | Second response storage failure | title |
| P3 | case | [2026-12-14-bf16-cache-expansion](../../statistics/2026-12-14-bf16-cache-expansion/README.md) | Source-free bounded-error BF16 cache expansion | title |
| P3 | foundation | [2026-12-14-finite-native-cache](../../statistics/2026-12-14-finite-native-cache/README.md) | Finite native queries with sparse power exceptions | title |
| P3 | case | [2026-12-14-lossless-source-cache](../../statistics/2026-12-14-lossless-source-cache/README.md) | Lossless source controls and late query budgets | title |
| P3 | case | [2026-12-14-radix-scale-placement.md](../../2026-12-14-radix-scale-placement.md) | Exact scale placement with prepared-weight constraints | title |
| P3 | case | [2026-12-15-packed-source-applicability](../../statistics/2026-12-15-packed-source-applicability/README.md) | Complete source-probability and layout evidence | title |
| P3 | case | [2026-12-15-packed-source-applicability.md](../../2026-12-15-packed-source-applicability.md) | Source preparation changes the validity of a packed rounding model | title |
| P3 | foundation | [2026-12-15-range-menu-carrier.md](../../2026-12-15-range-menu-carrier.md) | Finite current-range precision menu: complete packed verification | title |
| P3 | application | [2026-12-16-archived-grn-row-release](../../statistics/2026-12-16-archived-grn-row-release/README.md) | Row-wise result release at a matched byte budget | title |
| P3 | case | [2026-12-16-decoder-channel-readiness](../../statistics/2026-12-16-decoder-channel-readiness/README.md) | Channel and spatial readiness in decoder traces | title |
| P3 | case | [2026-12-16-delayed-affine-readout](../../statistics/2026-12-16-delayed-affine-readout/README.md) | Delayed normalization before a learned matrix readout | title |
| P3 | case | [2026-12-16-learned-gemm-operand-placement](../../statistics/2026-12-16-learned-gemm-operand-placement/README.md) | Encoding before and after the operand store of a learned GEMM | title |
| P3 | application | [2026-12-16-ltx-cohort-capacity](../../statistics/2026-12-16-ltx-cohort-capacity/README.md) | Capacity and service certificates for mixed LTX cohorts | title |
| P3 | foundation | [2026-12-16-operand-retention-contract](../../statistics/2026-12-16-operand-retention-contract/README.md) | Operand traffic under finite source and result retention | title |
| P3 | case | [2026-12-16-wide-suffix-transfer](../../statistics/2026-12-16-wide-suffix-transfer/README.md) | Compiled wide continuation time with raw clocks and result storage credits | title |
| P3 | case | [2026-12-17-exact-operand-gap](../../statistics/2026-12-17-exact-operand-gap/README.md) | Exact operand retention under store and decoder constraints | title |
| P3 | application | [2026-12-17-ltx-resident-context](../../statistics/2026-12-17-ltx-resident-context/README.md) | Resident weight fragments and transient result storage | title |
| P3 | case | [2026-12-17-ordered-buffer-flow](../../statistics/2026-12-17-ordered-buffer-flow/README.md) | Ordered preparation and retirement under buffer limits | title |
| P3 | case | [2026-12-17-packet-permutation-orbit](../../statistics/2026-12-17-packet-permutation-orbit/README.md) | Weight-directed observations under a bank fan-in constraint | title |
| P3 | case | [2026-12-17-paired-activation-sharing](../../statistics/2026-12-17-paired-activation-sharing/README.md) | Shared paired rounding across two full output panels | title |
| P3 | case | [2026-12-17-reused-prefix-joint](../../statistics/2026-12-17-reused-prefix-joint/README.md) | Joint tail bounds after a useful wide prefix | title |
| P3 | case | [2026-12-17-route-order-replay](../../statistics/2026-12-17-route-order-replay/README.md) | Joint execution-route and issue-order search | title |
| P3 | case | [2026-12-17-route-partition-replay](../../statistics/2026-12-17-route-partition-replay/README.md) | Connected route choices under numerical and resource budgets | title |
| P3 | case | [2026-12-17-shared-shift-selective-refinement](../../statistics/2026-12-17-shared-shift-selective-refinement/README.md) | Exact-lane information and selective INT4 refinement | title |
| P3 | case | [2026-12-17-shared-spatial-weight-basis](../../statistics/2026-12-17-shared-spatial-weight-basis/README.md) | Weight storage and receiver support for two hardware convolution paths | title |
| P3 | application | [2026-12-17-wan-cache-publication](../../statistics/2026-12-17-wan-cache-publication/README.md) | Frame ownership and last-use publication in the Wan causal cache | title |
| P3 | case | [2026-12-17-window-read-retention](../../statistics/2026-12-17-window-read-retention/README.md) | Bank reads and retention across two convolution lowerings | title |
| P3 | case | [2026-12-18-centered-prefix](../../statistics/2026-12-18-centered-prefix/README.md) | Packet-conditioned centered prefixes and constant operands | title |
| P3 | application | [2026-12-18-grn-indexed-refill](../../statistics/2026-12-18-grn-indexed-refill/README.md) | Spatial row placement across the ConvNeXt V2 GRN/FC2 cut | title |
| P3 | application | [2026-12-18-grn-reciprocal-retention](../../statistics/2026-12-18-grn-reciprocal-retention/README.md) | Retaining matrix projection state before a GRN denominator arrives | title |
| P3 | application | [2026-12-18-ltx-repriced-retention](../../statistics/2026-12-18-ltx-repriced-retention/README.md) | Credit from committed SiLU activation panels | title |
| P3 | case | [2026-12-18-reusable-int8-prefix](../../statistics/2026-12-18-reusable-int8-prefix/README.md) | Exact INT8 continuation after a narrower activation prefix | title |
| P3 | case | [2026-12-18-rounded-shared-contribution](../../statistics/2026-12-18-rounded-shared-contribution/README.md) | Shared contributions across low-bit receiver casts | title |
| P3 | application | [2026-12-18-sana-cap-aware-retention](../../statistics/2026-12-18-sana-cap-aware-retention/README.md) | Finite accuracy and finite retention at a centered receiver | title |
| P4 | artifact | [2026-11-30-wan22-temporal-weights.csv](../../2026-11-30-wan22-temporal-weights.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-five-weight-setup-scenarios.csv](../../2026-12-01-five-weight-setup-scenarios.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-five-weight-setup-summary.json](../../2026-12-01-five-weight-setup-summary.json) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-sana-both-axis-weights](../../statistics/2026-12-01-sana-both-axis-weights/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-sana-both-axis-weights.csv](../../2026-12-01-sana-both-axis-weights.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-shared-source-adaptive](../../statistics/2026-12-01-shared-source-adaptive/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-shared-source-adaptive-inputs.csv](../../2026-12-01-shared-source-adaptive-inputs.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-shared-source-adaptive.csv](../../2026-12-01-shared-source-adaptive.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-shared-source-decoder](../../statistics/2026-12-01-shared-source-decoder/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-shared-source-decoder-inputs.csv](../../2026-12-01-shared-source-decoder-inputs.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-shared-source-decoder.csv](../../2026-12-01-shared-source-decoder.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-shared-source-f2-elision](../../statistics/2026-12-01-shared-source-f2-elision/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-shared-source-f2-elision-inputs.csv](../../2026-12-01-shared-source-f2-elision-inputs.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-shared-source-f2-elision.csv](../../2026-12-01-shared-source-f2-elision.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-shared-source-f2-scope.json](../../2026-12-01-shared-source-f2-scope.json) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-wan-weight-controls](../../statistics/2026-12-01-wan-weight-controls/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-wan-weight-controls-audit.json](../../2026-12-01-wan-weight-controls-audit.json) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-wan-weight-controls-contrasts.csv](../../2026-12-01-wan-weight-controls-contrasts.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-wan-weight-controls.csv](../../2026-12-01-wan-weight-controls.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-04-packet-heldout](../../statistics/2026-12-04-packet-heldout/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-04-shared-scale-packets](../../statistics/2026-12-04-shared-scale-packets/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-14-radix-scale-placement](../../statistics/2026-12-14-radix-scale-placement/) | Data only. Follow the day catalogue for reports using these files. | files |
