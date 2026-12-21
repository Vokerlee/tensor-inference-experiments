# Convolution, im2col and Winograd

[Key and first reads](../README.md) · [Cross-references by day](../../catalogue/README.md)

**Finding.** A shape-only mixed policy issued 17.66% fewer input vectors than the matched eight-bit control on four reused inputs. Reduction width and inverse work can change the preferred axes.

**Limit.** Use the mixed static control. An issue count alone cannot establish latency or energy savings.

**Evidence.** [winograd](../../2026-11-24-winograd.md) · [winograd reduction and output cost](../../2026-12-04-winograd-reduction-and-output-cost.md)

Read P1 first. Historical descriptions marked title, comparison or limits use report headings. Check the linked study before drawing conclusions.

| Read | Role | Report | Finding or title | Basis |
|---|---|---|---|---|
| P1 | application | [2026-12-04-winograd-reduction-and-output-cost.md](../../2026-12-04-winograd-reduction-and-output-cost.md) | Changing reduction width changes the useful transform axes. Include partial sums and inverse transforms. | reviewed |
| P2 | case | [2026-11-24-winograd.md](../../2026-11-24-winograd.md) | Precision, convolution transforms and bounded source reuse | limits |
| P2 | case | [2026-12-07-convolution-low-partial-widths.md](../../2026-12-07-convolution-low-partial-widths.md) | INT16/INT24 frame selection is weak for the strong convolution control | limits |
| P2 | case | [2026-12-07-post-control-stage-demand.md](../../2026-12-07-post-control-stage-demand.md) | Nonmatrix work can constrain the useful rate of a quantized Winograd backend | limits |
| P2 | case | [2026-12-18-convolution-overlap](../../statistics/2026-12-18-convolution-overlap/README.md) | Repeated operand errors at a common vector receiver | comparison |
| P2 | case | [2026-12-20-conv-protected-vector-join](../../statistics/2026-12-20-conv-protected-vector-join/README.md) | A fixed decision boundary for a convolution and its late vector join | comparison |
| P2 | application | [2026-12-20-wan-launch-liveness](../../statistics/2026-12-20-wan-launch-liveness/README.md) | A retained-value separator explains the Winograd capacity gap | comparison |
| P2 | application | [2026-12-20-wan-subframe-addresses](../../statistics/2026-12-20-wan-subframe-addresses/README.md) | Last-reader address reuse in direct and Winograd convolution | comparison |
| P2 | application | [2026-12-21-wan-write-coalescing](../../statistics/2026-12-21-wan-write-coalescing/README.md) | Combining writes instead of assembling reads in a Wan convolution feeder | comparison |
| P3 | case | [2026-11-24-winograd-axis-model](../../statistics/2026-11-24-winograd-axis-model/README.md) | Preserved Winograd axis-model evidence | title |
| P3 | case | [2026-11-24-winograd-f4-model](../../statistics/2026-11-24-winograd-f4-model/README.md) | Preserved Winograd f4-model evidence | title |
| P3 | case | [2026-11-24-winograd-floating](../../statistics/2026-11-24-winograd-floating/README.md) | Preserved Winograd evidence: floating | title |
| P3 | case | [2026-11-24-winograd-fp8-model](../../statistics/2026-11-24-winograd-fp8-model/README.md) | Preserved Winograd fp8-model evidence | title |
| P3 | case | [2026-11-24-winograd-integer-discovery](../../statistics/2026-11-24-winograd-integer-discovery/README.md) | Preserved Winograd evidence: integer-discovery | title |
| P3 | case | [2026-11-24-winograd-mixed-model](../../statistics/2026-11-24-winograd-mixed-model/README.md) | Complete joint precision/transform controls | title |
| P3 | case | [2026-11-24-winograd-native](../../statistics/2026-11-24-winograd-native/README.md) | Matched native plane-rounding and retention evidence | title |
| P3 | case | [2026-11-24-winograd-operators](../../statistics/2026-11-24-winograd-operators/README.md) | Preserved Winograd evidence: operators | title |
| P3 | case | [2026-11-24-winograd-support-model](../../statistics/2026-11-24-winograd-support-model/README.md) | Complete producer-support geometry comparisons | title |
| P3 | case | [2026-11-30-producer-grid-shifted-input.md](../../2026-11-30-producer-grid-shifted-input.md) | Aligning source cells with convolution windows | title |
| P3 | case | [2026-11-30-winograd-integer-followup](../../statistics/2026-11-30-winograd-integer-followup/README.md) | Four-input integer Winograd follow-up evidence | title |
| P3 | case | [2026-11-30-winograd-integer-followup.md](../../2026-11-30-winograd-integer-followup.md) | Integer Winograd: four-input follow-up | title |
| P3 | case | [2026-11-30-winograd-integer-input](../../statistics/2026-11-30-winograd-integer-input/README.md) | Integer spatial-input Winograd evidence | title |
| P3 | case | [2026-11-30-winograd-integer-input.md](../../2026-11-30-winograd-integer-input.md) | Spatial quantization before integer Winograd transforms | title |
| P3 | case | [2026-12-01-f4-four-input-controls.md](../../2026-12-01-f4-four-input-controls.md) | F4 loses fidelity in this configuration despite exact matched reconciliation | title |
| P3 | case | [2026-12-01-replication-support.md](../../2026-12-01-replication-support.md) | Source quantization can destroy producer-derived Winograd zeros | title |
| P3 | application | [2026-12-01-sana-exact-factor](../../statistics/2026-12-01-sana-exact-factor/README.md) | Exact factor-normalized A8 Winograd: complete SANA pilot | title |
| P3 | case | [2026-12-01-winograd-factor-controls.md](../../2026-12-01-winograd-factor-controls.md) | F4 factor controls and a scale-observer boundary effect | title |
| P3 | case | [2026-12-01-winograd-scale-formats.md](../../2026-12-01-winograd-scale-formats.md) | Complete-decoder INT8 scale-format controls | title |
| P3 | application | [2026-12-02-ltx-encoded-convolution-controls](../../statistics/2026-12-02-ltx-encoded-convolution-controls/README.md) | Sampled encoded LTX convolution controls | title |
| P3 | application | [2026-12-02-ltx-native-convolution-captures](../../statistics/2026-12-02-ltx-native-convolution-captures/README.md) | Native LTX convolution captures | title |
| P3 | application | [2026-12-02-sana-discovery-common-winograd-observer](../../statistics/2026-12-02-sana-discovery-common-winograd-observer/README.md) | SANA discovery: common-output Winograd selection probes | title |
| P3 | application | [2026-12-02-sana-discovery-verified-winograd-families](../../statistics/2026-12-02-sana-discovery-verified-winograd-families/README.md) | SANA discovery: published Winograd transform-family controls | title |
| P3 | application | [2026-12-02-sana-followup-common-winograd-observer](../../statistics/2026-12-02-sana-followup-common-winograd-observer/README.md) | SANA followup: common-output Winograd selection probes | title |
| P3 | application | [2026-12-02-sana-followup-verified-winograd-families](../../statistics/2026-12-02-sana-followup-verified-winograd-families/README.md) | SANA followup: published Winograd transform-family controls | title |
| P3 | case | [2026-12-04-winograd-reduction-axis-costs](../../statistics/2026-12-04-winograd-reduction-axis-costs/README.md) | Decoder reduction width, transform axes and output arithmetic | title |
| P3 | case | [2026-12-05-producer-exact-winograd](../../statistics/2026-12-05-producer-exact-winograd/README.md) | Producer-grid exact Winograd evidence | title |
| P3 | case | [2026-12-05-producer-exact-winograd.md](../../2026-12-05-producer-exact-winograd.md) | Exact producer codes: correct integer transforms, shared packing benefit | title |
| P3 | case | [2026-12-05-sparse-high-winograd](../../statistics/2026-12-05-sparse-high-winograd/README.md) | Exact sparse high-weight substitution | title |
| P3 | case | [2026-12-05-spatial-affine-winograd](../../statistics/2026-12-05-spatial-affine-winograd/README.md) | Spatial affine F2 headroom evidence | title |
| P3 | case | [2026-12-05-spatial-affine-winograd.md](../../2026-12-05-spatial-affine-winograd.md) | Exact spatial F2 recoding: headroom is not a free fast path | title |
| P3 | case | [2026-12-05-spatial-winograd-digits](../../statistics/2026-12-05-spatial-winograd-digits/README.md) | Exact digit-F2 and matched cohort evidence | title |
| P3 | case | [2026-12-05-spatial-winograd-digits.md](../../2026-12-05-spatial-winograd-digits.md) | Exact wide-plane execution changes the spatial F2 opportunity | title |
| P3 | case | [2026-12-05-winograd-column-lifetime](../../statistics/2026-12-05-winograd-column-lifetime/README.md) | Column-streamed Winograd lifetime evidence | title |
| P3 | case | [2026-12-05-winograd-column-lifetime.md](../../2026-12-05-winograd-column-lifetime.md) | Column-streamed F2 inverse: bounded state with explicit competing schedules | title |
| P3 | case | [2026-12-05-winograd-packet-storage](../../statistics/2026-12-05-winograd-packet-storage/README.md) | Matched Winograd packet storage | title |
| P3 | case | [2026-12-05-winograd-packet-storage.md](../../2026-12-05-winograd-packet-storage.md) | Sparse high digits compress well, but matched post-transform weights stay smaller | title |
| P3 | case | [2026-12-05-winograd-precision-controls](../../statistics/2026-12-05-winograd-precision-controls/README.md) | Full post-transform precision controls | title |
| P3 | case | [2026-12-05-winograd-precision-controls.md](../../2026-12-05-winograd-precision-controls.md) | Higher-precision and zero-aware post-transform F2 controls | title |
| P3 | case | [2026-12-05-winograd-prefix-refinement](../../statistics/2026-12-05-winograd-prefix-refinement/README.md) | Guarded source-cache refinement: complete evidence | title |
| P3 | case | [2026-12-05-winograd-prefix-refinement.md](../../2026-12-05-winograd-prefix-refinement.md) | Exact prefix queries work, but backing reads consume the cache benefit | title |
| P3 | case | [2026-12-05-winograd-tile-basis](../../statistics/2026-12-05-winograd-tile-basis/README.md) | Adjacent Winograd tile-basis opportunities and negative gates | title |
| P3 | case | [2026-12-05-winograd-tile-basis.md](../../2026-12-05-winograd-tile-basis.md) | A shared adjacent-tile mask is weak at strict local error budgets | title |
| P3 | case | [2026-12-06-compatible-winograd-weights](../../statistics/2026-12-06-compatible-winograd-weights/README.md) | Compatible Winograd filter preparation: immutable evidence | title |
| P3 | case | [2026-12-06-compatible-winograd-weights.md](../../2026-12-06-compatible-winograd-weights.md) | Compatible integer Winograd weights: first distortion gate | title |
| P3 | case | [2026-12-06-joint-producer-winograd](../../statistics/2026-12-06-joint-producer-winograd/README.md) | Composed producer Winograd and charged schedules | title |
| P3 | case | [2026-12-06-joint-producer-winograd.md](../../2026-12-06-joint-producer-winograd.md) | Producer Winograd: exact composition and shape-dependent memory gains | title |
| P3 | case | [2026-12-06-online-winograd-scatter](../../statistics/2026-12-06-online-winograd-scatter/README.md) | Six-plane FP32 Winograd output retirement | title |
| P3 | case | [2026-12-06-online-winograd-scatter.md](../../2026-12-06-online-winograd-scatter.md) | Online Winograd retirement preserves output words with six retained planes | title |
| P3 | case | [2026-12-06-producer-coordinate-stream.md](../../2026-12-06-producer-coordinate-stream.md) | Producer-coded Winograd can emit exact digit rows with constant vector state | title |
| P3 | case | [2026-12-06-raw-winograd-frontends](../../statistics/2026-12-06-raw-winograd-frontends/README.md) | Raw BF16 frontend precision, storage and encoding controls | title |
| P3 | case | [2026-12-06-raw-winograd-frontends.md](../../2026-12-06-raw-winograd-frontends.md) | Strong raw-source controls survive the frontend numerical check | title |
| P3 | case | [2026-12-06-supported-winograd-schedules](../../statistics/2026-12-06-supported-winograd-schedules/README.md) | Supported Winograd schedules in shared argument/result arenas | title |
| P3 | case | [2026-12-06-supported-winograd-schedules.md](../../2026-12-06-supported-winograd-schedules.md) | Known support preserves source-capacity gains but weakens column retention | title |
| P3 | case | [2026-12-07-convolution-low-partial-widths](../../statistics/2026-12-07-convolution-low-partial-widths/README.md) | Frozen convolution LOW-product width inventory | title |
| P3 | case | [2026-12-07-cross-domain-winograd-digits](../../statistics/2026-12-07-cross-domain-winograd-digits/README.md) | Cross-domain Winograd digit screen — 2026-12-07 | title |
| P3 | case | [2026-12-07-cross-domain-winograd-digits.md](../../2026-12-07-cross-domain-winograd-digits.md) | Spatial source digits versus transformed Winograd digits | title |
| P3 | case | [2026-12-08-coherent46](../../statistics/2026-12-08-coherent46/README.md) | Coherent complex F4 execution evidence | title |
| P3 | case | [2026-12-08-coherent46.md](../../2026-12-08-coherent46.md) | Coherent complex F4: complete decoder quality and paid products | title |
| P3 | case | [2026-12-08-convolution-residency](../../statistics/2026-12-08-convolution-residency/README.md) | Convolution retention and cache event evidence | title |
| P3 | case | [2026-12-08-convolution-residency.md](../../2026-12-08-convolution-residency.md) | Convolution retention: separate PE programming from backing fetches | title |
| P3 | case | [2026-12-08-coordinate-state.md](../../2026-12-08-coordinate-state.md) | Narrow Winograd coordinate state with an explicit column inverse | title |
| P3 | case | [2026-12-08-mixed-inverse-state.md](../../2026-12-08-mixed-inverse-state.md) | Scale placement changes Winograd state and vector work | title |
| P3 | case | [2026-12-08-quadratic-f4](../../statistics/2026-12-08-quadratic-f4/README.md) | Classic/quadratic F4 INT8 execution evidence | title |
| P3 | case | [2026-12-08-quadratic-f4.md](../../2026-12-08-quadratic-f4.md) | Current INT8 F4: complete decoder quality and resource costs | title |
| P3 | case | [2026-12-08-typed-convolution-storage](../../statistics/2026-12-08-typed-convolution-storage/README.md) | Typed convolution storage and current-context evidence | title |
| P3 | case | [2026-12-08-typed-convolution-storage.md](../../2026-12-08-typed-convolution-storage.md) | Typed state, common memory budgets and distinct weight-memory events | title |
| P3 | case | [2026-12-09-late-convolution-query](../../statistics/2026-12-09-late-convolution-query/README.md) | Late convolution query evidence | title |
| P3 | case | [2026-12-09-late-convolution-query.md](../../2026-12-09-late-convolution-query.md) | Where late convolution quantization needs additional source information | title |
| P3 | case | [2026-12-09-residue-winograd-range](../../statistics/2026-12-09-residue-winograd-range/README.md) | Complete residue-range screen | title |
| P3 | case | [2026-12-09-residue-winograd-range.md](../../2026-12-09-residue-winograd-range.md) | Live residue-range admission: fewer issued vectors, expensive prepared banks | title |
| P3 | case | [2026-12-09-winograd-product-refinement](../../statistics/2026-12-09-winograd-product-refinement/README.md) | Progressive Winograd product-reuse evidence | title |
| P3 | case | [2026-12-09-winograd-product-refinement.md](../../2026-12-09-winograd-product-refinement.md) | Can completed F4 products make a later F2 refinement worthwhile? | title |
| P3 | case | [2026-12-10-spectral-crop-contracts.md](../../2026-12-10-spectral-crop-contracts.md) | Spectral energy, receiving weights and the valid convolution region | title |
| P3 | case | [2026-12-12-contextual-winograd](../../statistics/2026-12-12-contextual-winograd/README.md) | Complete numerical-continuation witness evidence | title |
| P3 | case | [2026-12-12-contextual-winograd.md](../../2026-12-12-contextual-winograd.md) | A source representation's contract depends on the later computation | title |
| P3 | foundation | [2026-12-16-conv-aligned-capacity](../../statistics/2026-12-16-conv-aligned-capacity/README.md) | Finite buffer sizing for hardware convolution | title |
| P3 | case | [2026-12-16-conv-arbitrated-link](../../statistics/2026-12-16-conv-arbitrated-link/README.md) | Convolution scheduling on an arbitrated matrix link | title |
| P3 | case | [2026-12-16-conv-bank-deadlines](../../statistics/2026-12-16-conv-bank-deadlines/README.md) | Bank deadlines for matched hardware convolution | title |
| P3 | case | [2026-12-16-conv-budgeted-issues](../../statistics/2026-12-16-conv-budgeted-issues/README.md) | Rounded convolution issues under a common receiving-error budget | title |
| P3 | case | [2026-12-16-conv-budgeted-width-dispatch](../../statistics/2026-12-16-conv-budgeted-width-dispatch/README.md) | Budgeted dispatch among lossless issue widths | title |
| P3 | case | [2026-12-16-conv-causal-omission](../../statistics/2026-12-16-conv-causal-omission/README.md) | Causal packet omission for affine ReLU regions | title |
| P3 | case | [2026-12-16-conv-causal-width](../../statistics/2026-12-16-conv-causal-width/README.md) | Causal width guards for matched fused convolution | title |
| P3 | case | [2026-12-16-conv-circular-feeder](../../statistics/2026-12-16-conv-circular-feeder/README.md) | Convolution source service under circular address reuse | title |
| P3 | case | [2026-12-16-conv-cohort-service](../../statistics/2026-12-16-conv-cohort-service/README.md) | Buffered convolution path selection across four-tile cohorts | title |
| P3 | case | [2026-12-16-conv-composed-service](../../statistics/2026-12-16-conv-composed-service/README.md) | Convolution service from the source banks to a vector receiver | title |
| P3 | case | [2026-12-16-conv-controlled-cohort-cycles](../../statistics/2026-12-16-conv-controlled-cohort-cycles/README.md) | Controlled service cycles on repeating convolution workloads | title |
| P3 | case | [2026-12-16-conv-conversion-frontier](../../statistics/2026-12-16-conv-conversion-frontier/README.md) | Minimum conversions near the matrix-issue optimum | title |
| P3 | case | [2026-12-16-conv-converter-launch-orders](../../statistics/2026-12-16-conv-converter-launch-orders/README.md) | Causal ready-first converter launches | title |
| P3 | foundation | [2026-12-16-conv-credit-cycle-bound](../../statistics/2026-12-16-conv-credit-cycle-bound/README.md) | Hardware throughput bounds for implicit im2col and Winograd | title |
| P3 | case | [2026-12-16-conv-credit-deletion](../../statistics/2026-12-16-conv-credit-deletion/README.md) | Which hardware buffer dependencies limit convolution throughput? | title |
| P3 | case | [2026-12-16-conv-feeder-packing-frontier](../../statistics/2026-12-16-conv-feeder-packing-frontier/README.md) | Convolution source service under bounded retention | title |
| P3 | foundation | [2026-12-16-conv-finite-format](../../statistics/2026-12-16-conv-finite-format/README.md) | Finite-precision hardware paths for convolution | title |
| P3 | case | [2026-12-16-conv-format-lifetimes](../../statistics/2026-12-16-conv-format-lifetimes/README.md) | Feeder residence and regeneration for archived im2col decisions | title |
| P3 | case | [2026-12-16-conv-fused-contrast](../../statistics/2026-12-16-conv-fused-contrast/README.md) | Winograd plane pruning for a known receiving contrast | title |
| P3 | case | [2026-12-16-conv-generated-weights](../../statistics/2026-12-16-conv-generated-weights/README.md) | Generated low-bit Winograd weights on archived fragments | title |
| P3 | case | [2026-12-16-conv-independent-window-optimum](../../statistics/2026-12-16-conv-independent-window-optimum/README.md) | The exact price of sharing a rounding decision in im2col | title |
| P3 | case | [2026-12-16-conv-ingress-mass](../../statistics/2026-12-16-conv-ingress-mass/README.md) | Streaming signed-mass intervals for receiver certificates | title |
| P3 | case | [2026-12-16-conv-joint-mask-residence](../../statistics/2026-12-16-conv-joint-mask-residence/README.md) | Joint precision and feeder residence at a fixed conversion budget | title |
| P3 | case | [2026-12-16-conv-joint-relu](../../statistics/2026-12-16-conv-joint-relu/README.md) | Joint ReLU support for rounded convolution operands | title |
| P3 | case | [2026-12-16-conv-late-side-input](../../statistics/2026-12-16-conv-late-side-input/README.md) | Preparing convolution operands before a late receiver input | title |
| P3 | case | [2026-12-16-conv-lattice-promotion](../../statistics/2026-12-16-conv-lattice-promotion/README.md) | BF16 pair escapes through hardware convolution preparation | title |
| P3 | case | [2026-12-16-conv-lend-link-slots](../../statistics/2026-12-16-conv-lend-link-slots/README.md) | Borrowing idle slots on the convolution link | title |
| P3 | case | [2026-12-16-conv-lend-period-witness](../../statistics/2026-12-16-conv-lend-period-witness/README.md) | Repeating schedules for convolution link lending | title |
| P3 | case | [2026-12-16-conv-lifetime-information-budget](../../statistics/2026-12-16-conv-lifetime-information-budget/README.md) | How much price information is useful for a convolution schedule? | title |
| P3 | case | [2026-12-16-conv-link-choice](../../statistics/2026-12-16-conv-link-choice/README.md) | What information helps select a shared-link calendar | title |
| P3 | case | [2026-12-16-conv-local-cutoff](../../statistics/2026-12-16-conv-local-cutoff/README.md) | Local metadata cutoffs for convolution issue | title |
| P3 | case | [2026-12-16-conv-matched-fusion](../../statistics/2026-12-16-conv-matched-fusion/README.md) | Matched fused im2col and pruned Winograd contrast | title |
| P3 | case | [2026-12-16-conv-matrix-rate](../../statistics/2026-12-16-conv-matrix-rate/README.md) | Hardware convolution crossover under matrix service scaling | title |
| P3 | case | [2026-12-16-conv-modular-common-state](../../statistics/2026-12-16-conv-modular-common-state/README.md) | Reversible modular preparation for a deferred convolution lowering | title |
| P3 | case | [2026-12-16-conv-monotone-pair](../../statistics/2026-12-16-conv-monotone-pair/README.md) | Monotone pair receivers for im2col and Winograd | title |
| P3 | case | [2026-12-16-conv-normalized-envelope](../../statistics/2026-12-16-conv-normalized-envelope/README.md) | Joint energy bounds for normalized packet omission | title |
| P3 | case | [2026-12-16-conv-normalized-readout](../../statistics/2026-12-16-conv-normalized-readout/README.md) | Convolution packet omission before a normalized readout | title |
| P3 | case | [2026-12-16-conv-observation-service](../../statistics/2026-12-16-conv-observation-service/README.md) | Causal phase observation before hardware convolution | title |
| P3 | case | [2026-12-16-conv-observed-scale-service](../../statistics/2026-12-16-conv-observed-scale-service/README.md) | Partial reference-scale observations in timed convolution | title |
| P3 | case | [2026-12-16-conv-overlapped-observation](../../statistics/2026-12-16-conv-overlapped-observation/README.md) | Paid mode decisions with live state between convolution cohorts | title |
| P3 | case | [2026-12-16-conv-packet-coalescing](../../statistics/2026-12-16-conv-packet-coalescing/README.md) | Coalescing exact convolution packets into matrix issues | title |
| P3 | case | [2026-12-16-conv-panel-lifetime](../../statistics/2026-12-16-conv-panel-lifetime/README.md) | Receiver lifetimes in panel-local convolution generation | title |
| P3 | case | [2026-12-16-conv-periodic-cohort-service](../../statistics/2026-12-16-conv-periodic-cohort-service/README.md) | Certified repeated service of convolution cohorts | title |
| P3 | case | [2026-12-16-conv-periodic-mode-optimum](../../statistics/2026-12-16-conv-periodic-mode-optimum/README.md) | Exact periodic convolution mode choices | title |
| P3 | case | [2026-12-16-conv-plane-certificates](../../statistics/2026-12-16-conv-plane-certificates/README.md) | Mixed Winograd plane precision at a receiving separator | title |
| P3 | case | [2026-12-16-conv-pooled-error-service](../../statistics/2026-12-16-conv-pooled-error-service/README.md) | Certified error pooling changes timed convolution choices | title |
| P3 | case | [2026-12-16-conv-prepared-residency](../../statistics/2026-12-16-conv-prepared-residency/README.md) | Raw and prepared operand residency in fused Winograd | title |
| P3 | case | [2026-12-16-conv-preview-service](../../statistics/2026-12-16-conv-preview-service/README.md) | The service cost of acquiring a four-tile convolution preview | title |
| P3 | case | [2026-12-16-conv-receiver-choice](../../statistics/2026-12-16-conv-receiver-choice/README.md) | Receiver-aware choice of a hardware convolution lowering | title |
| P3 | case | [2026-12-16-conv-receiver-energy](../../statistics/2026-12-16-conv-receiver-energy/README.md) | Receiving-error bounds for two hardware convolution paths | title |
| P3 | case | [2026-12-16-conv-receiver-schedule](../../statistics/2026-12-16-conv-receiver-schedule/README.md) | Receiver-specific precision choices in scheduled hardware convolution | title |
| P3 | case | [2026-12-16-conv-release-inversion-optima](../../statistics/2026-12-16-conv-release-inversion-optima/README.md) | Exact converter launch optima for release-inverted traces | title |
| P3 | case | [2026-12-16-conv-release-overhead-budgets](../../statistics/2026-12-16-conv-release-overhead-budgets/README.md) | Overhead budgets for convolution result-lifetime refinement | title |
| P3 | case | [2026-12-16-conv-relu-box-limit](../../statistics/2026-12-16-conv-relu-box-limit/README.md) | Continuous ReLU admission limits under prepared weight intervals | title |
| P3 | case | [2026-12-16-conv-relu-information](../../statistics/2026-12-16-conv-relu-information/README.md) | Which preactivation information changes a convolution decision? | title |
| P3 | case | [2026-12-16-conv-resource-price-regions](../../statistics/2026-12-16-conv-resource-price-regions/README.md) | Resource-price regions at fixed hardware convolution throughput | title |
| P3 | case | [2026-12-16-conv-result-release-granularity](../../statistics/2026-12-16-conv-result-release-granularity/README.md) | Result-memory release granularity in matched hardware convolution | title |
| P3 | case | [2026-12-16-conv-scope-of-observation](../../statistics/2026-12-16-conv-scope-of-observation/README.md) | Deadline scope for one paid observation across two convolution cohorts | title |
| P3 | case | [2026-12-16-conv-selective-refinement](../../statistics/2026-12-16-conv-selective-refinement/README.md) | Selective convolution observers with an optimistic screen | title |
| P3 | case | [2026-12-16-conv-shared-join](../../statistics/2026-12-16-conv-shared-join/README.md) | Shared filter coefficients and preactivation information at a vector join | title |
| P3 | case | [2026-12-16-conv-shared-link](../../statistics/2026-12-16-conv-shared-link/README.md) | Shared-link service projection for convolution paths | title |
| P3 | case | [2026-12-16-conv-shared-source-decisions](../../statistics/2026-12-16-conv-shared-source-decisions/README.md) | Source-consistent precision decisions in packed im2col | title |
| P3 | case | [2026-12-16-conv-shared-spatial-residual](../../statistics/2026-12-16-conv-shared-spatial-residual/README.md) | Shared spatial residuals after rounding in convolution lowerings | title |
| P3 | case | [2026-12-16-conv-subset-schedule](../../statistics/2026-12-16-conv-subset-schedule/README.md) | Non-prefix precision masks under the same receiving budget | title |
| P3 | case | [2026-12-16-conv-supported-release-service](../../statistics/2026-12-16-conv-supported-release-service/README.md) | Spatial output readiness through the Winograd inverse | title |
| P3 | case | [2026-12-16-conv-throughput-resource-optima](../../statistics/2026-12-16-conv-throughput-resource-optima/README.md) | Resource minima at fixed convolution throughput | title |
| P3 | foundation | [2026-12-16-conv-tile-overlap](../../statistics/2026-12-16-conv-tile-overlap/README.md) | Finite convolution tile overlap under shared service | title |
| P3 | case | [2026-12-16-conv-timed-format-service](../../statistics/2026-12-16-conv-timed-format-service/README.md) | Timed feeder conversion for matched convolution tiles | title |
| P3 | case | [2026-12-16-conv-timed-mask-search](../../statistics/2026-12-16-conv-timed-mask-search/README.md) | Timed precision-mask synthesis for convolution cohorts | title |
| P3 | case | [2026-12-16-conv-vector-join](../../statistics/2026-12-16-conv-vector-join/README.md) | Signed error composition through a convolution and vector join | title |
| P3 | foundation | [2026-12-16-conv-weight-contexts](../../statistics/2026-12-16-conv-weight-contexts/README.md) | Weight-context traffic in finite convolution scheduling | title |
| P3 | case | [2026-12-16-lowbit-convolution-vector-contract](../../statistics/2026-12-16-lowbit-convolution-vector-contract/README.md) | Low-bit convolution lowering and vector-stage error | title |
| P3 | case | [2026-12-16-winograd-overlap-cut](../../statistics/2026-12-16-winograd-overlap-cut/README.md) | Shared input overlap and Winograd reconstruction state | title |
| P3 | case | [2026-12-17-contrast-operand-lowering](../../statistics/2026-12-17-contrast-operand-lowering/README.md) | Matched operand lowerings for a linear convolution contrast | title |
| P3 | case | [2026-12-17-conv-causal-scale-ready](../../statistics/2026-12-17-conv-causal-scale-ready/README.md) | Causal convolution scales under banked source delivery | title |
| P3 | case | [2026-12-17-conv-prepared-port](../../statistics/2026-12-17-conv-prepared-port/README.md) | Prepared-plane traffic and wide-value lifetimes | title |
| P3 | case | [2026-12-17-conv-receiver-exponent-graph](../../statistics/2026-12-17-conv-receiver-exponent-graph/README.md) | Receiver-constrained exponents for hardware Winograd | title |
| P3 | case | [2026-12-17-conv-relative-sign-ranges](../../statistics/2026-12-17-conv-relative-sign-ranges/README.md) | Relative sign observations for matched convolution formats | title |
| P3 | case | [2026-12-17-conv-scale-window](../../statistics/2026-12-17-conv-scale-window/README.md) | Scale windows and inverse placement in hardware convolution | title |
| P3 | case | [2026-12-17-conv-trial-packing](../../statistics/2026-12-17-conv-trial-packing/README.md) | Per-plane validity and packed-output credits for two hardware lowerings | title |
| P3 | case | [2026-12-17-convolution-arithmetic-rank](../../statistics/2026-12-17-convolution-arithmetic-rank/README.md) | Arithmetic-domain limits for convolution lowerings | title |
| P3 | case | [2026-12-17-convolution-packet-exactness](../../statistics/2026-12-17-convolution-packet-exactness/README.md) | Exact shared-scale packets across convolution lowerings | title |
| P3 | case | [2026-12-17-convolution-shared-rhs](../../statistics/2026-12-17-convolution-shared-rhs/README.md) | Reusing prepared weights under grouped activation scales | title |
| P3 | application | [2026-12-17-ltx-fragment-transport](../../statistics/2026-12-17-ltx-fragment-transport/README.md) | Weight prefetch and vector overlap for encoded convolution | title |
| P3 | application | [2026-12-17-ltx-source-state](../../statistics/2026-12-17-ltx-source-state/README.md) | Shared retention of raw words and prepared convolution packets | title |
| P3 | application | [2026-12-17-wan-source-moments](../../statistics/2026-12-17-wan-source-moments/README.md) | What equal source moments preserve across two hardware convolution paths | title |
| P3 | application | [2026-12-17-wan-source-staging](../../statistics/2026-12-17-wan-source-staging/README.md) | Shared staging for active and prefetched convolution inputs | title |
| P3 | application | [2026-12-17-wan-source-transactions](../../statistics/2026-12-17-wan-source-transactions/README.md) | Cold packed source transactions for two convolution lowerings | title |
| P3 | application | [2026-12-18-ltx-return-cut](../../statistics/2026-12-18-ltx-return-cut/README.md) | Finite carrier placement in a banked LTX Winograd inverse | title |
| P3 | application | [2026-12-18-wan-joint-gram](../../statistics/2026-12-18-wan-joint-gram/README.md) | An energy-matched convolution cell can still need a wide fallback | title |
| P3 | application | [2026-12-18-wan-joint-temporal-cells](../../statistics/2026-12-18-wan-joint-temporal-cells/README.md) | One source with identical operand packets and incompatible convolution choices | title |
| P3 | application | [2026-12-18-wan-joint-temporal-moments](../../statistics/2026-12-18-wan-joint-temporal-moments/README.md) | Joint convolution messages, exact source moments and their release times | title |
| P4 | artifact | [2026-11-24-winograd](../../2026-11-24-winograd/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-30-winograd-integer-followup](../../2026-11-30-winograd-integer-followup/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-30-winograd-integer-input](../../2026-11-30-winograd-integer-input/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-f4-four-input-contrasts.csv](../../2026-12-01-f4-four-input-contrasts.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-f4-four-input-controls](../../statistics/2026-12-01-f4-four-input-controls/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-f4-four-input-controls.csv](../../2026-12-01-f4-four-input-controls.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-f4-four-input-inputs.csv](../../2026-12-01-f4-four-input-inputs.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-winograd-factor-contrasts.csv](../../2026-12-01-winograd-factor-contrasts.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-winograd-factor-controls](../../statistics/2026-12-01-winograd-factor-controls/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-winograd-factor-controls.csv](../../2026-12-01-winograd-factor-controls.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-winograd-factor-inputs.csv](../../2026-12-01-winograd-factor-inputs.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-winograd-scale-formats](../../statistics/2026-12-01-winograd-scale-formats/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-winograd-scale-formats-inputs.csv](../../2026-12-01-winograd-scale-formats-inputs.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-01-winograd-scale-formats.csv](../../2026-12-01-winograd-scale-formats.csv) | Data only. Follow the day catalogue for reports using these files. | files |
