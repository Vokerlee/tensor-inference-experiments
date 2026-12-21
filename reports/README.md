# Experiment reports

[Browse by topic and priority](guide/README.md) · [Follow a scientific question](comparisons.md) ·
[Catalogue by date and incoming or outgoing links](catalogue/README.md) ·
[Limitations and negative results](limitations-and-negative-results.md)

## Adding a report

Give each study a dated report or a dated directory with its own README
under `statistics/`. Link to the exact earlier report and identify what you
reuse, what changes and which control stays fixed. If the study starts a
new comparison, state its baseline. Separate runs on the same capture
from independent tests. Record the question, inputs, tolerances, resource
model, replay command, artifacts, outcome, scope and conditions for revisiting a failure.
Update [the comparison guide](comparisons.md) if a result changes the answer
to a question or introduces an independent line of evidence. Record a negative
result with its scope in the report and link material reversals in the register.
Keep the report and its evidence reachable when a claim changes.

Add [one topic row per catalogue entry](guide/README.md#adding-a-record).
Stage the new records and their index rows first. Run `python3 scripts/report_catalogue.py` from
the repository root and include the changed pages in the same commit.
`python3 scripts/report_catalogue.py --check` verifies the generated pages
and checks relative links to dated records against the Git index. Use a
`YYYY-MM-DD-name` prefix for each statistics archive.
Only explicit relative Markdown links between dated records contribute
to the link columns. Explain the scientific relationship in the report.

## Earlier report summaries

- [FP8 squared-budget triage](2026-12-14-fp8-squared-budget-triage.md):
  complete finite-codebook errors, explicit refinement and source-work ledgers,
  native-size padded boundaries and independently rejected corruptions.

- [Unknown-state fixed-grid cost profiles](2026-12-14-fixed-grid-history-profiles.md):
  exact accumulated-cost functions, bounded tail-state groups, independent
  initial-state enumeration and explicit acquisition/feedback boundaries.

- [Scale-state controls and output restoration](2026-12-14-scale-transition-control.md):
  complete interval-policy corpora, independently checked native words,
  fixed-RHS controls and a negative result on composing local guarantees.

- [Finite BF16/FP8 receiving-error dominance](2026-12-14-nested-precision-dominance.md):
  complete rounding-pair profiles, an exact criterion boundary, a pairwise
  composition counterexample and an independently checked native witness.

- [Source counts and native BF16/FP8 work](2026-12-14-native-cohort-work.md):
  complete source cubes, independently checked native arithmetic, canonical
  convolution aliases and explicit limits of matching-based guarantees.

- [Positive response bases and native certificates](statistics/2026-12-13-positive-response/README.md):
  positive factorization, complete finite arithmetic, signed-repair counter,
  occupied-class dictionary control and explicit service/state costs.

- [Retained state for future rescaling](2026-12-13-future-rescale.md):
  attaining byte and twelve-bit carriers, complete BF16/native continuation
  evidence, repeated-state updates and explicit physical-interface limits.

- [Compile the requested native-output certificate](2026-12-13-compiled-observer.md):
  exact predicate cuts, a rounded FP32 source observer, metadata validity and
  complete preparation, duplicate and strong-cache fallback accounting.

- [Prepared probability observations and native output reuse](2026-12-13-prepared-probability.md):
  pre-QK source envelopes, exact/bucketed rounding responses, normalizer-dependent
  BF16 output certificates and a stronger exact incremental-cache reference.

- [Native matrix-source and packing tolerance controls](2026-12-13-directed-packing.md):
  actual reduction/cast provenance, codec-specific ranking reversal, stronger
  zero-point control and source-alias certification of a uniform ordering.

- [Native packing and feeder comparison compilation](2026-12-13-packing-comparison.md):
  exact BF16 reconstruction, padded record bytes, aliased source identities
  and independently checked comparative-score bounds.

- [Tight absmax interval envelopes](2026-12-13-tight-absmax-envelope.md):
  exact real-box candidate reduction, independent full vertex replay and
  finite rounding/composition controls for a non-dyadic baseline.

- [Generic and protected residual controls](2026-12-12-protected-residual-screen.md):
  restored classical baseline, asymmetric adjoint costs, both preparation
  orientations, sealed-bank scenarios and complete independent replay.

- [Geometry-priced admission](2026-12-11-geometry-priced-admission.md):
  fixed-count variance-sensitive tests, complete-candidate fallback, paid narrow
  source Grams and the failure of separate source/weight operator bounds.

- [Remaining-operator profiles](2026-12-11-remaining-operator-profiles.md):
  exact static Gram metadata, monotone complete-error bounds, causal stopping,
  independent integer replay and the unfavorable profitable-query result.

- [Common output-panel queries](2026-12-11-column-query-screen.md):
  intrinsic receiving outputs, shared-set constraints, full reduction padding,
  complete subset controls and the gap between oracle and available information.

- [Cached paired row queries](2026-12-11-useful-row-queries.md):
  monotone residual-completion certificates, exact metadata versus unpaid
  oracles, reused work, programming scenarios and the negative bound result.

- [Paid pilot acquisition](2026-12-11-paid-pilot-observation.md):
  complete fixed-gate event restriction, reusable pilot work, acquisition failures,
  source/PE traffic, capacity witnesses and paid scheduling sensitivities.

- [Direct exact residual observations](2026-12-11-exact-residual-observation.md):
  exact nearest-grid differences, independent integer format checks, native
  output words, cheap step bounds, routed fallback and paid full-bank ownership.

- [Finite paired arithmetic and weight-bounded layouts](2026-12-11-paired-probe-native.md):
  exact preparation/candidate partials, explicit ordered FP32 observations,
  rational allowances, tighter layouts and retained unfavorable gate controls.

- [Actual paired observations and invocation-owned preparation](2026-12-11-paired-probe-sampling.md):
  shared/independent probes, cohort/whole-call risk allocation, original M1024
  scope, extra input streams, SRAM exclusions and complete independent replay.

- [preserve receiver error-bound opportunity screen](2026-12-10-receiver-witness-headroom.md): Independent 20-panel replay diagnoses conservative global bounds; portable saved-statistics audit has a separate explicit scope.

- [preserve complete finite precision-decision evidence](2026-12-10-decision-information.md): Complete exact finite-domain replay separates observation limits and error-bound conservatism; all states and policies retained.

- [Paired rounding and native-vector reuse](2026-12-09-paired-rounding-reuse.md):
  scalar accuracy/agreement conflict, matched LTX sources, exact product-law
  ceilings and the distinction between whole-vector reuse and lane compression.

- [Control-preserving projection error gate](2026-12-09-control-first-projection.md):
  fixed-control nonlinear envelopes, native FP8 checks, complete constructed
  traces and an unfavorable normalization/fallback gate.

- [Progressive Winograd product reuse](2026-12-09-winograd-product-refinement.md):
  shared-weight reconstruction, quantization counterexample, complete frozen
  numerical replay and unfavorable paid fallback counts, including failed audits.

- [GLUMBConv storage and stronger RAW schedules](2026-12-09-glu-storage-residency.md):
  partial-cache controls, finite spatial fusion, complete sampled local error
  distributions and explicit unchanged-port/codec limits.
- [Current inverse-axis scale sharing](2026-12-08-axis-scale-sharing.md): both axes,
  native-product quality controls, unchanged matrix traffic and the prepared-bound
  counterexample to an additional activation-L1 observer.

- [Executed supported inverse](2026-12-08-supported-inverse.md): exact known-zero
  pruning, guarded shared-scale reuse, matched numerical/counter audits and
  shared-versus-independent postprocessing limits.

- [Complete cropped decoder scale sharing](2026-12-08-axis-decoder.md): live
  propagated-input decisions, all fixed-group controls, exact routing flips and
  a diagnostic showing that frozen routing does not remove final discrepancy.

- [Source-only isolated-coordinate grids](2026-12-08-three-plus-one-sources.md):
  three-plus-one grouping, static isolated-index controls and the weak measured
  increment from choosing the isolated index dynamically.

- [Executed isolated-coordinate inverses](2026-12-08-isolated-axis-inverse.md):
  six/seven-plane schedules, all support patterns, matched frozen products,
  complete cropped decoder quality and conditional copy/sign cost frontiers.

- [Packed integer inverse roles](2026-12-08-packed-inverse.md): exact matched
  complete-decoder outputs, fewer fixed array returns, duplicated valid MACs,
  and conditional operand/context/state traffic crossovers.

- [Finer prepared-weight scale control](2026-12-08-isolated-weight-grid.md):
  the earlier weight-only reconstruction screen, preceding the separately
  executed compatible receiver and output-quality evaluation below.

- [Executed compatible isolated-weight receiver](2026-12-08-isolated-weight-execution.md):
  all-mask arithmetic contracts, native operator quality, complete decoder
  accuracy/tail tradeoffs, exact packet replay and retained hardware costs.

- [Executed local pre-return aggregation](2026-12-08-pre-return-execution.md):
  unchanged ordinary products, exact complete-decoder outputs, fewer fixed
  returns, bounded semantic state and explicit port/whole-energy limits.

- [Raw/scale storage lifetime](2026-12-08-raw-scale-lifetime.md): exact native and
  complete decoder execution, six main planes, typed-cache access audits,
  explicit FIFO/VPU limits and unchanged support across two captured inputs.

- [BF16 convolution controls](2026-12-08-bf16-controls.md): common frozen/full
  decoder quality, distinct array/return/weight-program costs, honest retained
  state and sensitivity to weight-transform arithmetic.

- [Current INT8 classic/quadratic F4](2026-12-08-quadratic-f4.md): exact known
  identity, complete decoder quality, array-versus-weight/scale tradeoffs and
  the required coherent46-product comparison.

- [Coherent complex F4](2026-12-08-coherent46.md): complete source/weight guard
  factorial, independent real-product/observer/storage audit, and mixed results
  against quadratic49 and local F2.

- [Convolution retention and cache events](2026-12-08-convolution-residency.md):
  matched numerical contexts, explicit common-budget reservations, and separate
  backing-fetch versus PE-programming tradeoffs.

- [Narrow coordinate state](2026-12-08-coordinate-state.md): true FP16/BF16
  retention, explicit column inverse, complete decoder quality and codec
  placements that can improve or reverse selected memory-byte counts.

- [Conjugate-packed coordinate state](2026-12-08-packed-complex-state.md):
  real-only inverse, typed recurrent storage, complete current-input quality
  and initialization-inclusive placement costs against stronger controls.

- [Current-product service and zero updates](2026-12-08-coherent-service.md):
  finite prefix/queue ownership, complete vector-resource demands and a weak
  support-proven gate with5.90% whole-scope opportunity.

- [Typed convolution storage](2026-12-08-typed-convolution-storage.md): common
  argument/result budgets, distinct PE programming and cache fetches, complete
  independent capacity audits and frozen code/scale/output retile checks.

- [Ordered column state](2026-12-08-ordered-column-state.md): smaller live
  coordinate/inverse arrays with identical current outputs and source headers;
  matched cohort/programming gains and cache/port caveats remain explicit.

- [Single-row inverse and service](2026-12-08-rowwise-column-state.md): bounded
  row loads, unchanged complete outputs, larger conditional cohorts and finite
  register/port witnesses that price postprocessing explicitly.

- [Executed joint-budget cohorts](2026-12-08-joint-cohort-execution.md): complete current decoder forwards for global, whole-column and single-row inverse layouts, matched queue/register budgets, exact canonical activation rows and finite service at admitted cohorts.

- [First-write coordinate control](2026-12-08-first-write-control.md):144 frozen typed-state word checks and three current-header service witnesses, paying zero normalization, control ownership and predicates; a narrower dedicated zero unit can worsen the update schedule.

- [Equal-code complex reconstruction](2026-12-08-coherent-equality.md): exact current decoder outputs with2.69% fewer array vectors; the fixed difference control matches the savings without the detector and lowers pixel error in this run.

- [Live affine source ranges](2026-12-08-coherent-affine-ranges.md): joint/midpoint/mean
  controls, an explicitly exhaustive arbitrary-scale oracle and a negative
  optimistic one-bit screen; source error improvement without a traffic claim.

- [Packed complex products and common budgets](2026-12-08-packed-complex-products.md):
  exact native two-dot control, complete source-derived inventories, increased
  valid arithmetic and a conditional energy boundary without a new full-forward claim.

- [Executed packed-component receiver](2026-12-08-packed-components-receiver.md):
  exclusive weight banks and one shared source preserve all current decoder words
  while reducing fixed issues by 9.62%; increased valid work and useful requested
  weight payload remain explicit. Finite service and energy are separate gates.

- [Finite packed-component service](2026-12-08-packed-component-service.md):
  complete current-header coverage, mixed signed fallbacks, independent trace
  validation and 2.58–3.61% fewer strict update/inverse service opportunities;
  physical ports, full inference speed and energy remain unmeasured.

- [Uniform activation precision headroom](2026-12-08-activation-precision-headroom.md):
  48 fixed-weight/operator cases reject a free uniform A6/A4 reduction on twelve
  saved geometries; marginal A8 guard improvements do not establish that headroom.

- [Fixed-grid correction and escape costs](2026-12-08-source-correction-and-escape.md):
  source-only gates retain rare favorable rows, weight-row costs and weak aligned
  storage results rather than inferring a hardware benefit from sparse counts.

- [Complete current activation precision curve](2026-12-08-current-activation-precision-curve.md):
  fixed prepared weights and 24 current convolution paths give pixel-PSNR
  reference points for A8/A6/A4; task acceptance and hardware savings remain separate.

- [Sampled partial-product errors](2026-12-08-partial-product-probes.md): shared-source A4/A6 opportunity, correction costs and failed causal probe controls.

- [Rounding versus lossless bus inversion](2026-12-08-switching-aware-rounding.md): complete source-error/encoded-transition/decoded-transition tradeoffs and conditional component-energy limits.

- [Exact integer-code deltas](2026-12-08-exact-code-deltas.md): sample-order limits, true local neighbors and a packet-saving increment beyond signed-repeat reuse; no extra matrix-call saving or hardware energy claim.

- [Contiguous LTX code differences](2026-12-08-ltx-code-deltas.md): complete token episodes, stronger group-width/mask compression, minimal mode repricing and source-versus-output reconstruction costs.

- [Finite LTX delta decoding](2026-12-08-ltx-delta-service.md): bounded cohort buffers, shared/separate decoding, all favorable/unfavorable service ratios and the separate cost of result reuse.

- [Exact Wan P6 cache-code differences](2026-12-08-wan-cache-code-deltas.md): true neighbors, all available sampled layers, stronger raw compression and the limits of geometry-weighted extrapolation.

- [Predictive cache pairs and integer error guard](2026-12-08-wan-predictive-cache.md): matched-rate source curves, exact bounded observer checks and the unfavorable strict-P6 storage result.

- [Nearest-tie operand holds](2026-12-08-ltx-tie-holds.md): last-nonzero controls, an exact future-choice bound and a small increment after ordinary gating/repetition.

- [Deadband hold curves](2026-12-08-ltx-hysteresis.md): current-source error/work tradeoffs and stronger ordinary 2–8-bit allocation controls; event counts remain distinct from energy and quality.

- [Exact prefix retention before result return](2026-12-08-ltx-deferred-return.md): original-order preservation, ordinary/compact FP32 controls and finite FIFO/header service, including verified two-byte static-shape tags; return placement explains the large traffic difference.
- [Multiple panels sharing transformed columns](2026-12-08-multi-panel-columns.md): stronger standard blocking control with paid per-panel result state; fewer transforms trade against spatial cohorts and weight programming.
- [Paid panel reuse across source representations](2026-12-08-panel-representations.md): raw coordinate/column caches, producer copy/direct-fill controls and materialized INT8 with explicit logical code-buffer reads; complete signed action tradeoffs.
- [Bounded short-filter catalogue](2026-12-09-bounded-filter-catalogue.md): exact
  restricted search, complete paired replay and additional source/output costs.
- [Lane-composed filtering](2026-12-09-lane-composed-filters.md): shared output
  decoders permit lane-varying exact schemes, but explicit weight rebuilding
  overwhelms the small saved-source opportunity in the tested implementation.
- [Quantized-reference prefix checks](2026-12-09-quantized-reference-prefixes.md):
  fixed-family sign projections preserve the declared code/scale contract on
  constructed cases, but paid verification exceeds the saved reference work.

- [Finite paired rounding and codec costs](2026-12-10-coupled-codec.md): exact
  finite-marginal budgets and complete old-source replay; the RNE-guarded
  aligned-byte increment remains below 0.054% before controller costs.

- [Same products through dense and sparse instructions](2026-12-10-sparse-embedding-semantics.md):
  native zero-expansion and row-dependent sparse comparisons, with all 667776
  output words independently replayed using the existing finite arithmetic model.

- [Spectral truncation and the valid convolution region](2026-12-10-spectral-crop-contracts.md):
  exact crop/receiving-weight counterexamples and all 8192 guard decisions;
  the corrected guard admits no inexact case on the constructed grid.

- [Nested accumulation claims](2026-12-14-nested-group-claims.md): fixed normal-BF16
  sources, all 3,584 guarded readouts independently replayed, and an equally
  batched identification control with no nonconstant call-count advantage.

- [Restricted receiving contexts](2026-12-14-receiver-contexts.md): complete
  common FP8 actions and valid emissions across 1,344 finite contexts, with
  independent native rounding, forbidden-context controls and exact-source codecs.
