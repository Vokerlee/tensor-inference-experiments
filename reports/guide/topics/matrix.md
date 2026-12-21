# Matrix execution, accumulation and reduction order

[Key and first reads](../README.md) · [Cross-references by day](../../catalogue/README.md)

**Finding.** A product baseline isolates the kernel. Segmented arithmetic adds planning work even where the sampled predictions survive. Charge preparation before comparing execution.

**Limit.** The measurements concern particular CUDA implementations. Accelerator timing requires a separate schedule.

**Evidence.** [gemm baseline](../../2026-11-15-gemm-baseline.md) · [primitive accumulation](../../2026-11-23-primitive-accumulation.md)

Read P1 first. Historical descriptions marked title, comparison or limits use report headings. Check the linked study before drawing conclusions.

| Read | Role | Report | Finding or title | Basis |
|---|---|---|---|---|
| P1 | case | [2026-11-15-gemm-baseline.md](../../2026-11-15-gemm-baseline.md) | BF16 GEMM on one RTX 4070 against torch.mm. Operator timing only. | reviewed |
| P2 | case | [2026-11-23-primitive-accumulation.md](../../2026-11-23-primitive-accumulation.md) | Source quantization and primitive-local accumulation — 2026-11-23 | limits |
| P2 | case | [2026-12-07-early-partial-header.md](../../2026-12-07-early-partial-header.md) | Early state exponents preserve the sampled actual-max FP16 outputs | limits |
| P2 | application | [2026-12-20-ltx-skip-prefix-interval](../../statistics/2026-12-20-ltx-skip-prefix-interval/README.md) | Does an already available GEMM prefix certify a narrower LTX skip? | comparison |
| P2 | case | [2026-12-20-pooled-accumulator-tail](../../statistics/2026-12-20-pooled-accumulator-tail/README.md) | RAW accumulator tail overlap under two replay orders | comparison |
| P2 | application | [2026-12-20-sana-early-projection-omission](../../statistics/2026-12-20-sana-early-projection-omission/README.md) | Early modulation and whole-panel projection omission in SANA | comparison |
| P2 | application | [2026-12-20-sana-projection-bias](../../statistics/2026-12-20-sana-projection-bias/README.md) | A dynamic attention center as output projection bias | comparison |
| P3 | case | [2026-11-23-accumulation-headroom.md](../../2026-11-23-accumulation-headroom.md) | Common-exponent accumulation headroom — 2026-11-23 | title |
| P3 | application | [2026-12-02-ltx-complete-request-work](../../statistics/2026-12-02-ltx-complete-request-work/README.md) | Complete LTX request work and matrix interfaces | title |
| P3 | application | [2026-12-02-sana-discovery-sfc4-hermitian46-regions](../../statistics/2026-12-02-sana-discovery-sfc4-hermitian46-regions/README.md) | SANA discovery: Hermitian46-product SFC control | title |
| P3 | application | [2026-12-02-sana-followup-sfc4-hermitian46-regions](../../statistics/2026-12-02-sana-followup-sfc4-hermitian46-regions/README.md) | SANA followup: Hermitian46-product SFC control | title |
| P3 | case | [2026-12-04-accumulator-metadata-locality.md](../../2026-12-04-accumulator-metadata-locality.md) | Metadata locality determines whether exact feedback packing pays | title |
| P3 | case | [2026-12-04-exact-accumulator-feedback.md](../../2026-12-04-exact-accumulator-feedback.md) | Exact FP32 feedback storage with fixed-address slabs | title |
| P3 | case | [2026-12-04-full-row-accumulator](../../statistics/2026-12-04-full-row-accumulator/README.md) | Full real-row receiver state and stronger FP16/BF16 controls | title |
| P3 | case | [2026-12-04-full-row-accumulator.md](../../2026-12-04-full-row-accumulator.md) | Full real-row state coverage changes the practical comparison | title |
| P3 | case | [2026-12-04-pooled-accumulator](../../statistics/2026-12-04-pooled-accumulator/README.md) | Bounded exception-tier accumulator replay | title |
| P3 | case | [2026-12-04-projection-scale-error-alignment](../../statistics/2026-12-04-projection-scale-error-alignment/README.md) | Local projection error alignment — 4 December 2026 | title |
| P3 | case | [2026-12-04-quad-accumulator](../../statistics/2026-12-04-quad-accumulator/README.md) | Exact recurrent accumulator slabs | title |
| P3 | case | [2026-12-05-producer-clip-scores.md](../../2026-12-05-producer-clip-scores.md) | Cheap live clipping scores give a small quality gain and extra matrix work | title |
| P3 | case | [2026-12-06-producer-column-stream](../../statistics/2026-12-06-producer-column-stream/README.md) | Exact producer columns and actual receiving products | title |
| P3 | case | [2026-12-06-producer-column-stream.md](../../2026-12-06-producer-column-stream.md) | Exact integer columns: fewer source transformations, more retained traffic | title |
| P3 | case | [2026-12-06-systolic-partial-activity.md](../../2026-12-06-systolic-partial-activity.md) | Sparse HIGH removes little live arithmetic but substantial conditional forwarding | title |
| P3 | case | [2026-12-07-early-partial-header](../../statistics/2026-12-07-early-partial-header/README.md) | Conservative state headers before the new receiving product | title |
| P3 | application | [2026-12-07-ltx-d4d-step-quality](../../statistics/2026-12-07-ltx-d4d-step-quality/README.md) | Fixed mean–delta projection controls on a complete native LTX step | title |
| P3 | case | [2026-12-08-multi-panel-columns](../../statistics/2026-12-08-multi-panel-columns/README.md) | Multiple N panels sharing a prepared F2 column | title |
| P3 | case | [2026-12-08-multi-panel-columns.md](../../2026-12-08-multi-panel-columns.md) | Sharing transformed columns trades frontend work for result residency | title |
| P3 | case | [2026-12-08-ordered-column-state](../../statistics/2026-12-08-ordered-column-state/README.md) | Ordered column state and complete numerical evidence | title |
| P3 | case | [2026-12-08-ordered-column-state.md](../../2026-12-08-ordered-column-state.md) | Ordered column retention without changing numerical results | title |
| P3 | case | [2026-12-08-partial-product-probes](../../statistics/2026-12-08-partial-product-probes/README.md) | Partial-product probe screens | title |
| P3 | case | [2026-12-08-partial-product-probes.md](../../2026-12-08-partial-product-probes.md) | Sampled low-bit error: opportunity and an unreliable selector | title |
| P3 | foundation | [2026-12-08-rowwise-column-state](../../statistics/2026-12-08-rowwise-column-state/README.md) | Single-row inverse state and finite service evidence | title |
| P3 | foundation | [2026-12-08-rowwise-column-state.md](../../2026-12-08-rowwise-column-state.md) | Single-row inverse workspace and finite postprocessing service | title |
| P3 | application | [2026-12-08-sana-decoded-quality.md](../../2026-12-08-sana-decoded-quality.md) | SANA projection controls through the native image decoder | title |
| P3 | case | [2026-12-09-control-first-projection](../../statistics/2026-12-09-control-first-projection/README.md) | Control-preserving projection pilot evidence | title |
| P3 | case | [2026-12-09-control-first-projection.md](../../2026-12-09-control-first-projection.md) | Control-preserving projection: nonlinear error and fallback gate | title |
| P3 | case | [2026-12-09-prefix-tie-mask.md](../../2026-12-09-prefix-tie-mask.md) | Exact tie-mask ordered accumulation: correct, but slower than native controls | title |
| P3 | case | [2026-12-09-single-mix-filters.md](../../2026-12-09-single-mix-filters.md) | One mixed source in a five-product filter: a small additional opportunity | title |
| P3 | case | [2026-12-11-column-query-screen](../../statistics/2026-12-11-column-query-screen/README.md) | Complete common-panel query evidence | title |
| P3 | case | [2026-12-11-column-query-screen.md](../../2026-12-11-column-query-screen.md) | Common output-panel queries: lower revisit cost, insufficient global caps | title |
| P3 | case | [2026-12-12-prepared-output-projection](../../statistics/2026-12-12-prepared-output-projection/README.md) | Fixed output-direction projection headroom | title |
| P3 | case | [2026-12-12-prepared-output-projection.md](../../2026-12-12-prepared-output-projection.md) | A fixed receiving-output direction has modest ideal correction headroom | title |
| P3 | case | [2026-12-12-projection-rank-budget](../../statistics/2026-12-12-projection-rank-budget/README.md) | Complete reconstruction-information rank budgets | title |
| P3 | foundation | [2026-12-12-projection-rank-budget.md](../../2026-12-12-projection-rank-budget.md) | Reconstruction information needs a strong error-bound control | title |
| P3 | case | [2026-12-12-useful-product-geometry](../../statistics/2026-12-12-useful-product-geometry/README.md) | Useful-product source-key geometry evidence | title |
| P3 | foundation | [2026-12-12-useful-product-geometry.md](../../2026-12-12-useful-product-geometry.md) | A past ordinary-product key reduces source residuals but adds no bound admissions | title |
| P3 | case | [2026-12-12-useful-product-output](../../statistics/2026-12-12-useful-product-output/README.md) | Complete-output correction diagnostics | title |
| P3 | case | [2026-12-12-useful-product-output.md](../../2026-12-12-useful-product-output.md) | Source-fit correction has small output gains and a strong raw-baseline failure | title |
| P3 | case | [2026-12-15-partial-gram-forward-contrast.md](../../2026-12-15-partial-gram-forward-contrast.md) | Complete forward receivers: partial Gram contrast discrimination | title |
| P3 | case | [2026-12-16-gemm-projection-tolerance-sweep](../../statistics/2026-12-16-gemm-projection-tolerance-sweep/README.md) | Projection tolerance sweep with a fixed RMS contract | title |
| P3 | case | [2026-12-16-learned-gemm-scan-order](../../statistics/2026-12-16-learned-gemm-scan-order/README.md) | Raw-port ordering changes the cost of early GEMM encoding | title |
| P3 | case | [2026-12-16-partial-rhs-recourse](../../statistics/2026-12-16-partial-rhs-recourse/README.md) | Partial weight residency before learned GEMM dispatch | title |
| P3 | application | [2026-12-17-coordinate-repair-transfer](../../statistics/2026-12-17-coordinate-repair-transfer/README.md) | Transfer to fixed-W8 GEMM and Wan temporal contrasts | title |
| P3 | case | [2026-12-17-dyadic-reduction-exactness](../../statistics/2026-12-17-dyadic-reduction-exactness/README.md) | Exact precision requirements of reassociated dyadic reductions | title |
| P3 | foundation | [2026-12-17-dyadic-reduction-partition](../../statistics/2026-12-17-dyadic-reduction-partition/README.md) | Exact return partitions with finite source lifetimes | title |
| P3 | application | [2026-12-17-learned-wan-rhs-scales](../../statistics/2026-12-17-learned-wan-rhs-scales/README.md) | Joint scale recoding on learned Wan weight panels | title |
| P3 | application | [2026-12-17-ltx-fast-matrix](../../statistics/2026-12-17-ltx-fast-matrix/README.md) | Implicit im2col and Winograd with faster matrix service | title |
| P3 | application | [2026-12-17-ltx-lhs-fifo](../../statistics/2026-12-17-ltx-lhs-fifo/README.md) | Finite operand-link credit under faster matrix service | title |
| P3 | application | [2026-12-17-ltx-partial-tile](../../statistics/2026-12-17-ltx-partial-tile/README.md) | Partial learned LTX receivers with cold or resident RHS weights | title |
| P3 | case | [2026-12-17-ordered-reduction-tree](../../statistics/2026-12-17-ordered-reduction-tree/README.md) | Exact ordered trees for signed matrix partials | title |
| P3 | case | [2026-12-17-reduction-contract](../../statistics/2026-12-17-reduction-contract/README.md) | Exact normalization descriptors under deferred reduction orders | title |
| P3 | application | [2026-12-18-grn-joint-projection-state](../../statistics/2026-12-18-grn-joint-projection-state/README.md) | Retained projection state at the ConvNeXt GRN join | title |
| P3 | application | [2026-12-18-grn-selective-envelope](../../statistics/2026-12-18-grn-selective-envelope/README.md) | Selective projection envelope at the GRN barrier | title |
| P3 | case | [2026-12-18-layernorm-early-projection](../../statistics/2026-12-18-layernorm-early-projection/README.md) | Early LayerNorm projection with a late mean correction | title |
| P3 | application | [2026-12-18-wan-segmented-accumulation](../../statistics/2026-12-18-wan-segmented-accumulation/README.md) | Local accumulation of scaled partials on learned Wan weight panels | title |
| P4 | artifact | [2026-11-15-gemm-eager.json](../../2026-11-15-gemm-eager.json) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-15-gemm-graph.json](../../2026-11-15-gemm-graph.json) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-23-accumulation-headroom.csv](../../2026-11-23-accumulation-headroom.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-23-accumulation-provenance.json](../../2026-11-23-accumulation-provenance.json) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-23-primitive-accumulation.csv](../../2026-11-23-primitive-accumulation.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-23-primitive-accumulation.geometry.csv](../../2026-11-23-primitive-accumulation.geometry.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-23-primitive-accumulation.layers.csv](../../2026-11-23-primitive-accumulation.layers.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-23-primitive-accumulation.provenance.json](../../2026-11-23-primitive-accumulation.provenance.json) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-11-24-accumulation-cost-thresholds.csv](../../2026-11-24-accumulation-cost-thresholds.csv) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-06-systolic-partial-activity](../../statistics/2026-12-06-systolic-partial-activity/) | Data only. Follow the day catalogue for reports using these files. | files |
| P4 | artifact | [2026-12-15-partial-gram-forward-contrast](../../statistics/2026-12-15-partial-gram-forward-contrast/) | Data only. Follow the day catalogue for reports using these files. | files |
