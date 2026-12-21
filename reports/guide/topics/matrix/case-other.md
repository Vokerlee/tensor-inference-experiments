# Matrix · case · additional studies

[Matrix execution, accumulation and reduction order](../matrix.md) · [Reading order](../../README.md#reading-order) · [Day links](../../../catalogue/README.md)

| Read | Role | Report | Finding or title | Basis |
|---|---|---|---|---|
| P1 | case | [2026-11-15-gemm-baseline.md](../../../2026-11-15-gemm-baseline.md) | BF16 GEMM on one RTX 4070 against torch.mm. Operator timing only. | reviewed |
| P3 | case | [2026-12-04-projection-scale-error-alignment](../../../statistics/2026-12-04-projection-scale-error-alignment/README.md) | Local projection error alignment — 4 December 2026 | title |
| P3 | case | [2026-12-05-producer-clip-scores.md](../../../2026-12-05-producer-clip-scores.md) | Cheap live clipping scores give a small quality gain and extra matrix work | title |
| P3 | case | [2026-12-06-producer-column-stream](../../../statistics/2026-12-06-producer-column-stream/README.md) | Exact producer columns and actual receiving products | title |
| P3 | case | [2026-12-08-multi-panel-columns](../../../statistics/2026-12-08-multi-panel-columns/README.md) | Multiple N panels sharing a prepared F2 column | title |
| P3 | case | [2026-12-08-multi-panel-columns.md](../../../2026-12-08-multi-panel-columns.md) | Sharing transformed columns trades frontend work for result residency | title |
| P3 | case | [2026-12-08-ordered-column-state](../../../statistics/2026-12-08-ordered-column-state/README.md) | Ordered column state and complete numerical evidence | title |
| P3 | case | [2026-12-08-ordered-column-state.md](../../../2026-12-08-ordered-column-state.md) | Ordered column retention without changing numerical results | title |
| P3 | case | [2026-12-09-control-first-projection](../../../statistics/2026-12-09-control-first-projection/README.md) | Control-preserving projection pilot evidence | title |
| P3 | case | [2026-12-09-control-first-projection.md](../../../2026-12-09-control-first-projection.md) | Control-preserving projection: nonlinear error and fallback gate | title |
| P3 | case | [2026-12-09-single-mix-filters.md](../../../2026-12-09-single-mix-filters.md) | One mixed source in a five-product filter: a small additional opportunity | title |
| P3 | case | [2026-12-11-column-query-screen](../../../statistics/2026-12-11-column-query-screen/README.md) | Complete common-panel query evidence | title |
| P3 | case | [2026-12-11-column-query-screen.md](../../../2026-12-11-column-query-screen.md) | Common output-panel queries: lower revisit cost, insufficient global caps | title |
| P3 | case | [2026-12-12-prepared-output-projection](../../../statistics/2026-12-12-prepared-output-projection/README.md) | Fixed output-direction projection headroom | title |
| P3 | case | [2026-12-12-prepared-output-projection.md](../../../2026-12-12-prepared-output-projection.md) | A fixed receiving-output direction has modest ideal correction headroom | title |
| P3 | case | [2026-12-12-projection-rank-budget](../../../statistics/2026-12-12-projection-rank-budget/README.md) | Complete reconstruction-information rank budgets | title |
| P3 | case | [2026-12-12-useful-product-geometry](../../../statistics/2026-12-12-useful-product-geometry/README.md) | Useful-product source-key geometry evidence | title |
| P3 | case | [2026-12-12-useful-product-output](../../../statistics/2026-12-12-useful-product-output/README.md) | Complete-output correction diagnostics | title |
| P3 | case | [2026-12-12-useful-product-output.md](../../../2026-12-12-useful-product-output.md) | Source-fit correction has small output gains and a strong raw-baseline failure | title |
| P3 | case | [2026-12-16-gemm-projection-tolerance-sweep](../../../statistics/2026-12-16-gemm-projection-tolerance-sweep/README.md) | Projection tolerance sweep with a fixed RMS contract | title |
| P3 | case | [2026-12-16-learned-gemm-scan-order](../../../statistics/2026-12-16-learned-gemm-scan-order/README.md) | Raw-port ordering changes the cost of early GEMM encoding | title |
| P3 | case | [2026-12-18-layernorm-early-projection](../../../statistics/2026-12-18-layernorm-early-projection/README.md) | Early LayerNorm projection with a late mean correction | title |
