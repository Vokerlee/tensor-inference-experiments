# Decoded cells and exact coordinate refinement on SANA operands

The [bounded hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49691728480) reuses the 96 audited SANA format cases with the same fixed power-of-two headers, codebooks and compatible weights. The code defines a closed rounding cell inside the containing header range. When two windows encode the same spatial source under different scales, the source must lie in the intersection of their cells. Using closed intervals conservatively includes midpoint ties. Winograd cells live in the input-transform basis. The receiver is the selected single-channel contribution to four convolution outputs. The experiment keeps the other contributions fixed in its ReLU comparison.

## Overlap and receiver intervals

| Format | Duplicated positions | Positions with different scales | Intersections that narrowed the finest cell | Fragments affected |
|---|---:|---:|---:|---:|
| INT4 | 564 | 12 | 1 | 1 |
| E2M1 | 564 | 44 | 23 | 6 |

Every observed contraction had width one half of the finest cell. The analytical E2M1 one-third case was absent in this archive. There were 47 nonzero fragments per format after excluding one zero-norm pair. No unrefined path met the linear absolute-component tolerance `beta = 1/16` times the tile and filter L2 norms, with or without the interval intersection, and the pooled linear guards also admitted zero. Propagating the exact output intervals through ReLU admitted 17–18 fragments per path and format with the minimax center. The original decoded candidate admitted 17–18. In each path/format group, 16 or 17 admissions had all four ReLU outputs provably zero. This last result is conditional on the fixed other contributions, without assuming the ReLU mask in advance.

## Where the original coordinate must still be available

Exact retention of a selected coordinate collapses one uncertainty interval to a point. The box radius is the maximum across the four output rows of the weighted sum of unpinned interval radii. The exhaustive minimum is for that componentwise objective, not for L2 amplification over an ellipsoid. The table totals exact coordinates retained across the same 47 fragments at `beta = 1/16`; the sums cannot be interpreted as physical vector or cycle counts.

| Format | Preparation | Weights only | Weights and early headers | Late cell widths | Late exhaustive optimum |
|---|---|---:|---:|---:|---:|
| INT4 | Shared source | 604 | 537 | 537 | 517 |
| INT4 | Window local | 606 | 548 | 548 | 528 |
| INT4 | Winograd post-transform | 525 | 467 | 467 | 446 |
| E2M1 | Shared source | 562 | 478 | 475 | 458 |
| E2M1 | Window local | 561 | 487 | 479 | 463 |
| E2M1 | Winograd post-transform | 494 | 399 | 397 | 376 |

Weights plus headers compute an order before observing the final codes, once the scales have been calculated. Its retained-coordinate total is 3.8–6.2% above the late exhaustive optimum in these groups. The exact widths give no additional improvement over that header order for INT4 and change few E2M1 fragments. The minimax center and exact repairs are mathematical reconstructions. A real implementation must acquire the selected coordinates before discarding them or price a residual or reread. The pooled raw-output screen can use one shared maximum and four precomputed coefficients, or four quadrant maxima and 16 coefficients. Forming these maxima costs 15 or 12 comparisons, respectively, after source-position interval association. It does not remove that association cost or the original matrix work.

The audit verifies all 288 path records and recomputes 36 exhaustively optimal subset curves by independent enumeration. It rejects four corruption controls. The complete [index](index.json) contains all four tolerance levels, the guard results and original artifact identities. This remains a single-channel perturbation study with no whole-network inference, native repair arithmetic, throughput or energy measurement.
