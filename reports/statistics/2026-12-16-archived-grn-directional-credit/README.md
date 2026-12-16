# Directional error credit with quantized observer coefficients

This experiment reuses the 36 activation positions from three archived
ConvNeXt V2 GRN/FC2 calls. Only the first 256 channels are candidates for
narrowing. A prepared output frame gives a verified diagonal bound on
the Gram matrix of the residual projections and a separate bound on the
frame's squared minimum singular value. The dynamic observer measures
the squared residual norm and some prepared projections of that residual.
Projection rows are evaluated either with exact coefficients or with
signed 16-bit codes and a power-of-two step. The latter bound includes
the coefficient encoding error.

A separate ideal top-eigenvector control uses certified lower spectral
bounds and the exact receiving error to bound what that ideal observer
could admit. This is an optimistic screening control for that query
family. It does not give a feasible policy or exclude other observation
maps or residual constraints.

## Saved issues with a single reference output coordinate

| Relative tolerance | 0 directions | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 96 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1/32 | 12 | 17 | 19 | 19 | 21 | 22 | 26 | 32 | 34 |
| 1/64 | 1 | 7 | 9 | 10 | 13 | 15 | 19 | 21 | 25 |
| 1/96 | 0 | 1 | 2 | 5 | 6 | 8 | 12 | 19 | 19 |
| 1/128 | 0 | 0 | 1 | 2 | 2 | 5 | 7 | 12 | 19 |
| 1/192 | 0 | 0 | 0 | 0 | 0 | 1 | 3 | 6 | 9 |
| 1/256 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 3 | 6 |
| 1/384 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |

The table gives the exact-coefficient and 16-bit-coefficient results,
which agree across all tested ranks, tolerances and both reference
scale controls. The 108-issue wide baseline, one-issue saving per
selected row and the error contract are analytical. Rank zero improves
on the preceding scalar bound because the new static frame supplies a
tighter spectral upper bound without extra dynamic projections. At
1/64, providing the exact scale yields 8, 11 and 14 savings for one,
two and four directions. The ideal rank control cannot exceed the
observed rank-1 to rank-4 results under either scale at that tolerance.
At 1/128 with one reference coordinate the ideal control also bounds
rank one to zero, rank two to one and rank four to two savings.

Each direction reads 256 residuals and contributes 256 scalar
multiplications per observed activation row, with additions and scale
operations separate. The one-coordinate reference path needs 384 more
multiplications per row, and residual energy needs 256 squares. At
1/64, moving from zero to one direction across all 36 rows adds 9,216
scalar multiplications for six additional saved issues. A dense
high-rank observer can approach the work of the reference projection.
The operation count alone does not price timing, energy, residency
or hardware overlap.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49768904481)
rebuilds each frame bound from the actual prepared projection rows and
checks 36 activation rows and 3,402 cohort choice tables. The frozen
[evidence](index.json) contains the realized frames and verified curves.
