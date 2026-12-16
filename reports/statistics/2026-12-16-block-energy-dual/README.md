# Spectral error certificates from physical block energies

This experiment holds the eight INT8 coordinate probes and reference
lower bound fixed from the [prior receiver test](../2026-12-16-receiver-probes/README.md).
The captured ConvNeXtV2 fc2 panel has 128 outputs and 768 inputs in
three K256 blocks. The same 48 BF16 rows, seven masks per row and
signed 4- or 8-bit power-of-two activation quantizers are evaluated.
The exact comparison remains an imposed recomputed RMSNorm receiver
on the learned affine result with its original bias.

## Block-energy bound

For the selected input blocks, let B_j map each block's perturbation
into the same receiver space. Its squared input energy is E_j.
For any positive weights t_j, a bound on the largest eigenvalue of
the sum of B_j B_jᵀ / t_j bounds the receiving error energy after
multiplication by the weighted sum of t_j E_j. The result follows
from Cauchy–Schwarz in every unit output direction. This applies to
the full error and to its component orthogonal to the coordinate
projections. For the latter, the previously enclosed projected
energy is added back. The lower of the two error bounds is used.

The uniform control uses all t_j equal to one. The weighted control
also enumerates t_j in {1, 4}, with at least one set to one. At each
menu point three exact output-Gram row-sum bounds use powers 1, 2
and 4, with upward integer roots. This offline change preserves the
online bound for a uniform point as one scalar times pooled input
energy. The weighted menu uses at most seven selected points per
geometry, each needing a weighted sum and a multiplication by its
stored scalar. Weight four is a shift at fixed point. Storage and
selection cost are model quantities, with no cycle or energy claim.

## Results

| Activation width and receiving tolerance | Previous | Uniform power | Weighted power | Rayleigh ceiling for this menu | Exact receiving error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4-bit, 1 / 32 | 0 | 0 | 0 | 0 | 5 |
| 4-bit, 1 / 64 | 0 | 0 | 0 | 0 | 0 |
| 8-bit, 1 / 32 | 185 | 272 | 273 | 320 | 336 |
| 8-bit, 1 / 64 | 78 | 112 | 112 | 168 | 336 |

Each row comprises 336 masks. The column labeled exact receiving
error refers to visible RMSNorm passes. For the Rayleigh ceiling,
each spectral scalar in the same finite menu is replaced by a
verified lower bound, while the reference lower bound and projected
error enclosure are held fixed. Its pass count is an upper bound
on what exact eigenvalues can certify in that family. It never
admits a runtime choice. At 1 / 64, at least 168 of the 336
visible 8-bit passes remain outside even that optimistic ceiling.
All 48 three-block masks fail that optimistic test at 1 / 64.

The weighted 8-bit cap is 45.8% of the previous cap at the median.
Almost all gains in admission come from the offline spectral
tightening. The two-level weight menu adds one admission at 1 / 32
and none at 1 / 64. The result does not justify the added selection
work on this panel. At 1 / 64 the 112 certified cases comprise 84
single-block masks and 28 two-block masks.

## A structural limit of energy-only certification

The continuum of spectral weights is the semidefinite dual of the
block-energy relaxation. The relaxation is exact for at most two
positive-energy blocks. An extreme maximizing positive semidefinite
matrix of rank r requires at least r(r+1)/2 active trace constraints,
so with one or two such constraints an extreme optimizer has rank
at most one. For three scalar blocks, take columns
(1, −1, 0), (0, 1, −1), and (−1, 0, 1), with unit energy caps.
The best actual error energy is 8, reached at a sign vector.
The Gram matrix divided by two is a feasible relaxed point with
objective 9, matched by the dual choice of three identical scalars
equal to 3. With two of those columns, both optima are 6.
This example separates the structural relaxation gap from the
choice of spectral approximation and the resolution of the menu.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49801550360)
reconstructs 38 matrix certificates, all 672 cases, and the
two- and three-block controls. The [archive index](index.json)
binds inputs, source and logs. The test verifies a numerical
contract for a learned panel. It supplies neither network-task
accuracy nor hardware measurements.
