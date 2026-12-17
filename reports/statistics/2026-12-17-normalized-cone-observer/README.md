# Compact spectral bounds for normalized matrix outputs

An operand observation defines an ellipsoid on the unknown
receiving vector. This replay tests whether static leading
eigendirections convey most of the useful angular information
in that ellipsoid. It uses frozen fixed-W8 GEMM, Wan temporal
contrasts and spatial SANA fragments. The latter two compare
the two hardware convolution lowerings at common cuts.
Unit normalization here is a diagnostic continuation. The
[separate LTX experiment](../2026-12-17-ltx-normalized-geometry)
uses the native RMSNorm consumer and output-error radius oracles.
The present replay has actual source activation residuals and
learned matrix rows, so it can build a conditional receiving
ellipsoid without using reference outputs at the admission step.
Its readout and verification use binary64.

## Why the compact problem is small

Write the possible reference as
\(r=c+Q^{1/2}u,\;\|u\|^2\le R\).
With \(e\) the observed unit direction, robust angular
admission requires positive \(e^{\mathsf T}r\) and
\(\|(I-ee^{\mathsf T})r\|\le\tau e^{\mathsf T}r\)
for every \(u\). The squared inequality becomes a trust-region
maximum. The replay compares a feasible witness to the dual to
bound this maximization numerically.

Let \(\lambda_i,v_i\) be the descending eigenvalues and
orthonormal eigenvectors of \(Q\). A spectral enclosure with
only the first \(k\) directions is

\[
 Q\preceq
 M_k=\lambda_{k+1} I+
 \sum_{i=1}^{k}(\lambda_i-\lambda_{k+1})v_i v_i^{\mathsf T}.
\]

Both the cone and the enclosing ellipsoid are invariant under
rotations outside the span of \(e,c,v_1,\ldots,v_k\).
Any maximizing residual can be rotated into that span plus
one representative transverse direction. The exact worst case
for this enclosure therefore has at most \(k+3\) coordinates.
The replay checks this reduction against the unreduced
numerical optimization. Its dynamic inputs can be formed by
dot products with stored directions, vector norms, and small
matrix calculations. The costs of these reductions, their
finite precision, and small solver hardware are open.

The number of spectral terms is **separate** from the number
of signed block observations of source error. In the zero
block case the narrower execution exposes the operand
residual energy but reveals no signed projections. The cases
also use four signed blocks fixed from the learned weight map.
The isotropic enclosure uses zero retained spectral terms in
either observer setting. The separate-extrema comparator
combines an axial lower bound and transverse upper bound
without coupling the two extrema.

## Learned controls

Across 2,496 threshold decisions on 624 geometry, receiver and
format rows, 1,156 realized outputs meet their specified
tolerance. The zero-term spectral enclosure admits 268.
With one retained direction it admits 282, with four it
admits 286, and with eight it admits 288. The full ellipsoid
also admits 288, on the same decisions as the eight-term
enclosure. The separate-extrema comparator admits 273.

| A8 receiving cut, no signed source blocks | RMS tolerance | Actual | Isotropic | One direction | Full ellipsoid |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed-W8 GEMM | 1/32 | 48/48 | 33/48 | 35/48 | 37/48 |
| Fixed-W8 GEMM | 1/64 | 48/48 | 0/48 | 1/48 | 1/48 |
| Wan implicit im2col temporal contrast | 1/16 | 2/6 | 0/6 | 0/6 | 0/6 |
| Wan Winograd temporal contrast | 1/16 | 4/6 | 0/6 | 0/6 | 0/6 |
| SANA implicit im2col fragment | 1/32 | 47/48 | 1/48 | 1/48 | 1/48 |
| SANA Winograd fragment | 1/32 | 47/48 | 4/48 | 7/48 | 8/48 |

The geometry improvement over the isotropic ceiling is six
GEMM and 14 SANA Winograd decisions across the full grid.
The low-dimensional model captures those improvements at
eight directions. The remaining coverage gap is shared by
the full model. Shrinking the underlying set of possible
residuals would address that gap; improving the evaluation of
the same ellipsoid cannot. This is measured across the
declared thresholds and captured rows. Winograd retains
exact transformed coefficient maps to isolate activation
encoding, and the archived SANA fragments contain selected
channel contributions.

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50017413134)
checks 162 independent cone controls and 103 frozen learned
geometries. The [manifest](index.json) binds 77 source or data
identities and the final capsule. Numerical dual values and
the feasible witnesses are checks of the real-arithmetic
construction on these samples. Fixed-point admissibility,
accumulator rounding and device time or energy require
distinct validation.
