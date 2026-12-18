# Reference-dependent RMS bounds at fixed retained observations

This offline control reuses the [conditional pilot study](../2026-12-18-rms-conditional-pilot-cut)
on 48 exact-lattice ConvNeXt V2 projections with an imposed RMS
receiver. The same 4 or 16 output probes constrain the same error
sphere. The exact output of the mandatory reference GEMM is now
available. No full candidate product or exact mapped residual is
granted to the certificate. Compare the earlier absolute error
certificate, a bound on the angular error after conditioning on
the reference direction, and the pointwise oracle. Retain the
strongest fixed format over the same cohort and tolerance.

Lift the reference to `w = (y, sqrt(epsilon))`, where epsilon is
the squared-norm offset, and denote `Y = wᵀw`. In the earlier
notation `D` maps the residual measurement kernel to the
unmeasured output coordinates, `G = DDᵀ`, and `t` is the
tail of the reference. The squared spectral norm of the
angular tail map equals the largest eigenvalue of
`G M`, where `M = I - ttᵀ/Y`. The real nonnegative eigenvalues
follow from its equivalence to the symmetric positive
semidefinite product with a square root of `G` (nonzero
eigenvalues also follow directly by exchanging factors).
Use induced norms of the first and second powers as
rigorous upper bounds, combined with the earlier bound
on `G`. Compute the squared power from the rank-one update
to the fixed `G²`, not a new matrix product per row.
The reference-dependent diagnostic also searches the error
sphere in a transverse direction, using powers of `M G`.
It checks violation with exact rational enclosures.

This is an offline reference-conditioned screen. It does
not supply a cheap implementation of the dense reference
updates. It can justify designing such an implementation
only if the numerical improvement is appreciable. Witnesses
test the relaxed residual sphere with exact retained probes
and norm, not whether a deterministic finite quantizer can
emit the alternative residual. The retained source remains
live until mode selection.
