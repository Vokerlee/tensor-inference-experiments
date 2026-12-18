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

## Results

The table counts whole-row INT8 cases, unless otherwise indicated.
A witness count includes only rows where the actual error passes.
A witness changes the error while preserving the original reference,
the signed residual pilots and the exact input residual norm.

| Tolerance | Pilots | Actual passes | Previous envelope / angular envelope | Indistinguishable violating residuals |
| --- | ---: | ---: | ---: | ---: |
| 1/32 | 4 | 48 | 33 / 33 | 8 |
| 1/32 | 16 | 48 | 35 / 33 | 2 |
| 1/64 | 4 | 48 | 0 / 0 | 43 |
| 1/64 | 16 | 48 | 1 / 0 | 42 |
| 1/128 | 4 | 44 | 0 / 0 | 44 |
| 1/128 | 16 | 44 | 0 / 0 | 44 |

Taking the disjunction of the two safe envelopes adds no
admissions in these cases. The transverse witness detects the
information obstruction missed by the previous pre-normalization
tail direction. At 1/64, even a perfect implementation of a
uniform guarantee on the retained error sphere can admit at
most 5 of the 48 INT8 rows from four probes and at most 6 from
sixteen. The four exact-pass INT6 rows at that tolerance also
have witnesses for both probe counts. INT4 has no exact passes.
At 1/128 there is a witness for every exact-pass INT8 row and
the other low-width candidates fail the actual error comparison.

The corresponding minimum retained payload at 1/64 in this
relaxed information model is at least 69,918 B with four probes
or 69,156 B with sixteen, even before scratch and summaries.
For comparison, all BF16 rows take 73,728 B; the retrospective
fixed INT8 passes the actual fixture and takes 37,152 B.
At 1/128 the same relaxation forces 73,728 B.
The calibrated fixed comparison measures replayed behavior;
the lower bounds instead impose a uniform certificate on
an enlarged uncertainty domain. The difference quantifies
what is lost by ignoring finite-cell constraints. It does
not prove identical deterministic quantized codes admit the
alternative input, or that a per-cell observer must fail.
The result gives no measured hardware timing or native
ConvNeXt task-quality guarantee.

Reproduce with Python 3 and the versioned inputs:

```sh
PYTHONPATH=scripts python3 reports/statistics/2026-12-18-rms-angular-pilot-cut/replay.py --output /tmp/rms-angular-pilot-cut.json.gz
```

[Hosted CPU validation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50318417536)
checked a rank-one radial control, 48 archived rows,
two fixed probe sets and the exact rational witness tests.
[Evidence](evidence.zip) contains per-row decisions and
violations; the [hosted log](hosted-log.json.gz) preserves
validation provenance.
