# Scale certificates on captured ConvNeXtV2 projection operands

This replay uses 12 spatial rows from one archived image and three complete
ConvNeXtV2 projection weight banks, each N96/K384. It tests signed INT4 and
E2M1 with groups of 32 and 128, and with payload rounding before or after
choosing the stored power-of-two header. The four combinations per format and
row yield 96 cases. Clamped L2 normalization is an imposed receiver for the
probe. It is not a new inference run or a claim that the real layer has this
epilogue. The reconstructed FP32 weights are held fixed.

The first reference uses the same payload codes with ideal, unrounded
headers. The second uses the original activations. For the second contract
the observer also pays a bound on the payload remainder from the source
residual norms and fixed weight Frobenius norms. The tape supplies exact
partial-vector norms rounded upward. Reconstructing the receiver labels is
offline audit work; none of those labels goes into a certificate.

## Header-only contract

The unit and fixed tests use reciprocal gains 1 and 4/3. Range keeps only
ratio extrema and the total norm bound. The bucket test retains four
moments pairs on the declared ratio range. The full-profile test keeps every
ratio and its weight. The tolerance column is the minimum cosine, with the
corresponding squared normalized-output error budget equal to `2*(1-cosine)`.

| Minimum cosine | Reference label passes | Unit | Fixed | Range | Four buckets | Full profile |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 399/401 | 24 | 0 | 1 | 9 | 6 | 13 |
| 143/145 | 59 | 6 | 4 | 15 | 19 | 22 |
| 63/65 | 88 | 10 | 15 | 20 | 32 | 41 |
| 4/5 | 96 | 47 | 79 | 54 | 81 | 85 |

These are paired counts out of the same 96 cases, not independent samples.
At the strictest tolerance all 13 full-profile admissions use 128-element
groups. At that threshold the range bound admits more cases than the four
fixed buckets. At the loosest threshold the fixed trial admits nearly as
many as the buckets, using substantially less retained scale state.

## Full-source contract

The independent reference labels accept 2, 26, 60 and 96 cases, respectively,
across the same four thresholds. The five observer configurations certify
zero cases for this contract. The combination of the scale envelope and the
tested Frobenius bound on the payload error is too conservative. More scale
profile resolution alone leaves this negative result unchanged. Any successor
needs a stronger payload-error bound or a different observation contract.

The 32-element groups describe an arithmetic partition. The target's
128- or 256-position issue geometry does not expose all those partials for
free. Even the tests that require only one or two retained scalars need the
corresponding scale and partial-norm observations. The producer uses exact
dyadic or rational arithmetic; deployed directed arithmetic, state lifetime,
transport, recovery, whole-model quality and energy remain open.

The independent auditor checks all 96 cases and rejects four corrupted
records. The [verification record](index.json) binds the source and retained
records to the [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49678590026).
