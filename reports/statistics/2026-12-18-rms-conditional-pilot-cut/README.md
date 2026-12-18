# Conditioning the RMS residual bound on already measured pilots

Reuse the [archived weight-aligned pilot cut](../2026-12-18-weight-aligned-pilot-cut):
48 ConvNeXt V2 input rows, exact weights and bias, and an imposed
RMS receiver on the linear output. Keep the 4- and 16-coordinate
pilot sets, the same source error, format menu and receiver tolerances.
Compare the original bound with a conditional bound using all of
the measured residual pilot vector. Grant exact linear algebra when
preparing weight-only coefficient matrices. There are no additional
runtime weight-coordinate dot products in the conditional variant.

From the measured component `p = B e`, reconstruct its minimum-norm
extension `e0` for arithmetic verification only. The production formula
would use two prepared quadratic forms on the small vector `p` instead.
The remaining input error is orthogonal to the row space of `B`;
bound the complementary output of that error with an upper spectral
bound on the projected tail. Add squared pilot energy to the squared
tail envelope. Take the smaller of this and the previous bound.
Evaluate the software comparison using the exact reference energy
available after the matched reference GEMM, both with and without
residual pilots. This tests the later observation boundary; unmodified
source remains live until a storage choice is made. Neither the exact
mapped error nor an extra GEMM is granted to a deployable policy.

Test also whether the given pilot and exact residual norm are
sufficient in the relaxed source error sphere. Use a vector obtained
by projecting a tail-weight combination into the measurement kernel.
Add or subtract it at the exact remaining energy, keeping the
reference, pilot residual and residual norm unchanged. Certify the
failure with rational enclosures for the square root. This lower
witness applies to the norm model; the constructed residual need
not be reachable by the specific deterministic quantizer.

Compare to retrospective best fixed widths, the measured pre-GEMM
policy and the pointwise oracle. Count both forms' operations and
identify when their coefficients or side information would need to
remain live. This is a gate for further design: no useful admission
or transfer saving compared with the paid fixed route rules out
further tuning of these particular observations.

## Results

Counts below concern the 48 full-row 8-bit cases. The exact reference
comparison passes 48, 48 and 44 rows, respectively.

| Relative tolerance | Pilots | Previous pre-GEMM bound | Conditional pre-GEMM bound | Existing GEMM energy plus conditional residual pilots | Existing GEMM energy alone |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1/32 | 4 | 33 | 33 | 33 | 8 |
| 1/32 | 16 | 33 | 34 | 35 | 8 |
| 1/64 | 4 | 0 | 0 | 0 | 0 |
| 1/64 | 16 | 0 | 0 | 1 | 0 |
| 1/128 | 4 and 16 | 0 | 0 | 0 | 0 |

No tested 4- or 6-bit format passed either certificate at the listed
tolerances. With 16 pilots the error-energy bound decreases strictly
for 24, 37 and 43 rows in 4-, 6- and 8-bit modes. With four pilots
it never beats the previous minimum on this panel. The normalized
error guard changes only one pre-GEMM decision across these tests.

The best 16-pilot pre-GEMM choice at 1/32 retains 47,820 B;
the idealized late choice needs 47,058 B and the retrospectively
safe fixed 8-bit rule uses 37,152 B. At 1/64 the late policy
certifies one 8-bit row and retains 72,966 B, against 37,152 B
for fixed 8-bit. At 1/128 all tested safe policies retain exact
BF16 (73,728 B). The pointwise oracle needs 28,512, 36,384 and
40,200 B at the three tolerances, so the conservative certificate
is losing admissible compact cases.

The late-energy control credits the squared norm of the exact-lattice
reference product and does not charge a second reference GEMM.
It does not credit the exact mapped residual. Its raw-only error
bound needs only input residual energy and supplies no admissions
at the two stricter tolerances. The conditional late variant still
needs the residual-coordinate pilots. Each count-k paired variant
adds 2 k times 768 scalar MAC terms per candidate before the
small forms, or at least 48 / 192 model ticks at 128 terms per
tick. The two symmetric forms additionally have k(k+1) total
coefficient terms. A late transition still has to retain the raw
source or re-read or recompute it until placement. This replay
excludes actual port contention and complete graph timing.

The two sphere witnesses found zero violations among originally
admitted cases. Thus the results reject the tested certificate and
cost model for this fixture, rather than certify insufficiency of the
observation in general. The rank-one witness construction tests a
particular projected tail direction, not the supremum of relative
error over the sphere. The imposed RMS receiver is not the native
ConvNeXt FC2 continuation.

Run from repository root with Python 3 and the versioned inputs:

```sh
PYTHONPATH=scripts python3 reports/statistics/2026-12-18-rms-conditional-pilot-cut/replay.py --output /tmp/rms-conditional-pilot-cut.json.gz
```

[Hosted CPU validation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50317593385)
checked exact Gram identities, correlated small controls, all
captured error certificates and the rational witness enclosures.
The preceding run checked upper bounds and agreed exactly with
all shared metrics. [Evidence](evidence.zip) contains per-row
bounds and witness outcomes. The [hosted log](hosted-log.json.gz)
preserves provenance.
