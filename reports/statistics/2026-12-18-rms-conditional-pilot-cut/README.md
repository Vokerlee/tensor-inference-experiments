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
