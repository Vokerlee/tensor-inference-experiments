# Which observations retain information about a learned receiver

This experiment reuses the [captured ConvNeXtV2 fc2 panel and precision masks](../2026-12-16-learned-column-observer/README.md).
The panel has 128 outputs and 768 inputs. Each sampled BF16 input
has three K256 blocks with seven nonempty narrowing masks. The
diagnostic applies recomputed RMSNorm to the learned affine result,
including its bias. It uses exact dyadic arithmetic before the RMS
comparison.

## A rank obstruction for signed class sums

If a matrix S takes signed sums over input classes, then W applied
to the kernel of S is spanned by differences of columns of W within
each class. The producer selects 128 such differences for each of
the five prior partitions. The auditor reconstructs each square
witness and checks that its determinant is nonzero modulo the prime
65521. All five witnesses have output rank 128 over the rationals
and hence over the reals.

For any consistent real-valued class-sum observation, there is
therefore a compatible input giving zero affine output. Signed
class sums alone provide no positive lower bound on reference
output energy in this panel. Exact norms, absolute masses and
restrictions to finite formats can shrink the compatible set.

## Eight fixed output probes

The alternatives choose one direction per disjoint group of 16
outputs using only the weights. One chooses the coordinate with
the largest squared weight-row norm. The other chooses the
highest-energy signed Hadamard direction from 16 candidates.
Each chosen direction q has folded input coefficients Wᵀq.

The sum of squared normalized projections gives a reference-energy
lower bound. To bound error energy, add a spectral upper bound for
the orthogonal complement of the probes, times the source-error
energy. For each mask we bound the projected output Gram of its
active input blocks by its maximum absolute row sum. The tester
intersects that error bound with the corresponding unprojected
error bound. For INT8 folded coefficients, round separately in
each K256 block with a power-of-two step and use the exact
maximum coefficient discrepancy times the input absolute mass
to enclose each observed dot product.

| Narrowing and RMS tolerance | Exact visible pass | Coordinate, exact coefficients | Coordinate, INT8 coefficients | Signed, exact coefficients | Signed, INT8 coefficients |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4-bit, 1 / 32 | 5 | 0 | 0 | 0 | 0 |
| 4-bit, 1 / 64 | 0 | 0 | 0 | 0 | 0 |
| 8-bit, 1 / 32 | 336 | 187 | 185 | 7 | 7 |
| 8-bit, 1 / 64 | 336 | 78 | 78 | 0 | 0 |

Each row comprises 336 masks. The prior compact class bounds
admit zero across these settings. The coordinate probes retain
69.5% of exact reference energy at the median with exact
coefficients and certify at least 67.5% at the median with INT8
coefficients. The corresponding signed probes attain 12.1%
and 11.4%. This contrasts two weight-only selection rules on
one captured panel.

At 8 bits and tolerance 1 / 64, supplying exact reference
energy alone raises the INT8 coordinate count from 78 to 85.
Supplying exact error energy alone instead raises it from 78
to 336. The unprojected output-Gram bound with exact reference
energy admits 79. These controls localize most of the remaining
loss in this profile to the error upper bound.

One pass of eight input-side observations uses 6,144 scalar
products for a 768-element vector. Observing both reference and
candidate residual requires two passes or equivalent shared work.
The INT8 coefficient payload is 6,144 bytes, plus 24 pairs of
block exponent and discrepancy metadata, eight projected biases
and the stored mask bounds. Reuse across masks avoids repeatedly
scanning the same input blocks. The accounting excludes the
physical implementation cost of accumulators, quantizers,
absolute mass, energy reductions, or data transport.

The [hosted verifier](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49800355975)
independently reconstructs 21 Gram bounds and all 672 cases,
checks both coefficient encodings of each projection family,
and assesses the observed RMS result with a different algebraic
test. The [archive index](index.json) binds the source, tested
inputs and audit. The RMS receiver is imposed on the panel.
No native network quality, throughput, or energy was measured.
