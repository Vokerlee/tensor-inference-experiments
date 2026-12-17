# Observing or correcting the error of a narrow output panel

This experiment reuses the [Wan protected-panel audit](../2026-12-17-protected-output-anchors).
The two convolution lowerings produce the same temporal contrast from
matched learned filters and archived inputs. It computes a wide N128
output panel and considers using narrow activation codes for the other
N128 panel. The protected output stays in the result. RMSNorm on the
contrast and a separate, imposed LayerNorm continuation give 192
input, format, protected-order and receiver combinations. The LayerNorm
case uses the shared panel's zero-sum contrast as its exact protected
subspace. All matrix arithmetic is the declared fixed-map replay.

## Information used for a correction

Write \(e=q-x\) for the residual of the encoded source and \(W\) for the
matrix mapping it into the receiver. An orthonormal source basis \(B\)
provides the observation \(z=B^\mathsf{T}e\). Subtracting the prepared
output response \(WBz\) leaves the following energy bound:
\[
 \|W(I-BB^\mathsf{T})e\|^2
 \le
 \lambda_{\max}\bigl(W(I-BB^\mathsf{T})W^\mathsf{T}\bigr)
 \bigl(\|e\|^2-\|z\|^2\bigr).
\]
The bound and the correction need the same observation. Before
normalization, the correction is the minimax center of the output
set on the real-valued residual ball with \(z\) fixed, by symmetry.
The spectral tail for exact leading singular probes is the best
possible for any rank-\(r\) orthogonal probe in the worst case
on an unrestricted source ball. These facts give an ideal control
for assessing what additional probes could achieve.

Pointwise safety is a different condition. Orthogonal source
subtraction never worsens preactivation error for any source
residual exactly when its source projector commutes with
\(W^\mathsf{T}W\). In the decomposition into measured and hidden
coordinates the change in squared error has a cross term and
a zero hidden diagonal. It can be nonnegative for all residuals
only if the cross term vanishes.

More generally a linear output correction using only \(He\) can be
non-worsening for every source only if it annihilates \(\ker W\).
Its rows must lie in the intersection of the row spaces of \(H\) and
\(W\). A nonzero such intersection also suffices. It identifies exactly
observable output components that can be removed with an orthogonal
output projection. A particular input can permit a safe partial
correction even when the universal guarantee fails.

## Matched numerical and work comparisons

The observer profiles use either exact leading singular directions or
one signed sum in each of several disjoint source regions. Signs use
the weight-only dominant input direction. Rank takes the values
1, 4, 16, 32, 64 and 96. The comparison preserves candidate codes,
decoder scales and the wide panel. Its source is the same code-residual
lattice as the protected-output campaign. The observation-only control
evaluates a finite trust-region bound without changing the narrow output.

| Absolute RMS tolerance | Uncorrected actual passes | With 16 signed sums | With 16 singular probes | With 96 singular probes |
| --- | ---: | ---: | ---: | ---: |
| 1/16 | 73 | 75 | 92 | 96 |
| 1/32 | 22 | 20 | 46 | 96 |
| 1/64 | 0 | 0 | 0 | 74 |

The rows pool the 192 checks, including controls with centered normalization.
No profile certifies any corrected or uncorrected instance at the tested
1/8 through 1/128 tolerances. The number of actual passes and the
guaranteed admission count measure different properties.

In the RMSNorm subset for E4M3FN and the first wide panel, 16 singular
probes raise observed passes at 1/32 from one to four out of six
under temporal Winograd, and from zero to one under implicit im2col.
Under the same setup with 96 singular probes the median bound on
corrected tail error norm is 0.266 times the protected norm for
Winograd and 0.476 for implicit im2col. Both are well above 1/32.
For 16 signed sums, correction worsens preactivation SSE in 62 of
192 cases. In all 144 precomputed signed-span settings, the numerical
intersection with the receiver row space is zero and there is a
real-valued nullspace witness with a worsened error. This family of
witnesses is separate from perturbations drawn from a native
quantizer cell.

For \(k\) source terms, a dense rank-\(r\) correction uses \(rk\)
source products and \(128r\) result products, in addition to
source energy accumulation and the original narrow candidate. At
rank 96 these products amount to about 76% of the nominal
\(128k\) dense contraction in these cases. Disjoint sign sums
replace the \(rk\) products with \(k-r\) additions and \(k\)
static sign bits, while still paying the \(128r\) output
products. The signed example shows why signs that are cheap to read
can still be unsuitable for pointwise correction. Quantized
coefficients, protected deadline placement and device energy
need separate implementation evidence.

## Do the observations imply a safe result?

A normalizing consumer can genuinely be ambiguous even when the
wide panel stays fixed. We test this by fixing the decoded candidate
source \(q\), protected wide result \(W_hx\), source residual energy
and the spectral observations. The unobserved part of \(q-x\)
then lies on the orthogonal complement of the combined source
directions of the probes and the wide panel. Both signs of one
high-gain unresolved direction give valid completions in this
real-valued relaxation. The corrected narrow output remains the same.
The wide reference in the other panel changes.

At absolute RMS 1/16, every one of the 48 rank-96 INT8 or E4M3FN
instances passes on its actual RMSNorm input. **Each has a failing
completion with all those observations fixed.** This is true for
both protected orders and both convolution lowerings. At rank 16,
46 of 48 actual inputs pass, and all 46 have a failing compatible
completion. Across all 96 rank-16 and rank-96 pairs, 91 have a
constructed failure even at the looser threshold 1/8.
The failing alternative need not be a valid raw activation in the
original quantizer cell. This experiment distinguishes insufficient
measurements in the stated real domain from a loose algebraic bound.
It does not establish impossibility for a controller that exploits
the native quantizer cells or other source constraints.

We separately test the maximum fraction of the measured correction
that guarantees a non-increasing preactivation error over the source
residual ball. For measured output component \(u\) and a remaining
source radius \(R\), the maximum is
\[
 \operatorname{clip}_{[0,1]}\left(2-
       \frac{2R\|(I-BB^\mathsf{T})W^\mathsf{T}u\|}{\|u\|^2}\right)
\]
for nonzero \(u\). This follows by minimizing the correction's
quadratic improvement over the remaining ball. A small prepared
quadratic form suffices for the cross term. The test allows the
full spectral correction on all 192 archived scenarios at each
rank and no positive fraction of the tested signed correction, even
though the signed correction sometimes improves the actual result.
This guarantee concerns preactivation error. With one singular probe
the numerator is non-increasing in all 192 cases, while the
normalized RMS error still increases in 15.

## Evidence

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50092651003)
checks 6,482 small controls, 24 structural settings with six signed
ranks each, and 96 paired real-valued completion tests. The
[index](index.json) binds the frozen source, full output and four run
logs. The first two runs agree on numerical scores for common cases
within binary64 tolerance and give identical admissions. The third
stopped when the new witness compared a full-width correction to the
unprotected panel. The final replay restricts that correction to the
unprotected lanes. Use the workflow's pinned NumPy and run the
entry point scripts/audit_measured_residual_correction.py with
an output path under results/ from the frozen source revision.
