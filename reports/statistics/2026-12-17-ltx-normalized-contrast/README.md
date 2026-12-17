# Shared error through two RMS-normalized branches

This experiment uses 105 archived LTX-Video regions from 20
decoder conv1-to-RMSNorm cuts. The candidate preactivations
come from INT8 implicit im2col and spatial Winograd. Their
reference is the same FP64 spatial convolution output.
Horizontal and temporal differences between independently
normalized vectors are diagnostic readouts. SiLU applied
after normalization is an additional diagnostic graph;
the native timestep operations are not included.

## Why keeping the pair changes the bound

Let the two input errors be e0 and e1. Their mean c and
difference d contribute separately to the perturbation of a
contrast after a smooth vector operation. The common term
multiplies a difference of two Jacobians. The differential
term multiplies their average. The replay compares an
independent per-branch error sum to two upper bounds on
the common term. One uses a Hessian envelope on the swept
segments. The other evaluates the candidate Jacobian gap
and prices the motion from each actual candidate to its
unknown reference. For RMSNorm the exact candidate gap is
the spectral norm of an identity term plus two rank-one
terms. The Hessian operator norm has an explicit local
formula and an envelope 2 sqrt(n/3) divided by the squared
regularized radius.

The Jacobian is even under antipodal inputs. A common shift of
two antipodal candidates has a second-order effect on the
normalized contrast, despite their large separation. A
synthetic SiLU continuation exhibits a first-order effect on
the same control. The graph matters to which cancellation
survives. Retaining separate bounds for mean and difference
does not by itself guarantee admission.

## Matched outcomes

All initial preactivation mean and difference radii in this
replay are observed error norms, optionally inflated to
measure sensitivity. They are retrospective oracle inputs.
At inflation 1.25, the median common-information upper bound
relative to the independent upper bound is:

| Contrast cut | Implicit im2col | Spatial Winograd |
|---|---:|---:|
| Horizontal after RMSNorm | 0.754 | 0.631 |
| Temporal after RMSNorm | 0.579 | 0.557 |
| Horizontal after RMSNorm and SiLU | 0.902 | 0.787 |
| Temporal after RMSNorm and SiLU | 0.643 | 0.636 |

Both sides remain norm bounds, rather than squared energies.
At tolerance 1/64 with exact radii, 48 horizontal im2col
regions pass in the observed results. The independent bound
admits none and the paired bound admits five. At factor 1.25
neither bound admits a region at that tolerance. The Wan
[separate source-side experiment](../2026-12-17-wan-normalized-contrast)
does not assume the initial error radii are known.

## A one-scale contrast and a gate before normalization

Let S be the mean of the squared vector lengths plus the
regularizer, and mu the difference of those lengths divided
by 2S. The full contrast splits into the vector difference
times the mean of the reciprocal norms, plus the vector
mean times their difference. An even and odd expansion in
mu produces a corrected contrast with one reciprocal
square root and two scalar coefficients. The tested
third-order version uses coefficients 1+3mu²/8 and
mu+5mu³/8. Dyadic constants bound its remainders for
abs(mu) at most 1/2. Fallback evaluates the exact pair
outside the admitted range.

The acceptance check uses the two input energies and a
cross moment. The common scale cancels from the comparison
and squaring a signed residual inequality removes the last
square root. The following counts are admitted disjoint
edges out of 1,680 per route and axis, at relative tolerance
1/128 for replacing the normalization calculation:

| Route and axis | First-order | Third-order |
|---|---:|---:|
| Implicit im2col horizontal | 1,026 | 1,464 |
| Implicit im2col temporal | 1,076 | 1,429 |
| Spatial Winograd horizontal | 1,025 | 1,464 |
| Spatial Winograd temporal | 1,078 | 1,428 |

If these disjoint pairs have only the contrast consumer, the
third-order horizontal policy can omit 1,464 of the 3,360
separate scale evaluations for either route. It pays the
cross reduction and scalar guard. Other consumers retaining
full branch normalizations can prevent the saving. The
admissions above concern replacing the normalization on the
given candidate values. The test which also budgets upstream
quantization certifies no full region at 1/128.

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50068498076)
checks 9,870 finite controls and the 105 paired regions.
The [archive index](index.json) binds the source, captures,
reports and all earlier successful replays. Mathematical
guards are assessed in binary64, not with native fixed-point
moment bounds. No hardware overlap, throughput, energy, or
end-to-end quality is asserted.
