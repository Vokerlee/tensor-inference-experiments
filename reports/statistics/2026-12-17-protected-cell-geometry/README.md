# Ambiguous corrected outputs inside fixed quantizer cells

The [protected-output correction experiment](../2026-12-17-protected-output-correction)
found real-valued alternatives that changed the RMSNorm decision
even with a precomputed wide panel and 96 measured residual directions.
That search allowed source data to leave its original quantizer cells.
This replay requires the alternatives to round back to the same
decoded values under the original covering scale and tie rule.

The inputs are the same six captured Wan temporal contrasts, using
INT8 and E4M3FN activation encoding, implicit im2col and temporal
Winograd, and ranks 16 and 96 of the same weight-only spectral
observer. The first 128 output channels are computed wide, and
the corrected narrow candidate for the other 128 channels is fixed.
There are 48 matched scenarios. The numerical receiver normalizes
the temporal contrast by RMSNorm in the diagnostic.

## What stays fixed

Write \(e=q-x\) for the residual against decoded source \(q\).
The experiment holds the full decoded source, zero signs in the
floating codebook, scale and extrema of each packet, total
source residual energy, all observed spectral projections and
the protected wide output. For fixed \(q\), preserving the
protected reference \(W_hx\) is equivalent to fixing \(W_he\).
Box endpoints are the accepted integer-interval endpoints on the
chosen packet lattice. The search uses real coordinates between
them and independently re-applies nearest-even encoding and
validates each final witness. Binary64 tolerances apply to the
contraction and linear constraints. Finite BF16 raw membership is
a separate condition.

A measured residual fiber with those data has the form
\[
  \{e: He=y,\quad \|e\|^2=E,\quad \ell\le e\le u\}.
\]
It is the intersection of a cell box with a sphere in an affine
space. Let \(p\) be the least-norm solution of \(Hp=y\).
For \(e=p+v\), a unit direction \(d\) in the kernel of \(H\)
orthogonal to \(v\) gives the arc
\[
  p+v\cos\theta+\|v\|d\sin\theta.
\]
The entire arc preserves \(He=y\) and \(E\). Each accepted
endpoint must also fit its cells and retain the same corrected
narrow output. A gradient-based search chooses directions in
this tangent space and preserves the exact book-keeping of the
observation boundary. In a strictly interior real cell with a
nondegenerate sphere, the receiving output can remain locally
constant only when its linear map vanishes on the remaining
kernel. Threshold ambiguity still requires reaching opposite
sides of the tolerance.

## Threshold changes with cells enforced

| Projections | Convolution lowering | Actual passes at 1/32 | Passes with a failing cell alternative |
| --- | --- | ---: | ---: |
| 16 | Implicit im2col | 2 | 2 |
| 16 | Temporal Winograd | 9 | 9 |
| 96 | Implicit im2col | 12 | 11 |
| 96 | Temporal Winograd | 12 | 8 |

At \(1/64\), all 19 actual passes across the two ranks and
both lowerings have a failing alternative inside the tested
operand cells. At \(1/16\) there are 28 such examples among
47 actual passes. Enforcing cells reduces the size of the
constructed discrepancies compared with the unrestricted
real-valued alternatives. It leaves extensive ambiguity at the
tolerances relevant to this test. Each crossing is an existence
result for a specified fixture. Search failures do not measure
the size of the remaining guarantee region.

The separate rowwise upper enclosure projects each receiving
row into the kernel of the observations and intersects the
signed cell support interval with its sphere support interval.
It sums the largest squared residuals in those intervals.
Those extrema can come from different inputs, accounting for
the looseness of this control. A result from the local search
bounds the maximum observed error from below. Neither this
oracle nor the independent upper enclosure constitutes a
native fast precision controller.

## Enforcing raw frame ranges for Winograd

The three active temporal Winograd input planes are differences of
four raw frames. They can all be synthesized from a common free frame
coordinate. The second search fixes that coordinate to its original
value on each lane, and restricts the allowed plane movements so
that all four reconstructed frames stay within their original raw
packet ranges. It retains one witness for each raw packet minimum
and maximum. Independent reconstruction checks the plane values and
the original extrema across every packet. The same quantizer and
receiver checks apply to these stricter alternatives.

With 96 projections, four of 12 Winograd passes at \(1/32\)
and ten of 12 passes at \(1/64\) still have a failing real-valued
alternative under these raw frame restrictions. In INT8 call 97,
the normalized RMS error goes from 0.943% on the original input to
10.663% on a range-preserving alternative. The code, scale,
protected wide result, observations and fixed corrected candidate
are common to both inputs. Each search supplies feasible examples
rather than the global extrema of its feasible set.

For a separate exact fixed-exponent model, each raw frame ranges
over an integer interval with its own power-of-two lattice stride.
The three temporal planes determine the four offsets from a free
frame coordinate. The intersection of the four shifted ranges
and the consistency of their nested power-of-two congruences give
an exact inverse lift check. This criterion is independently
checked on small integer cases. It is an entry point for a native
witness search. The learned real-valued alternatives above are
verified in the scalar quantizer cells and raw ranges using
binary64 arithmetic.

## Reproduction

The [initial run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50094519922)
checks the protected quantizer cells. The [expanded run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50095186422)
adds the raw-frame range constraints. The
[final run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50095304462)
also checks the exact inverse lift on 215,622 integer cases.
The [index](index.json) binds frozen inputs, source and logs.
The archive contains the full JSON record and concatenated
little-endian binary64 residual arrays. Each record gives the
array offset, length in terms and SHA-256 identity. From the
frozen source, use the workflow's pinned NumPy and run
the entry point scripts/audit_protected_cell_geometry.py with
an output path under results/.
