# Native BF16 ambiguity in a compact precision controller

The [preceding experiment](../2026-12-17-protected-cell-geometry)
found real-valued alternatives inside fixed quantizer cells. This
replay constructs BF16 inputs by snapping raw frame values along
eight fixed fractions between a captured input and an archived
alternative. It reverts any invalid lane, including all related
frame values for a Winograd lane, and independently re-encodes
every retained result. The original decoded narrow codes, packet
scales, extrema and E4M3FN zero signs remain fixed. Raw frame
extrema are checked before the transform as well.

The corpus consists of 48 matched Wan cases with INT8 or E4M3FN
narrow encodings, implicit im2col and temporal Winograd, spectral
ranks 16 and 96, and the same first wide N128 panel. The diagnostic
RMSNorm receives the same temporal contrast from both paths.
All BF16 words are verified on the original integer lattice.
Matrix outputs, the inverse in the fixed temporal map, and
RMSNorm use the binary64 diagnostic. The replay does not
simulate hardware FP32 accumulation order.

## The finite decision interface

The output path retains the complete wide panel. Its precision
controller receives the decoded candidate codes, the rounded
protected norm and source residual energy tags, and rounded
residual projections. The two positive tags retain an exponent
and leading bits. Projection bins use a common power-of-two
step determined by the residual energy exponent and a resolution
parameter \(b\). The correction uses the decoded bin midpoints.
The parameter \(b\) sets resolution, so it is distinct from the
whole message width including signs and both positive tags.

We compare original spectral coefficients with an alternative
that stores signed INT8 coefficients and one dyadic scale per
projection. The latter accumulates integer residual products
exactly before scaling to the finite metadata. Both variants
still use the same prepared spectral output correction for
their decoded midpoint. Equality of the decision message means
the decoded corrections agree and the unprotected candidate
output agrees. The complete wide output may differ.

## What survives native snapping

All 384 candidates differ from their original source. None of
the alternatives preserves the exact wide vector, exact residual
energy and exact spectral projections together. Of the 128
wide lanes, at most one FP32 word matches the original in any
candidate when rounding the mathematical output in replay units.
The wide head's energy tag can nevertheless agree.

The following counts are cases with at least one BF16 alternative
having the same message and crossing absolute RMS 1/16. Ranks
16 and 96 and the eight snap fractions are included. A count is
a number of captured input/format cases, not a population share.

| Resolution \(b\) | Exact probe coefficients, im2col | Exact probe coefficients, Winograd | INT8 probe coefficients, im2col | INT8 probe coefficients, Winograd |
| --- | ---: | ---: | ---: | ---: |
| 4 | 0 | 0 | 0 | 0 |
| 6 | 4 | 2 | 5 | 2 |
| 8 | 1 | 0 | 1 | 0 |
| 10, 12, 16 | 0 | 0 | 0 | 0 |

At rank 16 and resolution \(b=8\), the E4M3FN im2col case from
Wan call 94 changes absolute RMS from 5.946% to 9.045%.
The example survives INT8 probe coefficients. At \(b=6\),
the Winograd INT8 case from call 98 changes from 4.039%
to 16.240% with the same INT8-probe message. These are native
BF16 source pairs for the declared finite controller. They
are not pairs with identical complete wide FP32 outputs.
At rank 96 the search finds some matching messages with a
changed source, and no matched-message threshold crossing at
any of the tested tolerances. The finite procedure is a search
on fixed snap fractions with cell repair, not an exhaustive
equivalence check. Coarser messages can change the correction
applied to the baseline input, so crossing counts need not
increase as resolution decreases.

## Sound score from the same message

With exact source spectral coordinates, measured-component error
from decoder midpoints is orthogonal in output space to the
unresolved component. Let \(\lambda_j\) be squared singular
values, \(E^+\) the energy tag's upper edge, and \(\widetilde z_j\)
a decoded midpoint. An output-energy upper bound is
\[
  \lambda_{r+1} E^+ + \sum_{j=1}^r
  \max_{z_j\in I_j}
  \bigl(\lambda_j(z_j-\widetilde z_j)^2-\lambda_{r+1}z_j^2\bigr).
\]
Each inner maximum occurs at an endpoint of its recorded interval
\(I_j\), because the coefficient of \(z_j^2\) is nonnegative.
For INT8 probe coefficients, enlarge each interval by its
weight-row approximation norm times \(\sqrt{E^+}\). The same
score then includes coefficient approximation. Use the lower
protected norm tag edge in the protected-subspace chord law.
The replay bounds every checked value. No tested word yields
a certificate at 1/8 or the tighter tested budgets. Output
correction latency, device-native accumulation errors and energy
remain separate requirements.

## Evidence

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50098735104)
verifies 86 finite controls and the 384 candidates. Three
successful variants agree on their overlapping scores and
decision fields within binary64 tolerance. The first two
attempts stop in the metadata reader while exposing original
native source exponents. The [archive index](index.json)
binds the source, both selected witnesses per case and all logs.
The witnesses are concatenated little-endian BF16 words.
Each record has offsets and SHA-256 identities for the exact
coefficient and INT8 coefficient witness selections. The
initial input and preceding real alternatives are bound by
the frozen source files. From the source snapshot run
scripts/audit_protected_native_cell.py with an output path under
results/ and the workflow's pinned NumPy.
