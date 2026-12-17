# Equal-rate observer fields and early refinement decisions

The replay uses the [native BF16 witness experiment](../2026-12-17-protected-native-cell)
without changing source codes, protected output panels, INT8 projection
coefficients or the numerical model of either convolution. It regenerates
48 Wan source fixtures and their 384 fixed BF16 alternatives. The matrix
paths are implicit im2col and temporal Winograd with the same normalized
temporal-contrast receiver. The uniform control rechecks its correction
scores and message equalities against the earlier archive.

## Equal bit rate does not mean equal decision quality

Keep the source energy and protected norm fields at their original
resolution \(b\). Allocate a total of \(rb\) depth bits to \(r\)
signed projection coordinates, with each field between 2 and 16 bits.
Each projection has bin width \(S2^{-b_j}\) at depth \(b_j\),
with shared scale \(S\) from the source energy exponent. The uniform
profile sets every \(b_j=b\). The spectral profile greedily minimizes
the leading correction error term
\(\sum_j\lambda_j4^{-b_j}\), where \(\lambda_j\) is the corresponding
squared singular value. The next bit has a diminishing marginal gain,
so this allocation is optimal for the separable objective. The reverse
control allocates the same total at reversed spectral weights.
All profiles explicitly charge the same signed fields, two exponent
fields and two scalar mantissas under the declared packet layout.

A metadata comparison can ask two questions. Does the same word hide
opposite labels of a fixed high-accuracy correction? Does it hide
opposite labels after each correction is actually decoded from that
word? These comparisons can disagree because changing the decoder
changes the implemented numerical action.

| Directions | Average depth \(b\) | Profile | Fixed-action collisions at 1/16 | Decoded-action collisions at 1/16 | Median RMS enclosure |
| ---: | ---: | --- | ---: | ---: | ---: |
| 16 | 6 | Uniform | 7 | 7 | 0.65682 |
| 16 | 6 | Spectral | 6 | 6 | 0.65624 |
| 16 | 6 | Reverse | 6 | 6 | 0.65871 |
| 16 | 8 | Uniform | 1 | 1 | 0.64826 |
| 16 | 8 | Spectral | 0 | 0 | 0.64815 |
| 16 | 8 | Reverse | 1 | 1 | 0.64856 |
| 96 | 4 | Uniform | 0 | 0 | 0.50592 |
| 96 | 4 | Spectral | 0 | 0 | 0.46658 |
| 96 | 4 | Reverse | 0 | 0 | 0.61710 |

Each allocation and rank counts a fixture once if some changed native
input with the same metadata has the opposite label. The corrected
output itself may differ between profiles. At 16 directions, \(b=8\)
and tolerance 1/16, spectral allocation separates the one previously
colliding im2col pair. This shift uses the original weight spectrum and
the same budget. At 16 directions, \(b=6\) and fixed-action tolerance
1/32, reverse priority leaves two collisions, and spectral and uniform
priority each leave three. A squared correction-error objective does not
optimize label separation for every tolerance and fixture.

No tested allocation yields an admission certificate even at the
looser tolerance 1/8. In these fixtures an ideal exact projection word
would still leave the smallest certificate bound at 0.16833 in the
unrestricted residual-sphere model. This separates action
identifiability on a finite sample from conservative quality guarantees.

## Finite-pair separator cost

For a fixed continuation, record the first dyadic depth that
distinguishes each opposite-label pair in each direction. When both
scalar fields agree, a pair is separated exactly if some direction
is transmitted to at least its first differing depth. The exact
minimum over the selected pairs is a dynamic program over covered
pair masks, with one selectable depth per field.

In the captured rank-16 groups with some pair left to separate
after scalar tags, the exact minimum is between 32 and 40 total
projection-depth bits, with a minimum depth of two per direction.
The comparison accounts for the required depths under fixed
exact-correction labels. It uses the preceding archive's selected
witness per case, and its optimal allocation is label-dependent.
It provides a finite-set separator cost, not a deployment rule
or a guarantee on unobserved inputs.

## Stopping an unproductive refinement

Use a coarse message before sending additional prefix bits.
The message gives a lower bound \(E^-\) on total residual energy,
an upper bound \(A_+^2\) on the protected norm squared, and an
upper magnitude \(c_j\) for each true projection. The magnitude
includes its INT8 probe-approximation radius. Even if every
projection were known exactly, the unobserved source energy
would still be at least
\[
  \left(E^- - \sum_j c_j^2\right)_+ .
\]
Multiply by the leading unobserved squared singular value and
apply the protected-output chord law with \(A_+^2\). If the result
exceeds the tolerance, refining the same statistics cannot make
this residual-sphere certificate admit the narrow continuation.
The lower bound concerns the finest-word certificate. It does
not predict the actual normalized output error.

At tolerance 1/8, a depth-4 coarse message rules out useful
refinement in 24 of 24 rank-16 originals and all 192 corresponding
native alternatives. At rank 96, depth 4 rules it out in 3 of 24
originals and 16 of 192 alternatives. Depth 6 covers all rank-96
originals and alternatives. A depth-2 prefix is inconclusive
throughout this comparison.

For a declared 128-bit sideband with each phase separately
rounded to a beat, the reference sends depth 10 in one phase.
At rank 16 it sends 212 logical bits and uses two beats per
record. The conclusive depth-4 condition sends 104 bits and
uses one beat. At rank 96 the reference sends 1,092 bits
and takes nine beats per record. The conclusive depth-6
condition sends 700 bits and takes six. A depth-2 attempt
would increase beat count in this replay because no refinements
can be suppressed and the phases are framed separately.
The calculations assume an available decision link at the
prefix boundary. They exclude round-trip latency, receiver
ready time and the cost of the source projection products,
which have already been performed.

## Evidence

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50100804100)
checks 4,288 exact allocation controls, 48 fixtures and
96 finite-pair separator configurations. Its overlapping
allocation scores agree with the [preceding run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50100552551).
The first run stopped at a missing import in the separator
aggregation. The [archive index](index.json) binds all
source, input and log identities. The frozen entry point is
scripts/audit_protected_metadata_allocation.py with a fresh
output path under results/ and the workflow's pinned NumPy.
