# Low-bit attention corrections in a reused pivot slot

Center each key block on one of its existing keys. The local score of
that pivot is zero. Its physical column can instead hold the difference
between the pivot and a common global gauge. The returned pivot value is
then the correction at the online merge. Viewed in exact arithmetic this
uses the original number of key columns and preserves the value output.

The audit compares globally centered keys, a first-key pivot, and a
pivot minimizing the common magnitude range of ordinary columns and
the correction. For the latter, it also compares separate narrow scales
and controls with a BF16 or exact correction. All methods use the same
global gauge. The minimum-range pivot is computed from coordinate
extrema. For limit `R`, the pivot's coordinates must lie in the
intersection of `[maximum - R, minimum + R]` and `[gauge - R, gauge + R]`.
Only existing keys can be chosen. Exhaustive small controls check this
range criterion before any value-output comparison.

## Matched reference and controlled representations

The DINOv3 archive provides four probability rows and a value array per
selected head. It contains no query or key arrays. The replay constructs
64-dimensional keys as a realization of floored log probabilities using
four orthogonal sign-vector queries. It verifies all realized reference
outputs against the normalized archived probabilities and values. A
separate vector is in the null space of the four queries. Add alternating
block translations along it, at amplitudes 0, 4, 16 and 64. The exact
scores and value output are unchanged for these queries, while the key
representation changes. Eight captured heads give 32 value outputs per
amplitude. Key blocks map to N128 panels with the same tail sizes for
all methods.

The products use the exact query values and decoded low-bit coefficients
with binary64 accumulation. The audit uses saturating nearest-even
symmetric INT4 and E2M1 codecs with power-of-two covering scales. The
results describe this controlled Q/K realization with learned P/V, not
the occurrence or magnitude of such null-space translations in a model.

## Value error and the limits of correcting block mass

| Format | Null translation | Global block scale | Minimum-range pivot, shared scale | Pivot, separate narrow scales | Pivot, BF16 correction | Pivot, exact correction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| INT4 | 0 | 8.88% | 9.58% | 7.38% | 6.35% | 6.35% |
| INT4 | 64 | 82.43% | 82.43% | 16.86% | 13.28% | 7.58% |
| E2M1 | 0 | 8.40% | 7.88% | 6.73% | 6.75% | 6.75% |
| E2M1 | 64 | 82.43% | 82.43% | 16.42% | 12.06% | 7.77% |

Entries are median relative RMS errors against the same unrounded value
reference. At each amplitude, optimizing the pivot strictly reduces the
shared magnitude peak in 47 of 48 blocks relative to the first-key
pivot. The reduced peak can leave the power-of-two scale unchanged and
does not imply smaller value error. At amplitude 64 the shared-scale
INT4 pivot gives uniform local scores on all 48 blocks.

With local scores fixed, varying block gains can only choose a mixture
of the block value means. A separating direction gives a lower bound
from the target to that convex hull. The replay proposes a direction
from the affine span of the means and checks the support gap against
every block mean. On the amplitude-64 shared INT4 pivot, the median
relative lower bound is 53.28%, and all 32 queries fail the `1/32`
budget even under arbitrary block reweighting. With separate INT4
scales the bound still excludes 25 of the 32. For separate E2M1 scales
it excludes 22. These lower-bound diagnostics use binary64. The exact
arithmetic property is the convex-hull restriction itself.

## A code-exact substitute for the global layout

As a separate check, first quantize the global baseline once. Recode
its already decoded pivot and local differences only if every local
difference belongs to the original codebook at its original scale.
Each accepted recoding exactly reproduces the baseline's decoded
scores. INT4 admits all 48 blocks at each amplitude. E2M1 admits 20 of
48 at amplitude zero and all 48 at the other amplitudes. Reproducing
an already coarsened global layout does not recover its lost score
resolution. The E2M1 test exhausts pivot candidates; the INT4 range
criterion uses two passes over the keys.

The split-scale case needs a scale for the local columns and one for
the correction in the same logical panel. BF16 and exact correction
controls use a different numerical carrier for one logical slot. The
replay does not assume hardware support for this mixed slot, independent
RHS exponent handling, a particular finite accumulation tree, or
target service timing.

## Verification

The [verification record](index.json) binds four successful attempts
and nine frozen input identities. The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50182490357)
checks 1,460 small controls and 32 controlled head/amplitude cases.
All preceding numerical fields agree across the successive extensions.
