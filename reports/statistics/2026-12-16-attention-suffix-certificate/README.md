# Attention value readout with an exact unobserved suffix

This replay uses the [stored DINOv3 probability and value arrays](../2026-12-16-attention-value-certificate)
from one image at two resolutions. It covers 48 query rows per setting,
all 64 value coordinates, consecutive groups of 64 or 256 keys,
unsigned 4-bit and 8-bit tile codes, and three tolerances. The archived
FP32 probabilities are treated as nonnegative coefficients on a common
scale. Round nearest-even relative to the peak of each key tile. The
reference divides the exact FP32-derived value numerator by the exact
sum of these coefficients. The approximation can recompute its own
mass. The error allowance is the head's maximum absolute captured
value divided by 32, 64 or 128.

## What is observable at a rounding decision

Let `A,D` be the original prefix numerator and mass, and `B,E`
the rounded prefix numerator and mass. Both receive the same future
exact mass `T >= 0` and a future mean `u` lying inside the head's
coordinate-wise value range. The numerator of the normalized error
over the common denominator is

```text
D B - E A + T (B - A + (D - E) u).
```

Bounding its two terms with signed intervals gives a quadratic test
for every possible exact suffix. For either sign, the test subtracts
the signed numerator upper bound from the tolerance times
`(D + T)(E + T)`. A convex quadratic `a T^2 + b T + c` with
`a > 0` stays nonnegative on the positive half-line exactly when
`c >= 0` and either `b >= 0` or `4 a c >= b^2`.
After accepting a rounded tile, this condition allows an exact fallback
on all subsequent tiles. The next tile's decision cannot assume future
tiles will use a narrow format.

The split observer bounds the original numerator and its error
independently. The joint observer bounds the intercept using projected
weights `D(q_i - p_i) - (E - D)p_i` directly, where `p_i` and
`q_i` are the original and selected coefficients at key `i`. Group
statistics include the first and second moments of `p` and `q - p`
and their cross moment, plus the first two value moments per coordinate.
The controller retains one or four groups, merging the oldest groups
by addition. The shift-based variant replaces the product and square
root in each Cauchy radius by a rounded arithmetic mean of two scaled
variances. It uses their bit lengths to choose the relative binary
shift, with a radius at most 5/4 times the unrounded square root
before the final integer ceiling. Both versions use the same
group budget.

The decision logic sees whole-head value bounds as supplied metadata
and moments of groups already considered. The exact-product
comparator uses both complete prefix numerators for its decisions.
The original-mass control retains the denominator of the reference
and uses the rounded numerator. The zero-suffix control has the
same grouped observer as the four-group test and checks only
`T = 0`. It can approve an unsafe prefix. For instance, if
`A = D = 1` and `B = E = 2`, the prefix outputs agree. A shared
exact suffix with `T = 1` and `u = -1` gives outputs 0 and 1/3.

## Captured replay results

The 576 row/settings include 185,760 key instances for each code
width. The counts below combine the two tile sizes and three
tolerances. “Fully narrow” counts rows whose every key used the
narrow format.

| Policy | Rounded keys, 4 bit | Rounded keys, 8 bit | Fully narrow rows |
|---|---:|---:|---:|
| Original mass, four groups | 110,321 | 175,505 | 339 |
| Recomputed mass, separate intervals, four groups | 103,449 | 167,633 | 307 |
| Recomputed mass, joint moments, one group | 104,389 | 166,781 | 316 |
| Recomputed mass, joint moments, four groups | 106,211 | 171,468 | 322 |
| Recomputed mass, joint moments and shifts, four groups | 106,083 | 170,631 | 319 |
| Recomputed mass, exact prefix products | 153,056 | 184,416 | 423 |

All certified policies pass all final rows and the exact prefix
verification. At tile size 64 with 8-bit codes and tolerance
1/64 of the value amplitude, the separate bounds admit 29,872
of 30,960 keys, and both four-group joint bounds admit 30,384.
The per-row recorded metrics of the zero-suffix control match
the four-group joint variant throughout the replay. The constructed
example above demonstrates the need for the stronger contract in
general. The captured results do not show a gain from that part of
the test. The gap to exact products instead exposes the limits of
the chosen moments. Exact products have more rounded keys on
193 rows. Per-prefix greediness also means a tighter estimate can
choose a different earlier tile and later finish with fewer rounded
keys on an individual row.

## Information limit

Given the same original integer weights `(480, 135, 135, 105, 105)`
and decoded four-bit weights `(480, 128, 128, 96, 96)`, the value
arrangements `(0, 1, -1, 0, 0)` and `(1, 0, 0, -1, 0)`
have identical group moments and extrema. The first is robust over
all exact suffixes with values in `[-1, 1]` at tolerance 1/64.
The second fails already at the empty suffix. Any certificate that
distinguishes these two arrangements needs additional information
about alignment between weights and values.

The archived arithmetic uses exact integers. The replay does not
reconstruct the native score exponentials or online maximum update.
The whole-head value metadata is available to every tested policy
before processing begins. Hardware must account for its acquisition,
plus counter widths, grouping, comparisons, memory traffic and
front-end service. The observer performs no second value product.
The experiment runs exact receiving products to check the guard and
to supply the explicitly labeled offline control. It does not measure
silicon throughput, energy, or accuracy on whole-network tasks.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49874730007)
checks 800 exact rational suffix controls, nine translation checks,
the indistinguishable-prefix pair, 1,764 integer shift-radius
controls, and all capture cases. The [archive index](index.json)
binds the source and retained records. Earlier successful iterations
used the grouped certificate alone and then added the information
limit and exact-product comparison. Their original logs are
preserved alongside the final run.
