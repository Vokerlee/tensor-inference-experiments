# Optional precision from a common exact fallback

A narrow operand can substitute for an exact operand in a reserved
schedule when it preserves the pre-report history and uses no more
bytes or service in any subsequent slot. In the exact codec studied
here, the prefix is part of the full code. A positive format report
allows the source to discard the suffix and cancel an unstarted
wide reconstruction. Replacing several such actions preserves
all resource bounds. The set exposed by one fallback therefore
supports any subset from the resource perspective.

The substitution condition is exact for feasibility in this action
menu when the selected encodes start before the report and the
prefix fits both packed and raw storage. Matching the pre-report
encode forces exact encode-and-decode on the all-exact branch.
Its decode cannot already be underway if the narrow action omits it.
A post-report encode can instead make use of new resources, so
the substitution condition is sufficient in that case.

## Exact policy checks

The direct joint search pairs complete branch actions. The factored
search groups actions by their committed pre-report history and
solves the branch suffixes independently once histories agree.
The two solvers agree on costs for all 864 checked mask settings.
For all 456 settings in which the selected encodes start before
the report, exact substitution and the two-branch solver agree on
feasibility. The substitution test also agrees in 332 other
settings. In the remaining 76, the joint solver can use additional
post-report service to realize the requested mask.

The follow-on replays optimize over safe subsets of four operands.
A source mask disables or enables the corresponding terms in a
signed Gram quadratic at the receiver. The two pair receivers
are concatenated and subject to one relative norm tolerance.
The exact Gram supplies a retrospective oracle. The certified
GEMM comparison reuses the captured useful prefix, a signed tail
and error bound, and the 30-bit coefficient guard. The convolution
controls use exact integer patches and static norm bounds at the
point where each path rounds its activations. A logical safe set
need not contain all of its subsets.

## GEMM and hardware convolution lowerings

The GEMM data bind to the ConvNeXt V2 packet sizes and paired
projection records in the [exact refinement archive](../2026-12-17-causal-operand-refinement)
and [signed error archive](../2026-12-17-paired-prefix-bound).
The receiver experiments group four source rows and impose a
matched second-use clock. These 96 timing profiles each face
nine combinations of receiver uncertainty and relative tolerance.
In 224 of 864 comparisons, the numerical certificate permits
at least one narrow operand. A timed fallback with a certified
narrow selection exists in 214. In 50 comparisons there is a
nonempty feasible subset smaller than the largest certified
numerical selection.

The 64 matched convolution timing profiles replay both implicit
im2col and spatial Winograd \(F(2,3)\) with exact constructed
patches from the signed error archive. Each 16-word packet is an
integer BF16 array before quantization, in spatial coordinates
for im2col and in the input-transform coordinates for Winograd.
A 20 B prefix and 6 B residual recover each original integer
packet exactly. The routes thus have the same retention menus.
For direct convolution, the upper bound uses the raw-source
residual and the spatial operator. For Winograd, it uses residuals
in the transformed input basis and the norm of the filter and
inverse map in those coordinates.

| Four-operand convolution controls | Numerical certificate allows narrowing | Certified timed selection is nonempty | Timed selection is nonempty and smaller than the numerical maximum |
| --- | ---: | ---: | ---: |
| Implicit im2col | 384 of 576 | 372 of 576 | 116 of 576 |
| Spatial Winograd | 432 of 576 | 426 of 576 | 140 of 576 |

The realized direct-route error has 16 settings where an admissible
mask has an inadmissible subset. In one fixed numerical case, the
two selected errors of the second pair meet the bound on
\([-1,0]\), while selecting only the first of them exceeds it.
The hardware guarantee for subsets must therefore be combined
with an independent receiver check.

## One fallback for multiple report cells

In the two-cell test, each sign interval may choose a different
receiver-safe subset. A useful scalar lower bound is the smallest
number of distinct operands needed across one admissible response
per cell. Its value must fit within the reservation envelope of one
fallback. Capacity alone may allow the required cardinality while
the bank or service schedule prevents a specific set.

A constructed case exposes at most two operands because two
pre-report encodes can run together. One receiver cell needs the
first pair to get two useful selections, and the other needs the
second pair. In each cell, either of its individual paired errors
is too large. The target of two therefore needs four reserved
operands across the two cells. Optimizing each separately gives two
narrow operands, whereas a single fallback guarantees zero.

In the signed two-cell GEMM replay, the retrospective optimum for
separate cells exceeds the common substitution result in 51 of
288 profiles. Each such profile includes encodes that can start
on or after the report, so the common substitution result is a
lower bound on the best policy for that menu. The signed
numerical certificate guarantees no nonempty selection across
both intervals in this sample. In two constructed im2col profiles,
the certificate permits two narrow operands with the reported sign
and one common fallback, versus one with a fixed mask. The two
profiles differ in retained-byte limit and use the same numerical
case. The results distinguish bounded report value, retrospective
opportunity and a certified executable policy.

## Reproduction and scope

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49982963347)
uses `snapshot/fallback-substitution-v7-20261217` and 17 frozen
source or input blobs. The [archive index](index.json) preserves
seven run logs. Four completed replays have identical overlapping
results. One earlier attempt sent a point report to an interval
guard, and two unfactored runs hit their CPU limits. A finite
timing model, a charged exact fallback and a declared receiver cut
define the comparison. Physical throughput, energy, the cost of
acquiring the report and whole-network quality require separate
evidence.
