# Global norm summaries can hide different receiving effects

A complete fixed integer replay confirms a specific information collision:
two matrices can share the same source and three global receiving norm
maxima while their output absolute maxima differ. Grouped norm summaries
provide a controlled alternative on the same fixtures. This is a restricted
summary-contract result, not a claim that arbitrary compact observers fail.

[Complete evidence](statistics/2026-12-12-norm-summary/README.md),
[successful hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49002439029).
Source `6e7069dca984ef1f13ac1a9ef233f0c05df29e1e`; thirteen tests passed.
No neural networks, downloaded weights or hardware kernels were executed.

## Fixed objects and exact arithmetic

For a K-entry source x and receiving vectors w_j define
A=||x||inf, B=||x||1, C=||x||2 and d_j=||w_j||1,
m_j=||w_j||inf, q_j=||w_j||2. The per-output dual-norm envelope is

    T = max_j min(A d_j, B m_j, C q_j).

Replacing all receiving triples by three global maxima gives

    R = min(A max_j d_j, B max_j m_j, C max_j q_j).

The actual receiving absolute maximum is at most T, and T is at most R.
The fixed check tests the hand-derived comparison R <= K^(1/3) T.
This finite replay is not a proof of that universal statement.

The grouped alternative bins m_j/d_j and q_j/d_j by factor two and stores
three maxima per occupied bin. Its squared bound is checked between T²
and4T². Zero columns require no bin. These are existing norm-compression
and geometric-summary principles, not a new compression paradigm:
[HComp](https://www.microsoft.com/en-us/research/wp-content/uploads/2012/08/topk.pdf),
[approximate Pareto sets](https://doi.org/10.1109/SFCS.2000.892068).

All integer fixtures use squared norms. The cube-root comparison is checked
as (R²)^3 <= K²(T²)^3, and grouping uses exact integer/rational bin tests.
No floating logarithm or square root is needed. The independent auditor
imports no producer algorithm and replays every record and group membership.

## All executed families

The complete grid contains all x,w1,w2 in {-1,0,1}^K for K2,3:
729 plus19,683 cases. Every receiving, max-min, cube-root and grouped bound
passes. Neither collapsed nor grouped bounds are strictly larger than T
anywhere on this grid. Thus this grid is a control with no aggregation
penalty, not empirical evidence of a typical worst-case loss. For ternary
vectors, the number of nonzero entries makes the relevant endpoint norm
bounds coincide. The adversarial family below uses unequal weight scales.
The grid has36 empty group sets,8,424 single groups and11,952 two-group sets.

For u1,2,4,8 set K=u³ and let x have u leading ones. The first receiving
vector is all ones. The second is either u*e1 or u on the support of x.
Both matrices have the same K,p2, source and global receiving descriptor.
The third descriptor component below is the maximum squared L2 norm.

| u | K | Shared (max L1, max Linf, max L2²) | Original output maximum | Alternative output maximum | Original T | R |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 1 | (1,1,1) | 1 | 1 | 1 | 1 |
| 2 | 8 | (8,2,8) | 2 | 4 | 2 | 4 |
| 4 | 64 | (64,4,64) | 4 | 16 | 4 | 16 |
| 8 | 512 | (512,8,512) | 8 | 64 | 8 | 64 |

A uniform sound decoder seeing only that descriptor must allow the larger
alternative effect on the original instance too. Reading weights, additional
metadata or a matrix-specific code table would change the information
contract. This does not lower-bound arbitrary encodings of three numbers.
The u1 case is deliberately degenerate and provides no strict separation.

For u4, a software replay of ordered RN32 K128 primitives and their merge
uses one real K64 primitive. All64 accumulation words for each of the two
outputs and all merge/output words are retained. The final words are (0x40800000,0x40800000)
for the original matrix and (0x40800000,0x41800000) for the alternative,
meaning (4,4) and (4,16). The independent oracle encodes the exact small
integer prefix sums, without importing the producer rounding routine.
This checks the declared software reference, not an actual GPU or chip.

A final fixed K64/p128 bank cycles the64 coordinate vectors twice. It has
one shape group and equal T and grouped bounds, both1. This gives three
prepared scalar summaries instead of384 on this constructed redundant bank.
It is not a physical byte, cycle or energy measurement, nor neural prevalence.

## Remaining scientific and implementation obligations

The universal real statements still depend on their mathematical proofs;
finite enumeration alone cannot establish them. Their publication novelty
is not established. Existing HComp already provides prepared mixed-norm
compression, query summaries and selective refinement; multiplicative grids
are established approximation tools.

The tests reject corrupted global descriptors, group cells, too-small bounds
and accumulation words, and cover zero vectors, cancellation, invalid shapes,
signed zero, a subnormal codec value and nonfinite/overflow codec inputs.
A norm envelope can exceed the actual receiving effect even when arithmetic
is exact: the cancellation control has nonzero T and zero actual output.

Integer squared-norm verification is not a floating-norm implementation.
Prepared and live outward norms, safe group assignment, intermediate overflow,
backend arithmetic error, bias terms, source availability, buffering and
physical metadata service remain to be specified and priced. All source
entries must still be observed to obtain the live norms. A small group count
alone does not establish a useful end-to-end optimization.
