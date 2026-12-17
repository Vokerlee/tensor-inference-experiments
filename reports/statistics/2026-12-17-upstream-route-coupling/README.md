# Upstream information for signed matrix route interactions

A receiver comparing two output vectors can amplify or cancel the
difference between alternative matrix implementations. This study
asks which signs can be certified from the packed operands, before
either complete candidate matrix product has run.
[Coupled-route replay](../2026-12-17-receiver-route-selection)

Let \(M\) map a prepared source observation \(z\) to the difference
between the candidate outputs. For two source vectors \(x,y\), record
\(a=\|x\|^2\), \(b=\|y\|^2\), and \(c=x^{\mathsf T}y\). With exact
spectral endpoints \(\ell,u\) of \(M^{\mathsf T}M\), the interval
\[
  \frac{\ell+u}{2}c \ \pm\ \frac{u-\ell}{2}\sqrt{ab}
\]
is sharp over compatible orientations. The symmetrized rank-two
product of \(x,y\) has nonzero eigenvalues among
\((c+\sqrt{ab})/2\) and \((c-\sqrt{ab})/2\). Aligning their
directions with the extreme eigenspaces attains the endpoints.
When \(M\) is nonzero and has deficient column rank,
\(\ell=0<u\). Both signs are then attainable for noncollinear
sources with the same three moments. This orientation model
leaves the extra constraints of finite packing and source
distributions available as additional information.

An exact dynamic-quantization control makes the ambiguity
attainable without allowing arbitrary orientations. Use rows
\((-4,-3,112)\) and \((-4,3,112)\), and a second case that
simultaneously swaps their first two coordinates. The anchor
\(112\) forces INT8 step one and INT4 step sixteen in both cases.
Joint input histograms, covering ranges, scales and residual Gram
matrices agree. With receiving weights \((3,0,0)\), the signed
interaction is \(144\) in the first case and \(-81\) in the second.
The control also applies to a physical K fragment by zero padding.
It rules out a universal sign decision based on permutation-invariant
observations alone.

Measuring a set of output lanes gives their exact contribution to
the interaction. A row-Gram absolute-sum bound on the remaining
matrix supplies a valid spectral upper endpoint. The experiment
compares lanes ordered by descending squared norm with greedy
static selection that minimizes the next absolute-sum upper bound.
Both use static weights only. Replacing the square-root radius
with the minimum of three dyadic arithmetic-geometric bounds uses
shifts and additions. A separate retrospective control supplies
the exact norms of the two remaining output tails and applies
Cauchy–Schwarz. This control distinguishes a loose bound on tail
energy from insufficient direction information.

## Learned GEMM and convolution

The GEMM replay reconstructs the two block/lane weight-exponent
layouts for 48 full N128 rows of a learned ConvNeXt V2 projection.
It verifies the archived RMSNorm acceptance flags. Its imposed
graph pairs 72 edges across six groups of eight rows. The
representation change
\[
 W_1 Q_1-W_0 Q_0=W_1(Q_1-Q_0)+(W_1-W_0)Q_0
\]
allows a common source contribution to be factored out before
forming the source moments. A static dyadic scale balances the
two matrix blocks by their Frobenius energies. In this replay
that scale is \(2^4\). Without pilots, the median interval width
in common output units is 0.127% of the unbalanced separate-operand
width. The stricter interval still spans both signs. Exact integer
reconstruction checks the
repacked difference against the two independent products. The
graph test concerns the decoded linear output before any
downstream normalization.

The Wan replay uses three learned convolution layers and six
captured calls. It compares fused implicit im2col on input
differences with projected temporal Winograd \(F(2,3)\), using
the same two-frame contrast and decoded W8 reference. It checks
exact agreement of the unrounded lowerings. INT4 or INT8
rounding is applied in groups of 256 to each route's own prepared
activations. The pre-product source vector contains the two
preparation residuals. Each record compares two retained spatial
positions from one temporal pair and one precision. The 24 checks
cover two temporal pairs per call and both formats. They refer to
exact decoded accumulation and common output coordinates. Native
inverse rounding, bias effects under nonlinear receivers, and
generated-video quality are outside the replay.

| Family | Edges | Observed lanes | Strict signs certified from source | Strict signs certified with exact tail energies |
| --- | ---: | ---: | ---: | ---: |
| ConvNeXt V2 | 72 | 16 | 0 | 0 |
| ConvNeXt V2 | 72 | 64 | 0 | 0 |
| ConvNeXt V2 | 72 | 128 | 72 | 72 |
| Wan, INT4 and INT8 | 24 | 16 | 0 | 0 |

The table shows the balanced representation with greedy lane
selection for GEMM and greedy lane selection for Wan. The alternate
selection policies also certify zero strict signs at sixteen
lanes. On ConvNeXt V2, using the observed dot by itself as a
sign predictor agrees on 60 of 72 edges at sixteen lanes and 67
at sixty-four. These agreements concern the archived sample.
They carry no sign guarantee for an unobserved input.

A nonzero modeled route-change price shifts the sign threshold
for deciding whether a weighted objective admits a graph cut.
For the 30 GEMM cohort/price cases, all are regular with exact
interactions. Zero pilot lanes certify six with any of the
tested source representations, all at zero error price.
With sixteen lanes, the balanced
representation certifies eight by norm ordering and ten by greedy
selection, while both unbalanced representations remain at six. The four
additional certificates with greedy selection have a positive
error price.
These decisions concern the form of the solver. Relative
error normalization is supplied from archived reference outputs
for that price grid. The result does not certify the full score or
an accuracy-constrained route choice before GEMM.

## Observer service

| Family | Pilot lanes | Observer scalar products | Products in one selected route across the same group |
| --- | ---: | ---: | ---: |
| ConvNeXt V2 | 0 | 30,720 | 786,432 |
| ConvNeXt V2 | 16 | 227,520 | 786,432 |
| ConvNeXt V2 | 64 | 817,920 | 786,432 |
| Wan | 0 | 41,472 | 1,769,472 |
| Wan | 16 | 483,856 | 1,769,472 |

The observer counts reuse each row's norm and pilot projections
across its edges. A group with \(B\) nodes, \(E\) edges, source
width \(D\) and \(p\) measured lanes pays \((B+E)D\) products for
the source moments, \(BpD\) for pilots and \(Ep\) for combining
pilot outputs. At 2,048 products per tick, sixteen lanes require
at least 112 model ticks per GEMM group and 237 for the Wan pair,
before all other service. Both miss a 64-tick decision window
even in this optimistic product budget. The baseline uses decoded
dense products for one candidate across the group. The station
rates and windows are parameters. Memory, source-cast traffic,
scratch, transform service and device energy are unmeasured.

## Adaptation granularity as a second way to control complexity

Imposing a common route label for all rows in a group makes its
internal error terms unary. Interactions between two distinct
groups add, with their interval endpoints added conservatively.
If the resulting simple quotient graph is a forest, every
possible assignment of signs admits a relabeling to a minimum
cut. The solver structure can therefore be known before observing
any interaction sign. The actual coefficients and quality costs
still need to be established.

At a fixed \(1/64\) relative RMS budget, four of the six GEMM
cohorts admit a cheaper mixed solution than a fixed route in the
3-versus-6 work model with unit adjacency cost. Pairing rows along
one axis gives four route variables arranged as a square. Grouping
rows by their Hamming distance from one corner also gives four
variables, arranged as a path. Two temporal slabs give two
variables and one edge. The placements are fixed before analysis.
The table reports exact budget-feasible work from the archive and
the number of scalar price cases whose cut structure the source
intervals alone certify with zero pilots.

| Adaptation scope | Independent route choices | Single-cut certificates out of 30 | Cohorts beating a fixed route at \(1/64\) |
| --- | ---: | ---: | ---: |
| Individual rows | 8 | 6 | 4 |
| Pairs along one axis | 4 | 7 | 4 |
| Two temporal slabs | 2 | 30 | 1 |
| Four distance slabs | 4 | 30 | 1 |
| Whole cohort | 1 | 30 | 0 |

The four distance slabs include disconnected sets of rows. A
connected grouping has an additional structural limit. For a
connected original graph with \(n\) vertices, \(m\) edges and
edge connectivity \(\kappa\), let \(g\) connected groups have a
tree as their simple quotient. Each tree edge represents a
distinct original cut of size at least \(\kappa\), and the
groups need at least \(n-g\) internal edges to be connected.
Thus \((\kappa-1)(g-1)\le m-n+1\). On the cube,
\(m-n+1=5\) and \(\kappa=3\), so a tree quotient with connected
groups has at most three groups. The four-label path in
the table is a numerical control that can require coordinating
rows outside one connected scheduling group.

In cohort 3, numbered from zero, the distance slabs preserve
work 30, equal to unconstrained row selection at that budget.
The pairs along one axis need 34 and the fixed route needs 48.
In the other three cohorts with a mixed-route advantage, both
forest layouts lose that advantage. This gives a concrete
trade-off between topology-guaranteed solver structure and the
best attainable work under an error budget. The GEMM edges are
diagnostic and the prices are hypothetical. The grouping does
not certify a deployed choice or provide physical timing.

## Reproduction

The final hosted replay verified 1,536 exact interval inclusions,
the dynamically quantized histogram witness, and the archive
checks. The audit ran in 51.76 seconds with 212,392 kB peak
resident memory. Six successful snapshots give the same
overlapping results. The two intermediate failures exposed
a return-shape mismatch in the grouped oracle. The archive
preserves both failure logs and the passing runs. The index
binds 56 source and input files.
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49993372062) · [Evidence index](index.json)
