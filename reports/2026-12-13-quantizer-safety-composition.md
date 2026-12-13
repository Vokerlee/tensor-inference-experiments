# Exact local safety composition with internal source correlations

The prescribed three-field composition matched direct numerical enumeration
for all648 atom pairs and72 selected triples. Locked and independently varying
copies have different safety answers even when their marginal levels agree.
This verifies the finite construction below; it does not make uncertainty
observations free or close the earlier global resource-planning gap.

Canonical source: `02aca4853d1ae050c7bd4f5bf7eae9107a6e69bb`.
[First frozen hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49081724267).
[Complete states, products, scalar histories, controls and logs](statistics/2026-12-13-quantizer-safety-composition/README.md).
The [finite-source composition counterfamily](2026-12-13-finite-source-composition.md)
remains separate evidence and is not contradicted by this local result.

## Numerical contract

A query fixes positive and negative integer code bounds and one positive
absolute tolerance. Encoding uses the least range-covering binary scale and
nearest-even rounding. Codes can be symmetric, have even bounds, or use the
signed INT8 range[-128,127]. Clipping and finite exponent exceptions are excluded.

An uncertainty atom is a declared set of source vectors. Values within an atom
can be correlated, including repeated aliases. Separate atoms combine by the
Cartesian product only when their choices can vary independently. This is a
condition on admissible sets, not a probabilistic independence assumption.

For a scalar, its first-failure level is the first binary lattice exponent
where absolute rounding error exceeds the tolerance. A value whose magnitude
is at most tolerance never fails. Nested lattices make the failure predicate
monotone in scale. For a source vector, error exceeds tolerance exactly when
its actual covering level is at least its earliest coordinate failure level.

## Three fields and the candidate merge

For an atom retain:

- c: its largest possible covering level;
- b: its earliest possible coordinate failure level;
- h: whether some admitted source actually violates tolerance.

The third field preserves internal compatibility: the source that attains c
need not be the source that attains b. The zero/empty identity uses minus
infinity for c and plus infinity for b, represented explicitly without native
floating infinities.

For independent atoms L and R, the proposed exact concatenation rule is
max(cL,cR), min(bL,bR), and
hL OR hR OR(cL>=bR) OR(cR>=bL). A failing child stays failing on a coarser scale.
A cross comparison combines an anchor from one atom with a first-failure source
from the other; independence justifies that joint choice. The direct-source
enumerator supplies expected answers rather than using this rule as its oracle.

The general proof remains mathematical work. Generic query-relative complete
abstractions are established; see
[Giacobazzi et al.](https://doi.org/10.1145/333979.333989).
The finite verification does not establish priority for this specialization.

## Complete prescribed check

| Scope | Checked coverage |
|---|---:|
| Atom/query cases / explicit states | 72 / 184 |
| Pair cases / complete Cartesian states | 648 / 4,232 |
| Triple cases / complete Cartesian states | 72 / 712 |
| Permutation/parenthesization results | 864 |
| Zero/empty identity cases | 72 |
| Known-point strong baselines | 40 |
| Query-type rejections | 3 |
| Deliberate corruptions rejected | 4 |

Nine fixtures exercise a three-value source, fixed values, both signs, zero,
locked copies and independent copies. Eight query configurations cover three
symmetric code bounds, the signed INT8 codebook and two tolerances. Every pair
is checked; nine prescribed triples per query use all six block permutations
and both merge orders. All source products are retained, not sampled.

Eight semantic tests and the independent audit passed on the first frozen run.
The auditor imported no candidate helper, producer, earlier quantizer or oracle.
It checked literal rational nearest-even codes and independently enumerated
first-failure grid histories. The merge ledger declares two extrema, two cross
comparisons and three Boolean ORs. Query validation, field storage and atom
preparation are separate; these counts are not physical cycles.

## What the controls distinguish

At symmetric q127 and tolerance3/8, let V vary over{63.25,63.5,63.75}. Its
descriptor is(0,0,false). Fixed63.5 has(-1,0,false); adjoining1/2 distinguishes
their safety, so b and h alone do not retain all context answers. Fixed63.75
has(0,7,false); adjoining64 distinguishes it from V, so c and h alone also
lose a context answer.

Locked copies(z,z) retain(0,0,false), whereas independently chosen pairs from
V have(0,0,true): the admitted pair(63.5,63.75) selects scale1 and incurs error1/2.
Marginal c and b therefore do not replace the internal compatibility field.
Treating a locked alias as an independent copy produces a conservative false
alarm. The merge does not infer aliases or prove independence automatically.
Overlapping convolution gathers require an appropriate correlated atom or a
paid relation-aware representation.

For an actual fixed source, h is simply(c>=b). All40 point baselines confirm
that the third field is redundant there. Component necessity concerns the
declared uncertain-source descriptor family, not a tight bit-space theorem.
Changing a code bound or tolerance changes the query type; incompatible merges
are explicitly rejected.

## Remaining value and cost obligations

The implementation prepares atom fields by enumerating their admitted sources.
That is useful as a diagnostic reference and may be expensive. A short merge
does not establish an inexpensive hardware observer. The next question is how
to obtain useful atoms and their fields with justified source contracts and
less paid work than strong direct quantize/error or fixed-tolerance baselines.

Exact local safety does not determine the exact worst cost of an adaptive plan
over overlapping actions. The previous finite-source counterfamily preserves
that distinction. Late tolerances, arbitrary gathers, correlated choices across
atoms, controller history, source-dependent prices, physical memory service
and final neural quality need their own contracts. There is no full GEMM,
native integer ISA or target-energy claim in this campaign.
