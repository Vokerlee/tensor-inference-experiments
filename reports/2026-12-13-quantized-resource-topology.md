# Shared source topology changes the difficulty of a resource observation

The frozen finite check confirms a numerical construction in which every local
quantizer is simple, while the exact maximum cumulative fallback count follows
a graph Max-Cut objective. A weaker strict comparison is certified by ordinary
two-colouring. The result concerns specified finite resource scores; it is not
a neural optimization, hardware energy result or a new general hardness theorem.

[Complete evidence](statistics/2026-12-13-quantized-resource-topology/README.md),
[successful first run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49094580985).
Canonical source `89a1abe4f4bf352a6e80cf78db5219a114399dbc`; eight tests passed.

## Numerical actions and the actual question

Independent source coordinates each range over the three consecutive BF16
values 63.25, 63.5 and 63.75. Every low-mode quantizer uses symmetric codes
from -127 to 127, the least covering binary step, nearest-even rounding and
maximum absolute error budget 3/8. A failed low test selects an identity fallback.
Scales and decoded values are ideal, without finite instruction exceptions.

For each edge connecting source coordinates i and j, two actions are mandatory:
one quantizes `(1/2, z_i, z_j)`, the other `(64, z_i, z_j)`. Both consume the
same actual endpoint values. The first fails exactly when at least one endpoint
is 63.75; the second when at least one endpoint is 63.5. All 108 local encodings
over the six possible pairs and nine endpoint assignments are retained.

The observation is the sum of fallback bits across this finite stateless region.
It permits different modes and decoded tensors. This deliberately differs from
the [previous exact joint mode/data query](2026-12-13-quantized-observation-fibres.md),
whose tighter native error bounds gave no additional certificates.

## Complete graph results and a cheaper comparison query

All 75 labelled simple graphs on one through four vertices are included, with
all 5,421 three-valued source assignments and all 1,098 binary cut assignments.
Replacing a source value 63.25 by 63.5 cannot decrease the fallback count.
On the remaining two values, an edge contributes one fallback when its endpoints
agree and two when they differ. Every retained graph therefore satisfies:

`maximum fallbacks = edge count + maximum cut size`.

The independent auditor forms all actual action images and checks this identity.
All-failure sources exist exactly for the bipartite graphs in this domain.
The 24 nonbipartite graphs necessarily leave at least one action in low mode.
The general reduction and its complexity consequence require the mathematical
argument; enumerating small graphs does not prove NP-hardness.

For the explicit comparison, low action price is 1, fallback adds 1 and adaptive
policy overhead is 1/2. The competing policy always uses fallback. Every actual
source row retains the adaptive-minus-fixed score. For each nonbipartite graph,
the upper bound is at most -1/2, so the adaptive policy has smaller declared
score for every source without identifying individual modes or decoded data.
This bound uses two-colouring rather than an exact Max-Cut computation.

The real source value 63.5625 makes both action types fail. It is binary32
representable but excluded from the BF16 interval. Consequently the real-hull
upper count is twice the edge count for every graph. It remains safe and, for
this construction, is at most 4/3 of the exact native worst fallback count.
All nonempty retained graphs satisfy that inequality. A generic cost-analysis
inapproximability result cannot be imported into this restricted family.

## Nested groups and sharp premise controls

A separate complete domain covers all 15 nonempty scopes of four coordinates
and all 81 source states. Among all 32,768 scope-family candidates, every one
of the 832 laminar families is retained. Here laminar means that two scopes
are disjoint or one contains the other. The quantizer and tolerance are common.

For each family, a supplied failing local witness is selected for each minimal
possibly failing scope, then those disjoint witnesses are spliced. Literal
replay confirms that the result simultaneously realizes every possible failure.
All 67,392 actual source/family fallback counts are preserved. Witness acquisition
comes from the complete local tables in this diagnostic; it is not a cheap
runtime bound provider. General arbitrary-source and typed-hierarchy proofs are
outside this finite fixture.

Three controls prevent overextending that result:

- Nested scopes with a more precise parent can have opposite failure sets:
  q63 on z=127/127.5/128 versus q127 on `(1,z)`, at tolerance 3/4.
- Disjoint singleton scopes on a correlated two-point source cannot combine
  their failing witnesses; the Cartesian completion can.
- Two windows `(1/2,z)` and `(z,64)` admit at most one fallback when z is shared.
  Replacing it by two independently chosen copies permits two. Equal local
  intervals do not justify cloning an activation copied into different buffers.

Thus a physical tiling hierarchy does not by itself establish the required
source independence or logical grouping. This is relevant to gathers such as
im2col, without asserting that measured convolutions exhibit these value bands.

## Acquisition, hardware and prior-work boundaries

The source-word enclosure is SUPPLIED. Deriving it from an unknown GEMM, preserving
shared ancestry, constructing a graph and carrying a continuation relation are
additional validation work. The target policy overhead of 1/2 is a declared
score term and is distinct from that validation cost. This region has no later
consumer or hidden persistent state; a full network needs additional obligations.

Integer code payload is not automatically an array transaction. The current
256-byte LHS interface uses BF16 K128/N128 or FP8 K256/N128 and returns 128 FP32
values. Uniform integer codes here are not native FP8. No smaller M limit,
RHS port, integer instruction, legal packing or saved physical transfer is assumed.
RHS/results, conversion, metadata, buffering and shared argument memory remain
outside this partial score. There is no target energy or speed measurement.

[Existing worst-case dynamic-energy analysis](https://arxiv.org/html/1603.02580v3)
already embeds satisfiability in data-dependent switching on fixed traces.
[Static/adjustable equivalence](https://doi.org/10.1007/s10107-017-1166-z)
already has explicit uncertainty premises, and
[unweighted Max-Cut hardness](https://doi.org/10.1016/0304-3975(76)90059-1)
is classical. The specific numerical encoding, grouping restrictions and
observation distinction need their own arguments; established apparatus does
not by itself settle their scientific priority or practical value.

Hosted tests used 0.06 user CPU / 1.36 wall seconds and 17,412 KiB maximum RSS;
the producer used 0.29 / 0.68 seconds and 27,648 KiB; the independent audit used
0.18 / 0.19 seconds and 24,812 KiB. These are verification resources only.
All four corruptions were rejected and all five forbidden-import checks were
false. No local numerical execution, model download, engine edit or old evidence
replacement occurred.
