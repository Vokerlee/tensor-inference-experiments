# What the late-format carrier can guarantee after normalization

The [bounded hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49696596995) reuses the 72 captured row/policy cases and six stress cases of the count-conditioned correction study. At each ambiguous coordinate it substitutes one of two exactly BF16-representable values at the original scale. Both values preserve the same exact base queries, merged carrier state and emitted approximate INT4 code. They differ in the ideal same-scale INT4 code. Both original K256 scales remain valid and unchanged under any combination of the substitutions. Other coordinates remain at their captured values. Thus the relevant output family is reachable under a single transmitted state and one fixed receiving matrix.

## Exact decisions for small ambiguity masks

The 53 cases with empty masks have unique outputs and pass. The other 19 have 117 reachable ideal INT4 output vertices in total. The audit checks all vertices and the 224 positional-refinement fibers, including those with no remaining ambiguity. The cosine comparison uses normalized reference outputs outside the defined clamp.

| Cosine threshold | Raw output valid for every vertex | Mask midpoint valid for every vertex | Some direction certified | Every direction excluded | Total extra positional bits, exact minimum |
|---|---:|---:|---:|---:|---:|
| 65535/65536 | 0 | 0 | 0 | 19 | 28 |
| 4095/4096 | 0 | 2 | 2 | 17 | 24 |
| 1023/1024 | 2 | 17 | 17 | 2 | 2 |
| 399/401 | 18 | 19 | 19 | 0 | 0 |
| 143/145 | 19 | 19 | 19 | 0 | 0 |

Counts are out of the 19 nonempty sparse cases. Candidate directions are checked by exact dot products on every reachable vertex. Impossibility follows when two normalized references from the same state have cosine below `2*tau² - 1`. An independently bounded convex combination is also checked; all exclusions in this cohort are already proved by pairs. The exact positional minimum follows because the requisite number of exact coordinate disclosures has a certificate for every resulting fiber, and each smaller subset leaves an incompatible pair. For example, at 1023/1024 the earlier enclosing-ball guard certified 13 mask midpoints, while direct vertex checks certify 17. The last two cases require one extra positional bit each.

## Constructed dense ambiguity

For the separate stress cases, the directional search produces 193 or 194 legal corner candidates per case. The audited pairwise-separated subset certifies a lower bound on the number of additional fixed bits of arbitrary side information. It is a witness, not a maximum-packing claim. The following entries are the three packing sizes for each stress family and threshold.

| Cosine threshold | Quarter-occupancy masks | Dense masks |
|---|---|---|
| 65535/65536 | 194, 194, 194 | 194, 194, 193 |
| 4095/4096 | 193, 193, 193 | 193, 193, 193 |
| 1023/1024 | 191, 190, 146 | 193, 193, 186 |
| 399/401 | 3, 4, 4 | 29, 11, 8 |
| 143/145 | 1, 1, 2 | 2, 2, 2 |

At 1023/1024 all six stress cases force at least eight additional bits. At 399/401 the witnesses force two bits in every quarter-occupancy case and three to five bits in the dense family. The lower bound is independent of how a correction from the original carrier state is computed. A packing of size one gives no impossibility conclusion.

The sparse feasibility search and dense packing construction run offline. The exact bit minima are for fixed-position disclosures only; the dense bit bounds allow arbitrary encoders. No count-tail implementation, neural network trajectory, or hardware timing is evaluated here. The audit rejects four corruptions, and the [index](index.json) contains all input identities, proof vectors and witness masks.
