# Exact prefetch bounds before two operand decisions

The [shared-prefix experiment](../2026-12-16-causal-prefetch-prefix/README.md)
used one weight panel common to two alternative lowerings. Here
each final context demands its own pair of independently
addressed left and right operand payloads. Each payload takes
one 256-byte transfer. The controller loads a common prefix,
learns the remaining group of requests, can then make a
group-dependent set of transfers, and finally learns the
requested pair. One link slot is left after the last report.
Payloads are available from the beginning and can be retained
through both reports. The request groups are controlled finite
instances. They do not model request frequencies or arbitration
from a captured network.

## What makes a prefix feasible

Within each group, erase all requests hit by the common prefix.
The remaining requests must be covered by the middle transfers,
since a pair absent after those transfers would need two final
slots. For a typed left and right demand graph, the minimum
middle count is the residual maximum matching size. If that
exceeds the middle budget, a set of disjoint remaining requests
certifies failure of the prefix. The solver searches by branching
on their endpoints. Its positive witness is a common prefix and
a feasible middle cover for each group. Its negative witness at
the preceding budget rules out every branch.

With one report this typed problem is bipartite vertex cover.
With two reports it is NP-complete even if every right payload
has just one left neighbor and every group contains two disjoint
requests. For any graph, create one left payload per vertex and
one group per edge. Each group presents a demand for either
endpoint with a private right payload. With one middle transfer,
the prefix must hit at least one of the group's two requests.
Replacing a chosen private right by its left neighbor can only
help. The original graph's vertex-cover size is therefore
exactly the minimum common prefix size. The graph of physical
left–right requests is a forest of stars in this construction.

The same condition gives an exact interval case. When every
right has a single left neighbor and every group contains a
contiguous range of left addresses, a group of size (m) with
(q) middle slots needs at least (m-q) early left operands
from its range. Prefix counts form integer difference
constraints. A minimum-cardinality prefix can be obtained
from longest distances in that constraint graph. A path whose
weight equals the chosen count proves optimality. This preserves
the joint requirement across the overlapping intervals.

## Independent checks

| Family | Cases | Verification |
| --- | ---: | --- |
| Typed 3×3 demand graphs and three partitions | 4,608 | Exhaustive causal search and 9,700 rejection-tree nodes |
| Star-forest reductions from five-vertex graphs | 1,024 | Exact cover counts, with unrestricted address search on 176 cases |
| Small interval quotas | 595 | Exhaustive selection and path witnesses |
| Interval streams of 128 operands | 45 | Independent rightmost-fill rule and path witnesses |

With positive middle capacity, learning the group before spending
that capacity reduces the required common prefix in 1,204
settings relative to receiving the report only at the end.
In 764 settings the largest requirement computed for groups
in isolation underestimates the true common prefix. For the
five-vertex complete source graph, each isolated group needs one
early operand. The common prefix needs four even though the
typed demand graph is a star forest.

In the 128-operand control with nine-address windows and quotas
alternating between eight and one, the largest isolated quota is
eight. The exact common prefix is 111. This is a deterministic
address-coverage result for that instance. Applying the interval
solver to an accelerator requires verifying both the contiguous
left windows and the single-neighbor property of the right
payloads, and obtaining the link budgets from a legal service
schedule.

The [hosted verifier](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49823628886)
checks the exact address cases and certificates. The
[archive index](index.json) binds the implementation and full
replay. Counts represent predecision payload transfers under
the stated availability and storage model. Network accuracy,
physical runtime and energy are outside the experiment.
