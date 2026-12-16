# Exact converter launch optima for release-inverted traces

The [ready-first comparison](../2026-12-16-conv-converter-launch-orders)
included exact small controls that lacked useful release
inversions. This experiment targets the archived direct plans
with an inversion in raw release cuts and at most 13 conversion
jobs. Identical direct plans within a tile are counted once.
The two selected settings have warm reads, two staging credits,
one slot per matrix issue, and converter latency/initiation
interval 4/4 or 8/2. Keep the matrix, commit and acquisition
orders, capacity, original certified precision masks, scale
residency and receiver unchanged.

For a proposed launch permutation, launch position k cannot
consume a staging slot until commit k−H has returned its credit
when k is at least H. Equivalently, job j must launch no later
than position j+H−1. Use this necessary bound to enumerate
potential orders in reverse. Exact timing for each resulting
order uses a dependency graph with physical raw release,
converter launch, ordered commit, matrix and vector stage
dependencies. A graph may still be infeasible because a
future release cannot occur while an older commit waits.
An independent forward enumeration and event replay check the
entire candidate set again.

## Results

The 100 trace/rate pairs have 83,840 credit-compatible
permutations, of which 2,782 have feasible event schedules.

| Comparator | Exact optimum strictly earlier | Comparator attains exact optimum |
| --- | ---: | ---: |
| Commit-ordered launch | 34 | 66 |
| Ready-first with reserved credit | 37 | 63 |
| Guarded ready-first | 28 | 72 |

The exact optimum is earlier than both causal bypass policies
in 28 settings. The largest gain over commit order is two
modeled slots. For a positive SANA case with 13 conversion
jobs, latency and initiation interval four, the exact schedule
finishes at 112 versus 114 for commit order. Both causal
policies attain 112. Only nine of its 4,096 credit-compatible
orders are feasible. In a separate positive SANA case with
latency eight and interval two, commit order already attains
the optimum of 121. Both causal policies finish at 126.

This isolates the remaining potential within fixed masks,
fixed consumption/commit order, raw acquisition, two converter
credits, and the two stated timing regimes. It does not bound
what could be gained by changing the precision mask, the
residence policy, tile overlap, bank ordering or the converter
service model. No physical target timing or energy is measured.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49731516365)
independently checked every feasible or infeasible order in
the declared subset, and reproduced each optimal witness.
See the [archive index](index.json) for the frozen inputs,
source and original compressed log.
