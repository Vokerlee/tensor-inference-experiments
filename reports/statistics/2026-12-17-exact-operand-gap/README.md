# Exact operand retention under store and decoder constraints

This replay compares keeping a BF16 operand, storing a bit-exact coded
representation between uses, and dropping it for a later read from a
declared backing copy. First and second use times are fixed. The codec
retains source and scratch during encoding. Reconstruction retains the
codes and allocates raw scratch before the result becomes usable.
Scratch may come from the retained-operand capacity or from separate
space. One encoder, decoder and refill lane are available by default.
The cost objective uses model credits, with three credits per codec
action and eight per refill unless a scenario states otherwise.

## Joint resource certificates

For each action the solver records occupancy at every time boundary
and resource lease at every service tick. Adding nonnegative prices
for utilization, minimizing each operand's priced actions
independently, and subtracting the budget at those prices gives a
lower bound on feasible total cost. A bound above the sum of all
per-operand maximum costs proves infeasibility for that action menu.

One three-operand witness requires both exact 256 B packets to remain
compressed at a cut with capacity 1,024 B. Each decoder job can meet
its own deadline, while both would occupy decoder tick 3 in any
schedule that meets the storage limit. Serial decoding has a priced
lower bound of 14 credits against a maximum of six credits for any
selection of actions. Two lanes make the six-credit schedule feasible.
The proof prices live bytes and the common decoder slot at cut 3.

The branch solver agrees with independent selection enumeration on
1,440 capacity controls. For 96 additional price controls, the simple
integer search proves 38 of the 39 infeasibilities. On the 57 feasible
controls, its bound rounded up to integral credits equals the optimum
in 30. The constructive single-cut decoder witness uses explicit
prices. It is independent of the quality of the price search.

## Frozen learned packet sizes and exact retention

Source widths come from the [bit-exact BF16 reconstruction archive](../2026-12-17-causal-operand-refinement).
The convolution cases use the first four prepared packets in each
of 30 LTX-Video im2col and Winograd records. First-use times are
issued in the preserved prepared-release order. A constructed
second pass repeats those packets in the same order, with
zero or three additional ticks between passes. This tests the
retention boundary for possible reuse such as another output panel.
It uses the original numerical packets and a controlled consumer
schedule. The comparison covers 540 cases, with three storage limits,
one- or two-tick decode service and shared or separate scratch.

| Decoder and scratch configuration | im2col cases feasible with codec alone | Winograd cases feasible with codec alone |
| --- | ---: | ---: |
| 1 tick, separate scratch | 62 of 90 | 66 of 90 |
| 2 ticks, separate scratch | 54 of 90 | 56 of 90 |
| 2 ticks, shared scratch | 24 of 90 | 18 of 90 |

The declared backing stream permits refill solutions in all cases.
Using known positive-zero geometry in the exact suffix lowers model
cost in 16 im2col and 18 Winograd cases at the two-tick,
separate-scratch setting compared with coding every literal. In
the shared-scratch setting, those counts are 12 and zero. These
are availability and cost comparisons for the preserved operand
bit patterns. No narrow arithmetic is executed in this replay.

The GEMM retention control uses 48 ConvNeXt V2 tails in groups of
four. It assigns a second use to each tail in the same controlled
panel order. Across 144 settings, the exact INT8 representation
is feasible in 110, versus 72 with the exact INT4 representation
at matched decoding cost. In this grid the 72 feasible INT4
settings use raw retention or refills. The one-tick INT4 decode
control still has 72 feasible cases. Shorter prefixes alone do
not determine the cost of retaining an exact fallback.

## Choice before the precision report

In the two-outcome control, an accepting branch requires the
guarded operand to use its INT8 prefix at the second use. A rejection
requires the original BF16 data. Suffixes can be discarded after
acceptance. Operations begun before the report keep the same
leases across outcomes. The solver pairs options with the same
pre-report history and checks the remaining resources separately
in both outcomes. It minimizes the sum of both branch costs,
with no assigned probability.

A constructed case admits either outcome on its own. Acceptance
needs a prefix prepared by encoding the first operand from time 0.
Rejection needs an exact compact representation of the second
operand encoded from time 1. Both encodes take two ticks. The
single encoder cannot commit to both routes before the report
at time 3. It remains possible to execute the all-exact plan.

The captured GEMM controls reuse only the existing INT8 guard
for the 24 adjacent pairs at relative RMS tolerance 1/64.
They replay two stated outcomes: the captured set of admitting
guards and an all-reject condition. For the 144 profiles, both
branches are individually feasible in 136 cases. A shared
pre-report schedule exists in 87 of those 136. Within 72 of
those 87, imposing the shared history also raises the summed
credit cost above the independent optima. These outcomes
are conditional on the requested narrow execution and the
specified encoding times. They do not measure an inference
acceptance frequency.

## Verification

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49981362850)
binds to `snapshot/exact-operand-gap-v6-20261217` and ten source
or input blobs. The [archive index](index.json) includes a
preliminary run whose paired controls varied scratch capacity,
two failed snapshots caused by a resource-mask construction
error, and the three successful matched snapshots agreeing on
overlapping results. The fixed panel clock, finite action menu
and fixed service cost assumptions define the scope. Physical
latency, energy and model-level quality require other evidence.
