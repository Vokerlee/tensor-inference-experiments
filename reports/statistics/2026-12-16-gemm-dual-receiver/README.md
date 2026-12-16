# One rounded GEMM feeding two RMS receivers

The earlier [observation-order experiment](../2026-12-16-gemm-rms-observation-order/README.md)
used one numerical credit. Here a shared rounded GEMM feeds
two RMS-normalized branches with different unchanged residuals.
Each branch has its own accuracy bound. The same issue is
allowed only when both bounds hold at the point of commitment.
The branch pipelines have distinct vector services and share
the result link. A result frame can be reused after both
branches have returned their outputs.

The four comparisons use the same charged observer service.
Fixed-order admission acquires statistics in tile order.
The reordering policy permutes full independent tiles and
restores each row's logical identity. The early observation
policy keeps the original GEMM order and can scan a future
wide or narrow tile. It pays for a second read and holds one
ordinary raw staging slot while collecting statistics. The
terminal oracle checks final accuracy without requiring the
information to be available before each commitment.

## A conflict between individually feasible orders

The planted control has two problematic narrow tiles. One
receiver's reference vectors are `[128, 0, 0, 0]` and the
other's are `[0, 128, 0, 0]` in exact lattice units. The
shared perturbation from narrowing all tiles is
`[1, 1, 0, 0]`. At tolerance 1 / 64 and with regularizer
mass 8, either receiver can afford both narrow actions, but
each needs a different tile's observation before allowing the
other tile's issue. Every full-tile order fails the joint
prefix check if both problematic tiles are narrowed. A separate
early read of tile 2 makes the required reference credit
available before tile 1 issues.

| Resident result frames | Fixed causal order | Best causal full-tile order | Causal early observation | Terminal oracle |
| --- | ---: | ---: | ---: | ---: |
| 1 | 242 | 240 | 232 | 232 |
| 2 | 168 | 168 | 160 | 160 |

These are model ticks per group. Both link calendars have
the same values in this control. Each is an attained period
equal to the exact lower bound over its declared menu.
The faster full-tile order uses a different precision mask.
The early observation enables all four narrow issues.

## Captured input cohorts

The sixteen SANA and LTX cohorts use opposite unchanged
residuals on their two receiving branches. None of the
tested masks has two nonempty but disjoint sets of feasible
single-receiver orders. The planted conflict establishes a
possibility for the model. The captured cohort results
quantify the separate benefit of moving information earlier.

| Code width | Full-tile reorder strictly faster than fixed causal menu | Early observation strictly faster than fixed causal menu |
| --- | ---: | ---: |
| 4-bit | 6 / 64 | 4 / 64 |
| 8-bit | 6 / 64 | 0 / 64 |

For the positive-filter LTX-256 cohort at 4 bits, one result
frame and `FFFFR`, both policies reduce the joint causal
period from 266 to 258. Here moving the fourth tile's
observation is sufficient for both receivers. With two result
frames the same comparison is 192 versus 184. The saved
input cohorts are used to enumerate schedules with known
data. Causal certification verifies the information available
at issue for each accepted schedule.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49789939438)
checks 990 exact visible receiver tests, 1,090 timed graphs
and 657,134 original edges. Lower-bound pruning required
replay of only 36 timing graphs. The auditor verifies 72
repeating schedules and checks that every reported menu
optimum meets its lower bound. The [archive index](index.json)
records the source and evidence hashes. The study assumes
resident source data, fixed service rates and exact receiver
arithmetic. It does not measure chip time or energy.
