# Convolution source service under bounded retention

This experiment compares four fixed source-request orders for the same
dense stride-one 3×3 convolution. Implicit im2col packs all nine taps,
packs each row of three taps, or packs each tap separately. A Winograd
F(2,3) schedule requests the sources of each transform coordinate. The
same row-major producer supplies all four paths. The 4×4 and 6×6
source regions use 64 or 160 channels and reduction width 128 or 256.
Eight abstract banks each serve a 32-value word per read. The controls
change the layout and whether a write excludes a read on its bank.
The source representation is held fixed across the width controls.

Every word is read once and can bypass retention if it is delivered at
its last use. For each request order and uniform issue gap of 1, 2 or
3 slots, the solver enumerates launch times. The schedule matches reads
as late as possible, giving the minimum peak live source words at that
launch and pace. Only strict improvements in peak live words at a
later launch enter the frontier. The enumeration stops once all reads
can fit after the last write. Any further delay just translates a
no-write suffix schedule and gives no new capacity point. The auditor
rebuilds the traces from indexing formulas and processes jobs in
decreasing release order, placing each in its latest free slot. It
also checks 1,158 sampled suffix ranks using forward earliest-deadline
matching. The two methods agree across 384 frontiers and 18,048
launch candidates.

## Outcomes

Without a retention cap, packed im2col ends earlier in 8 of 32 settings,
ties in 2 and ends later in 22. Row-grouped im2col ends earlier in 8 and
later in 24, and tap-isolated im2col ends later in all 32. The tested
capacity grid of 12, 24, 36 and 64 words eliminates some matched choices
without reversing a strict winner among the cases still feasible for
both. Lower issue demand never gives a strictly worse best last-issue
time in this specific grid, although an issue lead can become a tie.

For example, the 6×6 region with 64 channels, width 256, rotated layout
and a shared read/write port gives the following schedules at unit gap.

| Lowering | Issues | Launch | Last source issue | Peak retained words |
| --- | ---: | ---: | ---: | ---: |
| Packed im2col | 48 | 15 | 62 | 29 |
| Packed im2col at a 28-word budget | 48 | 18 | 65 | 28 |
| Row-grouped im2col | 48 | 15 | 62 | 29 |
| Tap-isolated im2col | 144 | 9 | 152 | 28 |
| Winograd | 64 | 17 | 80 | 28 |

The 28-word control is read from the full frontier. It delays packed
im2col by three slots and preserves its lead over Winograd. At 160
channels and width 128 in the same 6×6 layout, both packed and row-grouped
im2col require 192 issues. Row grouping moves the last issue from 210 to
209 by changing first-use deadlines. Winograd finishes its source
requests at 153 here. At 64 channels and width 128 with a 4×4 patch, the
separate read/write control has 20 packed im2col issues and 16 Winograd
issues, yet each ends at 27. Startup absorbs the difference.

These are source-bank and retained-source results within the specified
uniform-pace family. Transform arithmetic, prepared operand queues,
weights, matrix timing, output traffic, numerical accuracy and energy
are outside this experiment. Graded restrictions on use of the buffer
and the full pipeline require separate accounting.

The [hosted verification](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49765425028)
and [archive index](index.json) preserve the full frontiers and the
independent audit.
