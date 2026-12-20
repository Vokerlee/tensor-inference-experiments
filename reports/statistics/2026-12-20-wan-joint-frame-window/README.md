# Joint exact placement at overlapping Wan windows

The [temporal window replay](../2026-12-20-wan-window-reader-calendar/README.md)
schedules two adjacent Winograd tiles with fixed frame arrivals.
The [transfer insertion audit](../2026-12-20-transfer-insertion-windows/README.md)
found a small coupled scheduling example without a common barrier.
This test asks whether decisions to retain or move individual
frames can be separated on the archived convolution geometry.

## Matched model

Reuse the six already verified capture spans and their exact
packed sizes. Emitting a frame to backing or encoding it
reversibly preserves the BF16 values consumed by each tile. Preserve both inverse orders and their
consumers. The model still serializes operations across the
fixed 640-tick intake starts. Compare the archived settings
with 128 B/tick local reads and 12 KiB, and 32 B/tick reads
and 16 KiB.

A selected frame can remain raw, pack while live, spill while
live, or land directly in backing. For a requested placement,
the search considers all legal retiming and reader orders at
the original capacity. If a placement includes packing or an
explicit spill, the last reader cannot proceed until that
operation has occurred. Model costs, the bounded staging area
and the arithmetic remain common to the cases. First reproduce
the unconstrained backing-only and mixed schedules from the
archive.

Start at the exact backing-only placement. Give each proposed
single-frame change its own best legal retiming. Keep taking a
strictly better witness until the single-frame search stops.
Then enumerate every change to two distinct frames from that
point. Compare times first and use backing traffic and peak
bytes of the returned witness to break ties. The original
state search minimizes completion. The secondary metrics refer
to the selected witnesses at that optimum time.

Before the paired search, record whether two frames share a
reader, overlap in their live windows, or stay live across the
same mandatory intake. The windows are
measured on the final single-frame witness. They are a
prediction about which pairs are worth checking, rather than
a bound over schedules that can move last reads.

Replay the selected witnesses with contiguous physical
addresses. Raw frames and result vectors start on 512 B
boundaries. Packed frames start on a 32 B boundary. Retain the
1024 B scratch and pay both addresses during out-of-place
packing. A result can inherit a parent's address after its
last reader. The address search returns separate feasible,
infeasible or unresolved labels.

## Restricting the joint search

In the second pass, connect two frame decisions when they share
a reader or their live intervals contain the same mandatory
intake on the single-frame witness. Use connected triples in
that graph as candidates. Compare with the candidate sets formed
by either edge criterion separately. The union is motivated by
two constraints. A reader can require both operands during one
dispatch, and unrelated readers can keep operands resident at
the same intake. Construction of the screen used
the first replay on these archives, so evaluation of the rule is retrospective.

The rule filters eligible combinations. The constrained scheduler
and the address assignment must establish feasibility and any
gain for the selected placements. Claims about discarded triples
or broader groups need a separate comparison.

## Results

No pair of frame choices improves the result after the one-frame
search on any of the twelve comparisons. The joint triple search
reproduces the faster or lower-traffic archived witness in six
comparisons. The less compressible three spans show no gain from
grouped placement at either budget.

| Local read | Arena | One-frame result on the three more compressible spans | Connected triple | Backing traffic, before → after |
| ---: | ---: | ---: | ---: | ---: |
| 128 B/tick | 12 KiB | 3,445 ticks | 3,445 ticks | 23,040 → 9,216 B |
| 32 B/tick | 16 KiB | 5,146–5,148 ticks | 4,592 ticks | 32,256 → 9,216 B |

The 12 KiB route jointly changes frames 0, 1 and 2. At 16 KiB it
jointly changes frames 0, 2 and 3. Frames 0 and 2 share a reader
and frames 2 and 3 are live at a common intake. The three form a connected triple only when both relations
are used.
Combining the relations tests 11 or 12 of the 20 possible
triples, depending on the setting. The better witnesses have
explicit contiguous address assignments at the same arena
limits. The timing result follows from a joint static layout
and serial issue schedule, with no change to Winograd rounding.
A causal predictor of future packed sizes remains open.

For the first 16 KiB span, changing frame 2 from direct backing
to local packing is infeasible on its own and remains infeasible
when combined with either of the other two changes. Changing
all three is feasible. The exact scheduler has already tried
all legal reader orders for each of those proper subsets. This
identifies a storage interaction beyond the effect of picking an
unlucky single-frame schedule.

In a selected 16 KiB witness the first frame starts encoding at
tick 144, while the two later frames in the group finish landing
at 1,424 and 2,064. The first decision in this witness precedes those observations. A separate deadline analysis
would be needed to decide whether that decision can be delayed
without losing the gain.

## Reproduction

Run `python3 scripts/wan_joint_frame_window.py --triples --output /tmp/wan-joint-window.json`.
The [pair comparison](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50589917371)
and [connected-triple run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50590170468)
use the archived finite service model. The [fixed-intake replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50590434791)
checks the same plans using actual starts from the fixed arrival
cadence. It reproduces the selected placements, finish times
and addresses. The combined [result](result.json.gz) uses
`snapshot/wan-joint-frame-window-20261220`. Timing conclusions
apply to the serial task model and local Winograd cut.
