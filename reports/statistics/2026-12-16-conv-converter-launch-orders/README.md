# Causal ready-first converter launches

Use the [frozen timed convolution traces](../2026-12-16-conv-timed-format-service)
and preserve all masks, conversion jobs, raw release rules,
commit deadlines, retained intervals and return stages.
Only the launch order of ready conversion jobs on the direct
im2col path may change. Winograd keeps its archived schedule.
In this model its converter jobs share the same tile-atomic
release and have uniform service, so an exchange argument
shows that commit-ordered launches are optimal for that path.

The ready-first policy launches the earliest ready conversion.
When it bypasses an older unlaunched job, it leaves one staging
credit available for the older job. The guarded version also
bounds the oldest skipped jobs' earliest raw release using
remaining matrix request durations and minimum first-use bank
read delays. It bypasses only if its initiation interval cannot
directly interfere with those earlier jobs under that bound.
The guard does not prevent other later stalls from credit
occupancy. Commit order and persistent residency stay fixed.

## Results

Each policy is evaluated on 27,648 repeated direct mask and
service settings. Direct service is independent of the two
archived Winograd transform-cost settings, so duplicates along
that parameter are evaluated once.

| Policy | Strict speedup over commit-ordered launch | Strict slowdown | Speculative launch occurred |
| --- | ---: | ---: | ---: |
| Ready-first, one credit reserved | 66 | 525 | 3,072 |
| Guarded ready-first | 171 | 9 | 2,808 |

Both policies have 4,608 settings with at least one pair of
successive converter deadlines whose raw release cuts are
inverted. No setting without such an inversion changes launch
order or timing. At one staging slot both policies reproduce
the baseline, as a bypass cannot leave a free credit.

The largest measured improvement for each policy is two
modeled slots. For the independent numerical mask of positive
SANA capture `["SANA/4", 0, 0, 0, 0, 0, 256]` with warm
source data, latency and initiation interval four, two converter
slots and one matrix slot per issue, ordered launch finishes
at 114 while either bypass policy finishes at 112. The largest
slowdown for either policy is five slots: 121 becomes 126 in
a different SANA mask when latency is eight and interval two.
The relevant extra staging credit was occupied even though
the immediate initiation guard passed. Allowing the faster of
the checked direct policies never reverses a strict Winograd
win against the best original direct mask in the archived grid.

## Verification and scope

The producer advances from event to event and records converter
launches. A separate integer-tick replay reproduces those
launches and latencies and reconstructs the original FIFO
completion. The verifier also enumerates launch permutations
for 161 direct and 43 Winograd plans with up to five conversion
jobs at one fixed service setting. The archived FIFO launch
attains the exact optimum in all these small controls. They
are not targeted to release inversions; the conclusion does
not extend to all archived plans.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49730960327)
preserves every trace outcome, context and alternate policy
witness. The [archive index](index.json) pins inputs and the
original job log. This is a fixed single-tile service model.
The counted slots do not include arbitration logic, extra
crossbar ports, sustained cross-tile contention or physical
energy.
