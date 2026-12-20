# Exact rank selection at a bounded packet service

The [one-slot rank replay](../2026-12-20-topk-feedback/README.md) reduces
FP32 comparisons by refining coarse ties after the input completes.
This comparison asks when the change affects the receiver deadline.
Its two classifier cohorts reuse the same 300 rows. A separate gallery
test uses 100 recognition queries against 2,000 frozen normalized
descriptors from the [task receiver archive](../2026-12-20-attention-task-receiver/README.md).

## Packet, receiver and competing schedules

All policies see up to 128 consecutive FP32 scores in a packet. Two
disjoint supports are the even and odd score indices. The later reader
may request one support or all scores; the selected request determines
which exact list is finalized. These supports and the narrow reader
are controlled fixtures, not a feature of the captured models.
The classifier uses the earlier INT8 scale 1/4. The gallery applies
a fixed step 1/128 from the known cosine-score range. Gallery reuse
computes cosine scores in FP64, casts them to the FP32 selector input, checks
the original gallery and shard hashes, and checks the resulting
ordered neighbors and class votes against the archive. Every scheduled
path has its exact output indices and FP32 score bits rechecked.

- **Eager lane** keeps a code-first exact heap per support while the
  packet is processed.
- **Eager packet** uses the available input packet and the current exact
  per-support lists. It first discards codes below the new cutoff, then
  selects the exact top five from the survivors. It only commits the
  new retained records. This is a fixed packet policy allowed for the
  same input storage as the other policies.
- **Bounded deferred** uses the preceding 256 B policy with exact
  code-first fallback. The trigger charges a read and up to one heap
  write per retained record and serializes the counted rebuild
  comparisons. All three choose the post-reveal result from just the
  requested list or the union. The code-first post-reveal comparator
  is identical.

The timing comparison grants the faster of the two eager choices per
row as an optimistic fixed-policy envelope. Hardware can choose a
stream or packet implementation statically, but cannot select that
envelope with hindsight. This deliberately strengthens the control.

## Service assumptions

The shared resources are a 512 B input packet reservation, a 256 B
selection allocation and one narrow write per packet. The input buffer
is reused only after service. A stallable source can hold its next
packet; the nonstalling comparison requires every packet's service to
fit in the selected source interval. The last packet may release its
result as soon as its service ends. There is no queue of incoming
packets and no simultaneous storage of their full FP32 outputs.

The scenario records the code lanes served per tick, the compact
selection entries served per tick, and whether selection writes and
the mandatory narrow write use the same service. Selection entries
are 6 B. FP32 comparison service is one tick per comparison per
support, either on one shared comparator or on two independent
comparators. Post-reveal comparison uses one comparator. The ledgers
also charge selection reads and one delivery beat after the reveal.
The slow-source control leaves room to perform more comparisons as
scores arrive. Both within-packet overlap and sequential service are
hypothetical. The stated code throughput is an effective rate for the
integer metadata update of each policy. This model does not derive that
rate from circuits or quantify the wiring and port arbitration needed
to achieve it. It does not infer a native GEMM packet calendar from
the score dumps.

## Completion through the global query

Counts below are rows on which the bounded policy finishes earlier than
the fixed-policy envelope when stalls are allowed. The pace counts require
no backpressure on any packet. All cases retain the exact receiver contract.

| Packet/selector profile | Classifier earlier | Gallery earlier | Classifier keeps pace, eager envelope / bounded | Gallery keeps pace, eager envelope / bounded |
|---|---:|---:|---:|---:|
| 2 ticks, shared service, 1 comparator, serialized | 289/300 | 100/100 | 0 / 0 | 0 / 0 |
| 2 ticks, split service, 2 comparators, overlap | 265/300 | 58/100 | 1 / 0 | 3 / 0 |
| 24 ticks, split service, 2 comparators, overlap | 51/300 | 10/100 | 287 / 283 | 100 / 100 |
| 48 ticks, split service, 2 comparators, overlap | 28/300 | 10/100 | 300 / 285 | 100 / 100 |

In the 24-tick profile, among rows where both could keep pace, the
bounded selector finishes sooner on 42 classifier rows and 10 gallery
queries. It restores the source pace on 10 classifier rows where both
eager implementations stall, while 14 other classifier rows keep pace
with an eager implementation alone. With stalls allowed, its classifier
delta ranges from a saving of 10 ticks to a penalty of 46. The gallery
delta ranges from a saving of 2 to a penalty of 15. The workload and
resources therefore both change which policy is preferable.

When the scores all occupy one cell, the bounded selector retains the
exact answer but loses to the eager lane stream. In the tight split
profile its global request takes 1,943 versus 1,898 model ticks on
the 1,000-score fixture and 3,821 versus 3,776 on the 2,000-score
fixture. The 45-tick difference bills the rebuild in the arrival
phase. Both schedules backpressure the flat source. The byte limit is
a storage guarantee; it does not guarantee a completion deadline.

This evidence favors testing deferred refinement where a source can
stall and a narrow shared score stream already exists. At the fastest
declared nonstalling boundary, a smaller comparison count does not
supply the missing ingress service. At the paced boundary most
gallery responses and most classifier responses do not improve
with deferred refinement. A real mapped accelerator comparison would
need the output cadence, the actual code and FP32 comparator issue
rates and, if retained, a priced buffer that absorbs ready data
without borrowing another producer port.

## Reproduction

[Hosted replay 50649439351](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50649439351)
uses [snapshot/topk-feedback-transfer-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/6630abb36d6020326f5c27d813cc38355e5f748c).
See the [100 classifier rows](rows-100.json.gz),
[200 classifier rows](rows-200.json.gz) and [gallery queries](rows-gallery.json.gz).
Each report contains the packet traces, the matched tail costs, the
16 service profiles for each of the three requests, and the flat fixture.

```sh
python3 scripts/topk_feedback_calendar.py --capture \
    reports/statistics/2026-12-04-spatial-precision/results/spatial-pot100-20261204/native.npz \
    --output /tmp/topk-calendar-100.json
python3 scripts/topk_feedback_calendar.py --capture \
    reports/statistics/2026-12-04-spatial-odd-model-controls/results/spatial-direct-odd200-20261204/native.npz \
    --output /tmp/topk-calendar-200.json
python3 scripts/topk_feedback_calendar.py --gallery --output /tmp/topk-calendar-gallery.json
```
