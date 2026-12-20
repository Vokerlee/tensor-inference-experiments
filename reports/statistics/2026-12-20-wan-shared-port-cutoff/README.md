# Fixed-ingress Wan deadline with pausable shared-bank reads

The [striped ingress comparison](../2026-12-20-wan-striped-ingress/README.md)
found a two-beat gather witness for Winograd at 14.25 KiB and 3,394
model ticks. Its fully conflicting control required each source read
in a dispatch to be contiguous. This test fixes the same capacity and
output deadline and gives the shared-bank control a stronger option.
It can pause a source read at any 128 B boundary through a mandatory
write and resume with the original byte order. It retains the serial
compute and result schedule within each dispatch. The pausable control
gets a free progress pointer and uses the existing source-read
destination while paused. This favors the shared-bank option and adds
no duplicate storage to its budget.

## Model and test

Keep the six archived spans, the same ordered fixed writes, the
same source dependencies and arithmetic, and the same FP32 feedback
charges. All incoming portions occupy memory from the beginning of
their prescribed write. The state records completed portions of each
matrix or vector stage. At each state enumerate all ready operations
and all allowed contiguous ranges of portions for each operation.
Find the earliest completion of its source read from the available
ticks, either as a contiguous interval or as ordered resumable beats.
Reserve existing outputs and the new activation space through the end
of the dispatch. As the prefix of external writes only grows during an
otherwise unchanged dispatch, later starts of the same dispatch cannot
reduce its capacity requirement. Keep the earliest arrival at each state.
The model retains predecessor and last-reader conditions and the
original convention that a write at the same tick as retirement
reserves space first.

First reproduce the published whole-bank Winograd result at 16 KiB.
Use direct convolution at 6.5 KiB and 3,408 ticks as a positive
control for an existing shared-bank schedule. If neither ordinary
shared-bank option can meet the Winograd deadline at 14.25 KiB, replay
the striped two-beat queue at exactly that capacity. This is a fixed
comparison against a published target, with no parameter search across
arrival phases. It tests the serial dispatch model without backing,
recomputation or splitting an arithmetic recurrence between contexts.

## Results

| Cut | Capacity | Deadline | Contiguous shared read | Pausable shared read | Striped read with paid queue |
| --- | ---: | ---: | --- | --- | --- |
| Direct control | 6.5 KiB | 3,408 | 3,408 | 3,408 | Shared port sufficient |
| Winograd pair | 14.25 KiB | 3,394 | No feasible dispatch path | No feasible dispatch path | 3,394 |

The 16 KiB Winograd check reproduces the 3,458-tick shared-bank finish.
At the smaller cap, both shared-bank searches stop at the initial
state. All eligible first contractions read at least one portion of
the third frame. Its first portion is ready at tick 1,328, but the
shared bank remains occupied by mandatory writes until tick 1,424.
There is no intervening free beat to resume from. By then nine 1,536 B
portions are reserved. With 1,024 B of scratch and 512 B of first-plane
output, starting the first shared-bank dispatch needs at least 15 KiB.
This bound concerns the first dispatch, while 15.5 KiB is the published
capacity for the full 3,458-tick contiguous schedule.

The striped witness starts at tick 1,328 and completes its first
contraction at 1,371, before the third portion of the third frame
starts writing. Its full peak of 14,592 B includes the 256 B queue.
The architecture case here comes from service during compulsory writes.
At its specified cap the direct control permits an ordinary schedule
because its contractions can start from an earlier source frame.
This comparison keeps the existing exact arithmetic within each route.
It neither compares numerical error between routes nor prices the
bank interconnect or estimates end-to-end video latency.

## Reproduction

[Recorded results](result.json) from
[hosted CPU run 50680951104](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50680951104).
Tested source snapshot `snapshot/wan-shared-port-cutoff-20261220`.

```sh
python3 scripts/check_wan_shared_port_cutoff.py --output /tmp/result.json
```
