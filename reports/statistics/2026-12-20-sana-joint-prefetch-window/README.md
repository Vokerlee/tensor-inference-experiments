# A joint DMA and argument-port window for SANA query weights

The [cross-attention prefetch replay](../2026-12-20-sana-cross-q-prefetch/README.md)
fits five K128 weight blocks before the first projected self-attention
residual. Its frozen execution times leave at most 320 consecutive
ticks when both DMA and the argument port are idle. One indivisible
160 KiB transfer takes 640 ticks on both ports. This test allows
the foreground times to move while preserving the original five
protected outputs. It checks which part of the old no-fit result
depends on the order or the choice of start times.

## Controls and computation

Keep the same exact-spill and port-conversion graphs, two published
priority policies that meet the old deadlines, and the same disjoint
160 KiB argument interval. The prefetch depends on release of the QKV
argument allocation. It must complete by the published first projected
residual at tick 1,555,361. The five existing output deadlines, including the final one,
are frozen before testing. The prefetch occupies DMA and
the argument port for all 640 ticks. It does not execute cross-attention.

First freeze the relative order on every foreground port but allow
idle time to move. For each of the two ports, an insertion gap gives
a lower bound on the new start from its predecessor's earliest
completion and an upper bound from its successor's latest permissible
start. Intersect the two windows. Track each job's latest ancestor
position on either port to exclude combinations that would produce
a cycle, also including the prefetch's QKV release event. Ordered
gap endpoints and ancestor positions bound the admissible gap indices
on the second port for each gap on the first. Rebuild the graph for
the earliest and latest admitted pairs and verify the deadline and
the full physical port trace. Unlike testing only the recorded common
idle intervals, this permits all retimings of the frozen port orders.

As a separate check, drop the frozen orders and run the existing
necessary deadline bounds on the full graph with the new request.
Also try the three existing dispatch priorities, with no new
priority chosen from the held case. A failed priority is not
evidence of infeasibility.

## Results

The fixed-order check agrees with independent enumeration in all 140
controls, including 27 feasible and 113 blocked cases. Neither SANA
layout has a legal insertion after retiming the two frozen policy
orders. These four comparisons have the same baseline completion
digest. The single request is released at tick 1,209,021 and is due
by tick 1,555,361. The empty intersection rules out moving idle time
within the tested orders even across that full horizon.

| Dispatch policy with free foreground orders | Prefetch finished | First attention late | First projected residual late | Final output late |
| --- | ---: | ---: | ---: | ---: |
| Critical or drain | 1,212,125 | 576 | 576 | 576 |
| FIFO | 1,225,298 | 13,749 | 13,749 | 16,921 |

Both layouts give the same numbers. The unrestricted necessary bounds
leave the graph open. No unrestricted dispatch policy tested here meets
all deadlines. Different foreground orders may still work. For a
compiler keeping the verified orders, use the five K128 requests with
exact backing when preserving these deadlines. A smaller DMA inventory
from conversion gives the same insertion outcome under this profile.
The comparison does not price per-command control overhead or certify
the converter numerically.

## Reproduction

[Recorded controls and deadline results](result.json) from
[hosted CPU run 50680450613](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50680450613).
Tested source snapshot `snapshot/sana-joint-prefetch-window-20261220`.

The calibration independently tries every pair of insertion gaps and
all integer start constraints on 140 generated graphs. The larger
replay preserves the archived graph and verifies the four foreground
trace digests before comparison.

```sh
python3 scripts/check_sana_joint_prefetch_window.py --output /tmp/result.json
```
