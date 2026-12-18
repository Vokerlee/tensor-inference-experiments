# Selective projection envelope at the GRN barrier

Use exactly the 189 archived prefix choices, same tolerance, arena and
per-row service charges of the [indexed GRN replay](../2026-12-18-grn-indexed-refill).
In that model a projected row costs four early K128 issues and saves
two late issues if it is successfully encoded. The most favorable
selective control can predict every certification outcome before paying
for any projection, choose only successful rows, and pay nothing for
this information. It can choose each representation and its backing
placement together. Keep the canonical read contract. The predecessor
established the legality of indexed reads and compared them directly.

Compare (i) fixed BF16 with exact backing placement, (ii) an exact
software plan minimizing serialized cost over both format and backing
placement, (iii) the least-cost zero-backing adaptive plan, and
(iv) a static first-`k` attempt rule chosen offline with full access to the
capture, which must pay also for failed attempts. To bound any
zero-backing schedule, minimize each charged resource independently,
then take their maximum within each cohort. A second bound
adds independent resource floors before and after the global barrier.
Use the stronger bound. Apply the same
mapping to raw BF16. For all routes the only cold record points are the
row representation before the late consumer. Exclude costs already
common or outside the earlier experiment.

Decision. If even the free-knowledge oracle chooses BF16 for serialized
service, reject spending more work on a selector for that contract.
A feasible no-backing route demonstrates an alternative when backing
is unavailable. A lower bound below the raw upper bound leaves open
a different overlapping service model.

## Results

The best serialized oracle matched the fixed BF16 time in all 27
block/arena/profile combinations. Its reported plans performed zero
early projections. This is stronger than timing a heuristic: the
reverse scan tries both representations and both placement options.
At a given step it needs only the resident suffix size, because this
fixes the transient capacity requirement for a local read or refill.
Keeping the least time at each suffix size is exact for additive
serialized service. Even the oracle pays for the selected projections
and packing. The model gives it perfect advance decision information
at no extra cost.

| Arena | Shortfall for raw, B/block | Minimum successful projections by block | Static first-k attempts by block |
| --- | ---: | --- | --- |
| 40 KiB | 8,704 | impossible in all three | impossible in all three |
| 44 KiB | 4,608 | 37 / 31 / 40 | 39 / 37 / 56 |
| 48 KiB | 512 | 3 / 3 / 4 | 3 / 5 / 6 |

This comparison holds at the inherited per-row error allowance and
under a common scratch quota. Only already certified projected sizes
can count toward the shortfall. In the static control, attempted
prefixes that fail certification use raw BF16 and still cost a
projection and encoding attempt. The static rule can choose its
prefix length with hindsight. Its gap therefore compares the effect
of choosing row identities rather than simply choosing how many to try.

At 44 KiB with local and backing ports of 32 and 16 bytes/tick,
the no-backing floor is 11,946 / 11,262 / 12,296 ticks for the
three blocks. These all exceed the raw serial upper bound of
9,558 or 10,881 ticks per block at one or eight ticks per issue,
respectively. This excludes a timing gain for the no-backing route
in those profiles even if its modeled work overlaps within phases.
The 64 / 32 case leaves a gap between lower and upper bounds.

At 48 KiB, summed across blocks, the minimum serialized no-backing
times are 27,436 / 31,545 / 18,953 ticks in profile order,
versus 26,514 / 30,483 / 18,171 for fixed BF16 with backing.
No-backing floors sit below the fixed serialized times in these
profiles, so this check does not eliminate a latency gain with
a different overlapping schedule. Avoiding backing remains a
capacity benefit if backing is unavailable. The comparisons concern
the inherited sampled cut, discrete format menu, paid work, fixed
receiver and phased transfer contract. They do not predict full
operator throughput or full-network quality.

Reproduce with Python 3 and the versioned inputs:

```sh
PYTHONPATH=scripts python3 reports/statistics/2026-12-18-grn-selective-envelope/replay.py --output /tmp/grn-selective-envelope.json.gz
```

[Hosted CPU validation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50312753368)
checked small exact controls and all nine cohorts. [Evidence](evidence.zip)
contains the resource floors, selected formats/placements, and static
controls. The [hosted log](hosted-log.json.gz) preserves provenance.
