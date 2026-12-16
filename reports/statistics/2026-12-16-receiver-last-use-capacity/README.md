# Last-use capacity at a tensor fan-out

An exact capacity solver evaluates a single retained memory cut with
serial read-only consumers. Each allocation records already stored bytes,
the maximum still to write, and all its readers. A consumer starts only
when every allocation it reads is complete. Bytes remain occupied
through the allocation's last consumer. Writes can be deferred until
the first consumer, and finishing one consumer cannot create additional
payload in the measured cut. Offloading, recomputation, parallel service,
alignment and metadata are outside the model.

The optimizer's state is the set of completed consumers. For each
legal next consumer it totals live bytes and the remaining bytes of
newly needed allocations. The largest such total on an order is its
capacity with delayed writes. If future widths can all reach their
upper bounds at once, an order optimal at those widths is also optimal
for guaranteed completion. The previous FIFO calculation is recovered
when each allocation has one ordered consumer.

## Matched controls

Take the first four rows of each of the 120 frozen eight-row cohorts.
A reads all seven retained panels in row order. B reads the first
three per row after A, with either aligned order, a two-row lead by
A, or reverse order. The second branch and order profiles are imposed
fixtures. The archive provides certified byte sizes at absolute
post-SiLU RMS tolerance 1/32. Both policies use the same source
payloads and dependencies. With a whole-row allocation all seven
panels survive until B. Splitting at last use lets four panels go when
A finishes the row.

| Consumer order | Whole rows, bytes | Split regions, bytes |
| --- | ---: | ---: |
| Aligned | 1,792 | 1,792 |
| Two-row lead | 5,376 | 3,328 |
| Reverse | 7,168 | 4,096 |

The table shows guaranteed capacities from an empty buffer assuming
256 bytes for each unwritten panel. With the archived sizes instead,
the first identity fixture for LTX-128 call 0 has seven 129-byte panels
per row. Under reverse order the required capacity is 3,612 bytes for
whole rows and 2,064 bytes for split regions. The difference comes
from retaining one row's private panels instead of four at the peak.

Across the grid, both layouts tie in all 480 paired settings with
aligned order. The split uses less capacity in all 960 paired
settings with a lead or a reverse order. The grid also tests a
preloaded prefix of two panels in each of the first two rows.
The independent checker visits every legal branch interleaving,
checks 16,320 complete orders across 2,880 allocation cases and
verifies the generic optimizer by event enumeration and a greedy
counterexample on 769 small controls.

The results concern payload capacity under specified read, write
and release contracts. Measured execution time and physical SRAM
costs require a model of traffic, bank service, fragmentation and
the implementation of split allocation.

The [verification record](index.json) binds the source and retained records
to the [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49738471359).
