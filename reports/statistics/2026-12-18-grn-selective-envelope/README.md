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
