# Shared staging for active and prefetched convolution inputs

The [source transaction replay](../2026-12-17-wan-source-transactions)
checked a fixed packed source carrier and an independent carry pool.
This replay puts retained, active and prefetched lines in one finite
buffer. It uses the same archived Wan VTest calls and line demands.
For aligned slabs the demands are common to dense implicit im2col
and spatial \(F(2,3)\). It compares their common input service
boundary with two declared downstream work rates.

All required backing transactions are readable from time zero within
each call. The link can transfer up to \(b\) equal-sized transactions
per model tick. Every transaction is read once and kept through its
final use. A batch starts only when its whole source set is resident.
At the end of its work, completed link transfers count against the
shared capacity before the batch retires lines with no later users.
The model clears staging between calls. It schedules only reads of
the recorded spilled frames. Current frames, bank arbitration, weight
preparation, transform and inverse resources use separate budgets
and are outside this model.

## Earliest completion and a scratch capacity bound

Assign each transaction to its first and last batch. The replay verifies
that a transaction's use spans one contiguous run, so adjacent
intersections give both obligation counts. Fetch in first-use order.
The batch can start as soon as the cumulative number fetched meets its
first-use prefix. Up to that start and during the fixed batch work,
load as much of the remaining prefix as the link and buffer allow.
For fixed retirement times, this rule maximizes the cumulative loads
at every tick. Starting a batch earlier moves its retirements earlier
and weakly increases available space. Induction therefore gives the
earliest completion under this contract. The literal calendar control
enumerates which line identities to load and when to launch or idle.

For fixed desired start times \(t_i\), use \(D_i\) for the number of
cold transactions needed through start \(i\). Use \(R(u)\) for the
number of transactions retired strictly before \(u\). Capacity at \(u\)
is tested after the link transfers through \(u\) and before retirements
at \(u\). At a start \(t_i\), the prefix can be supplied within capacity
\(C\) exactly when
\[
 D_i\le b t_i,\qquad
 D_i-R(u)-b(t_i-u)\le C
\]
for each capacity boundary \(u\le t_i\), including the start itself.
Capacity constraints between boundaries are weaker because there is
no intervening retirement and the link rate is constant. The maximum
of these deficits gives the least staging capacity to sustain the
calendar. A failed link-prefix condition makes those starts
unattainable for any capacity.

As a concrete control, consecutive batches need \(\{a,b\}\) and
\(\{b,c\}\). A two-line pool can stage either batch. Immediate
transition requires three lines because \(c\) must arrive before \(a\)
can retire. At two lines per tick and one tick of work per batch,
two and three slots give completion at ticks four and three.

## The same traffic under two batching rules

At 64 MiB cache capacity, furthest-next-read eviction, 6-bit packing
and 256 B backing transactions, ten calls read from external backing.
Both methods read 38,338,560 B when fetching each line once.
The table fixes a 16,384 B/tick link and a common receiver service
rate of 16 spatial positions per tick. The two batchings have the
same total downstream work of 7,168 ticks.

| Grouping | Maximum single-batch storage | Capacity for no stalls after startup | Calls without stalls at 512 KiB | Sum of completion times at 512 KiB |
| --- | ---: | ---: | ---: | ---: |
| Archived 1,024-position batches | 499,712 B | 899,072 B | 2/10 | 9,000 ticks |
| Two output rows per batch | 200,192 B | 300,032 B | 10/10 | 7,238 ticks |

With one MiB of staging, both groupings run without subsequent stalls
on all ten calls at that rate. Their completion sums are 7,412 and
7,238 ticks, respectively, including startup. Under 4,096 B/tick
and 32 positions per tick the initial start and contiguous work
calendar is link-infeasible for all ten calls, even with unlimited
staging. Evicting the largest page instead raises the worst staging
thresholds from 899,072 to 1,797,120 B and from 300,032 to 599,040 B
at the faster link and slower receiver rate. The changed external
frame cohorts explain the change within this model.

Batch size changes the timing and storage of a given raw payload.
The result applies to either lowering when it consumes the complete
batch through the declared interface. A streaming transform that
consumes or releases lines earlier changes the lifetime calendar and
can require less staging. Matrix and vector execution, kernel
preparation and numerical admissibility still require their own
measurements or service models.

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50136405762)
verified 658 calendar controls and 192 profiles across eight cache
cases. It reproduced the previous transaction report byte for byte.
The [index](index.json) binds the results and log to 21 frozen
source or input files. Time values are model ticks.
