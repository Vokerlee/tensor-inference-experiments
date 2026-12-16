# Raw and prepared operand residency in fused Winograd

The experiment changes the storage and service assumptions behind the
[earlier source-lease lower bound](../2026-12-16-conv-budgeted-width-dispatch/README.md).
The earlier slow-rate local Winograd case held raw storage through
the final matrix completion. Under those assumptions the peak guard
had a 409-tick lower bound with two raw slots, even for an optimal
width mask. Here the source values, width masks, exact transform and
horizontal contrast stay fixed. The model introduces a finite
prepared-operand store and prices its data movement.

Each C256 tile reserves 4,096 bytes for its 16 raw INT8 positions.
The twelve live prepared planes reserve 6,144 bytes in 16-bit
storage. A prepared slot is acquired before transform execution
and held through the last matrix completion. Bulk write service
occupies the transform server before the slot is readable. Wide
issues read 256 bytes from the prepared store. Narrow issues read
512 bytes into a converter job before sending a packed 256-byte
operand. The wide reads reserve LHS credits before accessing the
store; the narrow reads wait for a converter credit. One narrow
issue therefore replaces two wide issues without reducing the 512
bytes read from the 16-bit prepared store per plane. The read port
and the transform/write service are independent modeled resources.

The coupled policy keeps the raw slot through the last matrix
completion. The split policy frees it at prepared-write completion.
Both pay the same writes and reads, with identical operand and result
capacities at matched points. Five allocations vary the raw and
prepared credit counts independently. Two port rates, two cohorts
and two lending calendars exercise the same slow conversion profile.
The wide control bypasses observation. The peak-mask and quota-mask
paths reuse prior numerical eligibility. Their inline observer
variant reduces the modeled readiness delay from 24 to one tick,
aside from the quota selector's two ticks. The exact peak is
assumed to tap the write stream; no separate full-tile scan is
included.

The audit checks every raw and prepared allocation, actual peak
residency on each finite replay, read/write traffic and repetition
under lending. The comparison uses relaxed periodic lower bounds
and verified attainable periods. Timings remain in model ticks.

## Results

For every precision policy, the split lifetime is provably faster
than its coupled counterpart in 24 of 40 matched comparisons.
For the wide policy, eight comparisons are exact ties and eight
have overlapping intervals. For each of the four observed narrow
policies the other 16 comparisons overlap. The audit finds no
strict reversal in favor of the coupled release. The wide split
path ties the earlier encoded direct path in 24 settings and is
slower in 16. All tested narrow Winograd policies remain slower
than that direct control with these stage rates and storage models.

For positive SANA/4 with two raw and two prepared slots, the
512-byte-per-tick port and FFFFR calendar, the reserved operand
storage is 20,480 bytes in every row below.

| Policy | Coupled period | Split period | Critical family after splitting |
| --- | ---: | ---: | --- |
| Wide bypass | 414–416 | 384 | Server |
| All eligible, post-write observer | 495–498 | 431–434 | Prepared credit |
| Quota, post-write observer | 514–518 | 450–454 | Prepared credit |
| All eligible, inline observer | 449–450 | 411–412 | Server |
| Quota, inline observer | 468–470 | 420–422 | Server |

Under the coupled release all five example graphs have a raw
source credit on the critical cycle. Splitting the leases removes
that dependency from the critical cycle. With the post-write
observer the narrow policies then hit prepared-buffer backpressure.
Reducing the observer delay further moves the active constraint to
a serial stage. The earlier categorical lower bound of 409 ticks
assumed the original raw lifetime and absence of an explicitly
priced prepared copy. It does not apply to the split topology.

An extra slot matters differently depending on where it is
allocated. In the example above, a single prepared slot with two
raw slots leaves wide at 700–704 ticks under either release.
Holding two prepared slots and three raw slots at 24,576 bytes
allows coupled wide to reach 384. Split wide attains the same
period with two raw slots and two prepared slots at 20,480 bytes.
With one raw slot and two prepared slots, split wide reaches 432
at 16,384 reserved bytes, versus 828–832 with coupled release.
These are capacity and lifetime comparisons within the declared
program, with unchanged precision and observer costs.

Each tile writes 6,144 prepared bytes. A complete plane is read as
512 bytes regardless of width. For the all-eligible SANA mask
the four tiles still read 24,576 prepared bytes even though 47
of their 48 planes are narrowed. A narrower issue saves forward
traffic after packing, while the modeled prepared store still
carries the same data. The split and inline changes improve
throughput but leave the converter and prepared-read work
required by that representation.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49815394750)
checks 200 event graphs, 400 repeating schedules and 275,200
dependency inequalities, together with the byte ledger, reservation
peaks and both lifetimes. The [archive index](index.json) binds
the inputs and implementation. Timed rates and latency are model
parameters. The experiment supplies no physical runtime, energy
or full-model quality result.
