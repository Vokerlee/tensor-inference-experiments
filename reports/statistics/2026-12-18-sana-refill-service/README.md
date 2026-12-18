# Full-retention service for the centered SANA receiver

Use the 896 archived rows, panel 3 first, and the previously certified
greedy representations and minimum-subset eviction policy. Hold these
choices fixed while testing canonical readout against stable partition
into local and then external records. Both write identical indexed
outputs from the same finalized moments. Test a streaming decoder
with zero arena scratch and a decoder using a 256 B arena workspace.
The output sink has independent capacity in both cases.

At each phase boundary enumerate additional whole-packet spills, with
no recoding, used only to achieve read feasibility. Choose the feasible
subset with minimum bytes, then minimum packet count and lexicographic panel indices. This repair can use all of the
already collected record sizes. Compare against a fixed exact BF16
schedule that statically chooses the fewest records to write to backing
storage, using the same capacity and ports and reading in canonical order.
Charge the same normalization workspace to both routes. Known raw sizes
make the exact placement available before issue.

The serialized service model charges input landing, encoder raw reads
and encoded writes, outward local spill reads, reverse local refill
writes, packed reads by the consumer, and final output writes. Put the
output writes on the local port and reserve no additional output-capacity
slot. Charge both backing transfers on one shared port. No overlap,
setup, banking, arithmetic or alignment beyond a whole transfer unit
is modeled. Quote ideal fully overlapped port-work lower bounds as
well as the serialized service. Producer GEMM work and the cost of
retaining or generating exact reference data are outside the timed
boundary. Report what unmodeled work could erase a service saving.

Decision. Reorder only if the downstream contract allows indexed output
and it avoids extra traffic or lowers the peak. With additive serial
service and identical packet placement, expect exactly the same ticks.
If charging the refill and common local traffic erases the adaptive
route's gains against the fixed control, byte compression alone does
not justify this route.

## Results

The inherited representation decisions obey the same per-row centered
certificate at 1/256; fixed BF16 has zero representation error. Read
order changes neither the finalized moments nor the representation.
The repair is an offline phase-boundary control, not a timed selector.

| Capacity, B | Workspace, B | Rows requiring repair, canonical / local first | Peak before repair, canonical / local first, B | Roundtrip canonical / local first / fixed, B |
| ---: | ---: | ---: | ---: | ---: |
| 1,536 | 0 | 138 / 0 | 1,792 / 1,536 | 368,404 / 321,436 / 1,376,256 |
| 1,536 | 256 | 754 / 200 | 2,048 / 1,792 | 610,308 / 415,904 / 1,835,008 |
| 2,048 | 0 | 13 / 0 | 2,052 / 2,048 | 25,156 / 21,776 / 458,752 |
| 2,048 | 256 | 110 / 94 | 2,308 / 2,304 | 67,364 / 56,548 / 917,504 |

These are read phase peaks before repair. The final cap holds for all
routes, with phase-boundary repairs in the indicated number of rows.
Repair preserves the first-pass peak and increases only physical
traffic. It cannot change the certificate. With zero workspace,
local-first attains the feasible peak without repair for all rows, as
expected from the exact read-phase bound.

When capacities are common and the decoder uses zero workspace,
the local-first service for all 896 rows is as follows.

| Local / backing, B per tick | Capacity, B | Serial adaptive / BF16, ticks | Overlap floor adaptive / BF16, ticks |
| --- | ---: | ---: | ---: |
| 32 / 16 | 1,536 | 289,106 / 322,560 | 267,604 / 236,544 |
| 32 / 32 | 1,536 | 279,162 / 279,552 | 267,604 / 236,544 |
| 64 / 32 | 1,536 | 152,464 / 161,280 | 140,906 / 118,272 |
| 32 / 16 | 2,048 | 258,334 / 236,544 | 256,854 / 207,872 |
| 32 / 32 | 2,048 | 257,662 / 222,208 | 256,854 / 207,872 |
| 64 / 32 | 2,048 | 135,600 / 118,272 | 134,792 / 103,936 |

The overlap floor here sums per-row maxima under independent row
completion and gives overlap only within a row. At 2 KiB with zero
workspace, local work alone dominates each adaptive floor shown and
exceeds the fixed serialized schedule. This rules out recovery by
overlapping backing work in these service cases without changing the
packet placement, local operations, or port contract. At 1.5 KiB the
serialized margin at 32 / 16 is 33,454 ticks total, or 37.34 ticks per
row on average. At 32 / 32 it is just 390 ticks, or 0.44 per row.
Both figures are budgets for unmodeled adaptive overhead under this
specific serialization, not measured hardware performance.

With 256 B workspace, local-first at 2 KiB and 32 / 16 gives
261,786 versus 279,552 serial ticks, because the larger workspace
forces BF16 to spill one more packet per row. The adaptive floor
258,040 remains higher than the fixed floor 222,208. A viable design
must justify its workspace, whether it can combine raw landing and
encoding, and how fixed and adaptive transfers overlap. A cheaper
fixed format or an optimal joint adaptive allocation is outside this
comparison.

Run with Python 3 from the repository root:

```sh
python3 reports/statistics/2026-12-18-sana-refill-service/replay.py --output /tmp/sana-refill.json.gz
```

[Hosted CPU validation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50311181699)
checked hand examples, exact input hashes and all per-row fits.
[Evidence](evidence.zip) includes the row comparisons and cost totals.
The [hosted log](hosted-log.json.gz) preserves provenance.
