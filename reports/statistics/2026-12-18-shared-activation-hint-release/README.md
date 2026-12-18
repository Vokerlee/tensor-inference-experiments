# Release time and memory for a one-bit late-gradient hint

Use the [shared activation fixture](../2026-12-18-shared-activation-late-gradient)
and its 12 four-row groups, seven controlled supports, exact learned weights
and 1/128 relative gradient tolerance. A candidate action keeps at most
four groups raw and stores the remainder in INT8. Compare a free
partition of the supports into two classes, the concrete bit indicating
whether group 0 belongs to the support, and a fixed action. Compute both
the fixed incoming-gradient error and the actual gradient of the
declared quadratic loss when the forward path uses the same
reconstruction. The latter is a numerical control. A late hint cannot
change an already completed forward computation.

Release the bit at a boundary after 0 through 12 ingress groups. Before
that boundary, retain the union of the raw prefix groups requested by
the alternatives. Groups outside the union can be encoded irreversibly.
Once the bit arrives, demote raw groups the chosen action will not use.
Demote them before admitting new input. The prefix receipt of a raw group
and the encoded destination coexist at each out-of-place encoding.
Immediately demoting after reveal minimizes peak in this model: each
demotion frees bytes, all temporary destinations have the same size,
and postponing any demotion cannot reduce the allocations needed at the
reveal or later. Compare streamed readout with materializing a raw group
as decode workspace at consumption. Retire each source only after its
read, preserving the original row order.

Enumerate every accuracy-compatible pair and minimize worst branch
occupancy. Under the existing 58,584 B arena, also minimize worst
serialized service for each reveal position. The service charges raw
landing, encode reads and writes, final record reads and, when selected,
decode workspace write and read. Use one local port (32 B/tick), one
backing port (16 B/tick) and one explicit 128-element/tick pass per
compression or decompression. No stage overlaps; GEMM and gradient
storage common to the routes are outside the timed activation path.
Demotion pauses further ingress but is charged once as ordinary
encoding, even if a record could have been encoded earlier.
The hint is ready at the declared boundary, without a separate
wait timer or cost for producing the bit.

Also test the strongest fixed INT8/BF16 placement under the common
byte arena without the four-group quota. This controls for hidden slack
in the declared arena. Compare against exact BF16 with minimum immutable static backing, and
against keeping the same raw subset and recomputing the missing groups
when the gradient requests them. For the latter, give an optimistic
replay bound that charges the second raw landing but omits producer
work. The maximum affordable recompute service is the time difference
to the candidate route. There is no assumption of a free original copy.

## Results

The earliest-placement comparison is a memory result. It changes
when the hint arrives at the end of ingress.

| Control at relative tolerance 1/128 | Minimum peak, B | Serialized ticks at this placement with streamed readout |
| --- | ---: | ---: |
| Concrete bit, by group 10 | 49,344 | 6,544 |
| Concrete bit, after group 11 | 52,392 | 6,544 |
| Concrete bit, after all 12 groups | 55,488 | 6,544 |
| Best fixed by peak, no hint | 52,392 | 6,302 |
| Fastest fixed in the 58,584 B arena | 58,488 | 5,818 |
| Exact BF16 with static backing | 55,296 | 8,064 |

Group numbers in this table count arrivals. The results in the
streamed case hold for both the frozen and coupled error
constraints. The concrete bit after all ingress needs just five
raw groups before reveal. In the frozen case the two four-group
placements are `{0,3,5,11}` and `{0,3,5,8}` (zero-based group
indices). Demoting one raw group briefly holds its compact
destination, reaching 55,488 B. No raw backing is needed
for this cover under the stated quota. The full raw
reservation of 73,728 B is avoidable in the declared schedule.

However, if the only quota is total bytes, the original
four-exact-group limit was stronger than the arena limit.
The most compact fixed placement can use five exact groups
and meets the same tolerance at 52,392 B. When allowed
58,584 B it can keep seven, cutting encoding and decoding
work enough to finish in 5,818 modeled ticks. The early bit
therefore buys one group's worth of peak memory (3,048 B)
only when available no later than group 10 in the streamed
model. A reveal after all groups is dominated by the most
compact static placement in both streamed peak and service.

A materialized decoder changes the comparison: the concrete
hint needs at least 52,440 B for the frozen case and
55,488 B for the coupled case, even with early reveal.
The freely chosen two-class hint can still fit 49,344 B
early, by selecting placements that release raw groups
before the first large decode destination. Both hinted
routes cost 9,616 serialized ticks with materialization.
The fastest legal fixed route takes 7,738. Exact BF16
backing moves 36,864 B total and takes 8,064 ticks. With
streamed decode, recomputing the three unretained groups
has an optimistic 5,184-tick memory-service floor. It
can beat the fastest fixed streamed route if its
additional producer work takes fewer than 634 ticks
across those groups in this model; real upstream costs
were not measured.

The coupled comparison requires using the chosen complete
representation in the forward pass. A hint revealed only
after the forward has run cannot change that pass, so
the late timing statement applies directly to the saved
activation with fixed incoming gradient. The paired
codebooks are feasible for the declared finite set of
queries, not validated on a real backward capture or
another activation cohort. The service figures concern
an isolated serial model with a common hardware budget.

From repository root with Python 3 and the versioned inputs:

```sh
PYTHONPATH=scripts python3 reports/statistics/2026-12-18-shared-activation-hint-release/replay.py --output /tmp/shared-activation-hint-release.json.gz
```

[Hosted CPU validation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50320675392)
checked literal transition examples and enumerated accuracy-safe
one-bit pairs and static placements. The initial replay agrees
on all shared one-bit and exact BF16 results. [Evidence](evidence.zip)
contains all release boundaries and selected placements. The
[hosted log](hosted-log.json.gz) preserves validation provenance.
