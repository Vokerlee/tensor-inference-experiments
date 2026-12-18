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
