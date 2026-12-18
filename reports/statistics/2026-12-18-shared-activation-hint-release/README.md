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
