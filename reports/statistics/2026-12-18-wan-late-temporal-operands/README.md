# Late operands after the first wide Wan temporal output

Use the 12 archived learned Wan windows of the
[joint-cell audit](../2026-12-18-wan-joint-temporal-cells).
The first of two adjacent outputs is already committed to the
same wide K128 arithmetic in every route. The middle two frames
remain live, and the fourth frame arrives next. Only the second
output may change arithmetic. The numerical receiver remains the
archived diagnostic difference after per-frame RMSNorm. The
window overlap and filters come from Wan; the difference is
an imposed downstream consumer. No unknown runtime choice of
which frame the native convolution reads is assumed.

Allow all eight direct late schedules with individual raw BF16
or E4M3 preparation for each of the three active source frames.
Also allow a Winograd late path that encodes the three active
planes. Plane zero feeds only the earlier output and is never
formed for this route. Direct narrow blocks and transformed
blocks have the same K256 issue geometry. The already committed
first output cannot share any of these late plane products.

Compare early packing of the available history with retaining
raw history and packing only after the fourth frame arrives.
In early Winograd pack the two transforms of the middle frames
and retain the earlier of those raw frames to finish the
third transform. A raw fallback to another route is possible
only while its source is still available. Charge out-of-place
destinations, the three relevant history/future frames, and
two moments in the lifetime: right before arrival of the fourth
frame and the maximum through late issue. The first output
and W8 coefficients are common or assumed resident, outside
the modeled activation arena.

The serialized controls use a 32 B/tick local activation port,
128 scalar operations per preparation tick, and one tick per
matrix issue. Pass the original finite reference before replacing any
wide work. Report the exact numerical oracle under four
arena sizes and compare with fixed choices that satisfy all
12 windows at the same tolerance. Timing remains model
service without overlap, physical data-bank scheduling or
the price of acquiring an admissibility certificate.

## Reversible history control

Separately test lossless storage of the two shared source frames
as E4M3 packets plus addressed BF16 corrections. The predictor
is the nearest BF16 value to the decoded E4M3 number. Store the
zigzag-signed difference between its BF16 ordinal and the original
ordinal. Choose a fixed bit width within each packet; a bitmap
identifies lanes held exactly as BF16 escapes. Use a raw packet
alias plus a format tag whenever coding would occupy more space.
The finite ordinal reconstruction is verified on every lane.
The byte model includes scale, width, escape bitmap and per-packet
format metadata. It estimates the packet size from bit widths
and counts without serializing an implementation-specific stream.

The capacity bound includes out-of-place history packing after the
wide anchor, the arriving fourth frame, and one 512-byte reconstruction
slot on readout. Raw aliases consume without reconstruction. Report
this as a reversible capacity comparison. The encoding/decoding logic,
coefficient reads and a realizable service schedule for the ordinal
codec are not priced as a speed claim.
