# A shared line stays live through every Wan matrix reader

The [LTX SiLU line comparison](../2026-12-20-ltx-silu-coalesced-lines/README.md)
coalesces stored activation packets for a single late vector
receiver. The [Wan subframe replay](../2026-12-20-wan-subframe-last-read/README.md)
provides overlapping direct and temporal Winograd matrix reads.
This experiment tests the same physical layout choice with
multiple readers. Packed packets decode to the exact BF16 words,
so neither reader changes precision or numerical input when
the source layout changes.

## Frozen comparison

Use the six archived 6-frame histories and their same three
1,536-byte portions per frame. Validate shared frames and the
original words of all encoded packets. Keep the matrix and
inverse arithmetic, partial feedback charges, service rate
and fixed intake calendar of the prior split-dispatch comparison.
Candidate placement sites are frames 2 and 3, shared between
the overlapping Winograd tiles. Compare the first, the second
and both sites. Within each, either place all three portions
or only the last portion in the alternative layout. Both
lowerings receive the entire menu. Keep the existing raw
calendar as a control and add a fixed backing-only placement
with the same sites. Neither packed policy is selected from
actual output error or a late oracle.

For an exact packed portion, group its three variable-length BF16
exponent records. The isolated placement rounds each portion
to 256-byte alignment. The shared placement concatenates
selected portions of one frame and can update a partial line
with byte enables. Reserve a 256-byte exact-packet directory
for either scheme. Original BF16 lands before conversion.
The newly addressed destination lines coexist with the raw
1,536-byte portion until the modeled encode and writes finish.
Charge the raw read, one optimistic encode service per packet
and the 256-byte lines touched by the resulting write. The
packet's format layout is precomputed. This does not price the
search for a good exponent window. Other work waits on the
existing serial calendar, and all admissions remain fixed.
Comparisons at 48 and 128 ticks of separation test whether there
is a gap to perform those operations before the next intake.

The published dependency graph defines which portion each
contraction reads. Charge the union of read lines within an
explicit dispatch and one decode unit per packed packet.
Do not assume line reuse between separate dispatches. A
line remains allocated while any admitted portion touching
it has an outstanding reader, and while it still needs a
future append after being opened. This assumes direct reads of
already-written bytes in partially filled lines. The two
packet scratch slots from the original calendar support exact
decoder delivery. Initial shared-line format selection grants
the declared exact storage codec equally to both placements.
Streaming directly to backing is a stronger static capacity
alternative with the same intake service and an additional
charged backing read per requested portion.

The prediction is that shared lines can remove some padding
capacity when the cadence supplies a packing window. The
shared placement can also read a line twice across different
dispatches and keep it through a later reader. A lower
settled byte count therefore need not yield an earlier finish.
Compare per-window legality, best completion and capacity
against the raw, backing and isolated placements. This is a
model of logical reader lifetimes and declared ports, without
measured hardware service.

An additional fixed placement on the same pair of source
frames groups portions by their position within the frame
instead of by frame. Such portions can be read together by
a common dispatch. They arrive much farther apart than two
adjacent portions of one frame, so sharing can also keep an
unfinished line live longer. The same lifetime, physical
service and compatibility checks apply to both orderings.
This control changes address adjacency only.

## Paced packet ingestion

As an additional control at the staggered 12 KiB Winograd point,
allow the source to pause within a portion between its three
512-byte packets. Each packet can use the existing scratch and
be encoded before the next packet is admitted, subject to the
same deadline for the next whole portion. Charge the original
source read and every aligned line intersecting each encoded
record, including multiple writes if two records append to
the same line. This version reserves no whole 1,536-byte raw
temporary. Its timing therefore relies on intra-portion flow
control and masked writes. Those capabilities are modeled, not
inferred from the native archive. The ordinary complete-portion
layout remains the control for fixed-rate ingress.

## Complete-portion results

For both layouts and all six histories, the best direct packed
schedules match the raw time and require more live capacity.
At the staggered points, direct raw uses 4,096 B and takes
3,532 ticks. Early release already makes the raw fragments
short lived. Bringing the storage transform onto the same port
does not speed up that matrix path.

At 12 KiB, raw and all three whole-portion packing layouts fail
to schedule temporal Winograd with either input cadence.
The streamed backing control fits the 12 KiB arena at
3,458 ticks for contiguous intake and 3,554 for staggered
intake. These controls charge all specified backing reads.
At 16 KiB with staggered intake, the full raw split path takes
3,554 ticks with a 12,800 B peak. The best isolated and
same-frame packed paths gain one tick on three histories and tie
on the other three, using at least 14,080 B. The best selectors
here only encode one portion, so coalescing has nothing to
merge. Co-reading placement across frames 2 and 3 takes
3,555–3,557 ticks at the same arena size. It does not improve the
best exact static calendar.

## Paced-ingress result and design decision

At the staggered 12 KiB cut, none of the paced-ingress packed
placements schedules Winograd on any of the six histories. The
backing control still fits at 3,554 ticks. Removing the full
raw landing allocation therefore does not suffice in this port
model. This experiment does not isolate a unique cause of the
remaining failure or establish a bound for a separately ported
encoder.

For these overlapping readers and a shared serial service,
prefer the exact raw direct route in the tested scenarios. Use
the backing placement if the Winograd route is required at
12 KiB. Reopen shared packing if a different reader order or
independently priced service can improve the feasible calendar.

## Reproduction

Run `python3 scripts/wan_shared_line_readers.py --output /tmp/wan-shared-line-readers.json`
with the pinned capture references in the script. The included
[result](result.json) records the six cases, the candidates,
and their input and phase checks. The hosted [complete-portion replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50572099784)
and [final replay with paced ingress](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50572240387)
preserve execution provenance. The corresponding source tags are
`snapshot/wan-shared-line-readers-static-20261220` and
`snapshot/wan-shared-line-readers-20261220`.
