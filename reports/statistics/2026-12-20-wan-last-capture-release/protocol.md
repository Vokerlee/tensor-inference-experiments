# Release a Wan source portion after its last physical capture

The [cyclic address comparison](../2026-12-20-wan-subframe-addresses/README.md)
held an entire 1,536 B source portion through dispatch completion.
The [striped feeder](../2026-12-20-wan-striped-ingress/README.md)
keeps the raw bank reads but charges a 256 B two-beat gather queue.
Test whether a final source capture can release the raw address
before the last part of the issued product and its FP32 feedback.
This transfers the LTX retention condition to overlapping windows
with both single and repeated readers.

A dispatched source portion uses three ordered 512 B stripes for
each of its frames. Capture one stripe from each needed frame into
the existing 1,024 B working reservation. Execute that stripe's
share of the same matrix and transform work before reusing the
reservation. The sequence covers each output's original K order.
The model retains result reservations and charges the existing
full-dispatch FP32 feedback, with no format or precision change.
On fully conflicting banks, wait for the next legal read interval.
On the four striped groups, price the same two-beat gather path.
The last raw stripe's read can retire a 1,536 B portion only if
every other scheduled reader has already consumed it. At a tie,
an arriving write reserves its bytes before that read retires.
Count the previous readers in the same cut. A first-reader-only
release violates this invariant if another plane still needs the
stored BF16 words.

Calibrate against the previous continuous four-group Winograd
controls and the paced shared-bank direct and Winograd controls.
Test 14 KiB for continuous Winograd, where the hold-through-dispatch
two-beat plan previously required 14.25 KiB. Test 12 KiB for paced
Winograd, where the prior minimum is 12.5 KiB, and 4 KiB for paced
direct, where one source slot already suffices. For each of these
three cuts compare final-capture retirement with holding to dispatch
completion under the same new stripe service. Preserve as a stronger
reference the fastest original archived layout at its named minimum,
including its first normalized row and final deadline. Also execute
at the original minimum if the smaller trial fails. Do not equate
the previous infeasibility with an impossibility under the new read
timeline.

Predict no release of frame 0 before its required sibling arrives
in Winograd. Source capture may now finish before feedback and
let one subsequent write reuse its bytes. It cannot remove a live
value whose other consuming operation is still pending. Strong
controls keep raw data until the exact last reader. Read and
capacity traces must identify every retired portion and report
the location and time of a counterexample to first-reader release.
The experiment is restricted to fixed arrivals and raw local
storage. Backing could change capacity feasibility, at additional
service, and is not inferred from these local witnesses.

## Whole-burst comparison after the first replay

The protected stripe feed matches paced Winograd at 12.5 KiB
but not the continuous reference at 14.25 KiB. Distinguish the
first-output constraint from pure capacity by replaying the
same schedules without that early deadline once. For the two
Winograd regimes, compare three identical-capacity feeder
contracts. The small striped feeder retains two 512 B words.
A whole-burst version loads all source operands of a dispatch
before math and reserves every byte of that payload beyond
the existing 1,024 B working reservation. Hold its paid
reservation until dispatch completion. Finally grant the
same burst without extra storage as an optimistic diagnostic.
This isolates the cost of buffering the next matmul input
instead of mistaking a block-read timing abstraction for
an implementable local-memory layout. Do not rank the
uncharged version as an architectural candidate.
