# Can the LTX handoff buffer share its space with a residual reader?

The [banked inverse replay](../2026-12-19-ltx-pair-bank-service/README.md)
compares a 28 KiB aliased inverse with a 32 KiB separately queued
inverse. This experiment asks whether another consumer can use
the remaining four KiB. Both designs have the same four banks,
32 KiB result region, matrix service and weight-major/8 order.
The parent keeps its separate 128 KiB normalization reservation.

## Protocol

Retain the archived LTX call 1 convolution and RMSNorm. Attach
a controlled pointwise reader at the first finished normalization
group. Two sites by 1,024 BF16 channels give 4,096 bytes of an
independent addend. It is already in backing storage. The replay
prices delivery of each 512-byte word to the add after the
normalized group becomes ready. Price one vector tick per word.
Compare a separate add pipeline with the existing normalization
pipeline, where the parent keeps its scheduled intervals and
the add must use gaps or wait. Output writes are outside this
cut. The captured LTX layer supplies the parent schedule. The
extra branch is a controlled consumer.

The inverse always reserves its 28 KiB working region. The
remaining eight 512-byte addresses are available to the addend.
The separate FIFO also uses two of these words per handoff slot.
Record each handoff lease from the first horizontal access of
its committing operation through vertical retirement. Record all
parent bank beats. The peer may borrow any allowed addresses
between leases. Load one, two, four or eight words at a time.
Each group reserves its addresses until its last word is read.
Charge serial backing service at 32 or 128 B/tick, all bank
writes and reads, and either zero or eight backing ticks per
group descriptor. Both sides use the same price and 256 ticks
of prefetch lead before the first normalization. The backing
link for the peer is declared separate from the archived
prepared-operand path.

The search lets each design start every group at any integer
tick in the search window, and choose any combination of shared
addresses in increasing address order. Once a group is
complete, the next may use the same or different addresses.
The separate FIFO can choose one to four handoff pairs, thereby
retiming its own parent schedule. Compare the minimum of the
tested total makespans, keeping the lowest peer first-result
time in a tie. Record the first delivery separately, since it
can arrive earlier without changing makespan. A fixed group
size and the archived parent ordering restrict the comparison.
The replay keeps parent port reservations fixed while looking
for peer placements. It does not optimize interleavings
jointly, support arbitrary within-group address permutations,
or price a new physical bank design.

A distinct benefit is possible only if the aliased schedule
advances the peer beyond the best streaming or deferred FIFO
placement, or reduces total completion after controlling for
the inverse's pre-existing time difference. A peer can use
space in both designs if the intervals between handoff uses
are adequate when the backing and read work is due.

## Results

The run reproduced the archived alias and four-pair queue
summaries for both port profiles. It evaluated 80 combinations
of inverse plan, ports, backing rate, descriptor price and add
pipeline. All 320 group-size searches found feasible schedules
in the fixed-trace window. In the 16 matched comparisons, the
first add takes the same number of ticks after its parent
normalization group on both placements. Charging the descriptor
changes the separate-pipeline strip completion on narrow backing,
without affecting the combined completion.

| Banks | Add pipeline | First add after first normalization, both | Alias final | Best queue final |
|---|---|---:|---:|---:|
| 512 B/tick, split, two stripes | Separate | 2 | 29,356 | 29,468 |
| 512 B/tick, split, two stripes | Shared with RMSNorm | 701 | 29,371 | 29,483 |
| 256 B/tick, shared, one stripe | Separate | 3 | 31,780 | 31,780 |
| 256 B/tick, shared, one stripe | Shared with RMSNorm | 701 | 31,802 | 31,802 |

In the separate-pipeline cases at 32 B/tick, aliasing can
prepare all eight words together. The four-pair queue matches
its first add by handling two four-word groups. The strip takes
68–80 ticks longer to finish with that queue than with aliasing,
after subtracting the first normalization time. It still finishes
inside the remaining normalization schedule. At 128 B/tick,
the queue can prepare all eight words together with the same
relative completion as aliasing.

On the shared add pipeline both designs prefetch the full
strip in time. The seven remaining normalization groups
occupy 700 ticks. The first add then takes one tick and the
strip completes 15 or 22 ticks after the original finish,
depending on the bank profile. The composition adds precisely
the same time to both parents. The original alias/queue gap
of 112 ticks at split ports and zero at slow shared ports
therefore survives without growing.

The four KiB reservation difference can change grouping and
local data arrival. The tested consumer already fits the
shared addresses through time, so that difference does not
buy a larger system-level gain at 32 KiB. This replay does
not establish the minimum whole-system capacity. A useful
follow-up needs a separately justified deadline on the whole
strip or a concurrent owner whose lifetime cannot fit the
queue's gaps.

## Reproduction

[Hosted replay 50656165183](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50656165183)
used Python 3.12.16 and
[snapshot/ltx-composed-reservation-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/2f148aee2aebbca045ae240a41d420151487b295).
The [result ledger](result.json) stores parent timings,
shared-region addresses, lease endpoints, descriptor prices
and the archive checksum.

```sh
python3 scripts/check_ltx_composed_reservation.py > /tmp/ltx-composed-reservation.json
```
