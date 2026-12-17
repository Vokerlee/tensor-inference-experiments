# Causal convolution scales under banked source delivery

This replay tests when a packet may commit to its final INT8 scale,
given that some input words and packet peaks are still unavailable.
It uses the same captured BF16 sources and deterministic signed filters
for implicit im2col and Winograd \(F(2,3)\). The receiver uses a declared
23-bit shared lattice width per fan-in. Every committed scale equals
the least feasible one from the full-information width solve. The
[previous width study](../2026-12-17-conv-receiver-exponent-graph)
supplies the Winograd reference headers and the weight recoding.
The paired im2col path certifies each of its four independent spatial
sums against the same width. The experiment retains 32 tile groups
from LTX and SANA with 256 input channels and four active output lanes.

## Banked calendar and range evidence

Each source word has 16 BF16 values. Eight bank bundles and the same
producer schedule serve both paths. Compare aligned and rotated layouts
and shared or separate write and read ports. The replay uses the existing
latest-bank-read scheduler at the earliest feasible common start for
the fixed packet order and two-slot read deadlines. A word is read once
and stays available through its last scheduled preparation read. The
same raw calendar is fixed across all observation variants for a path.
The source stage prepares one packet per slot with zero extra transform
latency for im2col and four slots for Winograd. The exact packet peak is
available one slot later. The packer starts one packet per slot with
latency two. The array accepts one issue per slot. Local receiving
service has a one-slot im2col reduction or a three-slot Winograd inverse
after the last required dot, followed by a one-spatial-vector output
slot. These parameters describe a modeled calendar.

For source word bounds `[L_i, U_i]` on each word peak, the upper bound
for a Winograd coordinate bundle is `sum(U_i)` over the four participating
words. Its lower bound is the largest nonnegative `L_i - sum(U_j, j!=i)`.
The lower bound evaluates the lane at which word `i` attains its peak
and charges worst possible cancellation from the other words. Taking
the maximum over channel bundles brackets the packet peak. In im2col
one input word contributes at each bundle position, so its peak bracket
transfers directly. The replay verifies that every bracket contains the
corresponding exact peak.

| Observation | Availability rule | Producer sideband bytes per tile |
| --- | --- | ---: |
| Packet peak only | Native packet preparation and peak reduction | 0 |
| Word peak at read | One slot after the raw word read | 0 |
| Producer exponent | One byte per word on a shared eight-byte-per-slot metadata port | 256 |
| Producer exact peak | Two bytes per word on the same metadata port | 512 |

The one-byte descriptor encloses the BF16 word peak in its binary
exponent bin; the two-byte descriptor carries its exact finite peak.
Headers can enter the metadata queue when their corresponding words
are written. Neither descriptor grants an earlier source read. With
all eight banks writing, the two-byte descriptor has twice the ingress
demand of the shared metadata port. The read-peak path assumes a peak
observer on the read side. It charges two retained bytes per live word
in the model, with no producer sideband traffic.

## Scheduling a certified commitment

Lift each packet's lower and upper covering exponents through the same
monotone accumulator-width constraint. Equality at a packet proves
that the scale has been determined, even if a different packet's peak
remains unknown. A finite-service observer scans at exact-packet
availability milestones and at completion of the full hint descriptor.
Events arriving during a scan coalesce. A scan samples the evidence
available at its start and commits equal endpoints at its completion.

The reserved variant protects the exact reference solve for each
independent receiver component on a shared solver. It admits a
speculative scan only if the scan completes before the next reference
reservation. A completed speculative decision can cancel an exact
reservation if all its component's packets are committed. This schedule
cannot delay scale readiness relative to that reference for a fixed
source calendar. The replay checks the same property after ordered
packing and spatial output. The scan charge is a scenario parameter of
two, four or eight slots, including the paired lower and upper solve.
It does not estimate a synthesized width-solver latency.

Joint live bytes include the scheduled raw-word cache, wide prepared
values until packing completes, narrow operands until issue, and word
hints delivered before the last scale commitment. Hints conservatively
remain retained until that commitment. There is no modeled result-credit
backpressure, and the read schedule remains fixed even if the derived
issue calendar advances.

## Timing and storage results

The table gives the reserved two-slot solve case, averaged over 32
groups and all four bank layouts/port combinations for each path.
An earlier output is the final spatial FP32 vector. A positive joint
peak saving means fewer simultaneous raw, prepared, narrow and hint
bytes than the packet-peak reference. Each row has 128 calendars.

| Path and observation | Earlier final outputs | Mean saved slots | Mean saved joint peak bytes | Calendars with higher peak |
| --- | ---: | ---: | ---: | ---: |
| im2col, word peak at read | 0 | 0 | -384 | 128 |
| im2col, producer exponent | 128 | 8.375 | 1,571.5 | 8 |
| im2col, producer exact peak | 128 | 10.000 | 644 | 64 |
| Winograd, word peak at read | 128 | 4.000 | -512 | 128 |
| Winograd, producer exponent | 128 | 7.063 | 3,280 | 0 |
| Winograd, producer exact peak | 64 | 4.891 | 128 | 64 |

In Winograd, the exponent hints settle zero packets before their own
exact packet peak arrives in the two-slot case. They still advance
the final output, because another packet's unresolved range otherwise
keeps the scale solution for the whole inverse component open. Im2col
with exponent hints settles 100 of 4,608 packets before their own peak.
With exact producer hints it settles 1,920. Thus the useful deadline
depends on the other packets in the receiving component as well as
the packet's own preparation. The more precise producer descriptor can
arrive later on the fixed metadata port. On the aligned shared-port
Winograd subset it advances every final output; averaged over all
layouts and port choices it advances half of them.

At four-slot scans, producer exponent hints advance all 128 final
outputs in both paths. At eight-slot scans they advance all im2col
outputs and 104 of 128 Winograd outputs. The latter saves 4.063 slots
and 1,356 joint peak bytes on average while raising the peak in 24
calendars. In that scan scenario, im2col exact producer hints save
13 final output slots on average and increase mean joint peak by
196 bytes. The issue deadline guarantee therefore needs a separate
storage feasibility check. The bytes and slots are model results for
this bank map, available operator inputs and unit assignments. They
do not give device-level latency, area or energy.

## Comparison at matched output tolerance

The paired im2col and Winograd references use identical filters and
spatial input regions. The replay verifies equality of their exact
wide outputs. Each tested timing variant commits the same final
integer scales and uses the same local spatial receiver as its
full-information reference. Consequently its scheduling improvements
preserve the quantified output error for that path.

The pooled relative RMS after the diagnostic ReLU and horizontal
difference is 3.972% for im2col and 3.426% for Winograd. The per-group
admission results below use that receiver rather than the pooled
error. Each of the 32 groups is represented by four bank calendars.
Among the paths passing a given tolerance, choose the earlier final
spatial output using their measured errors retrospectively. The
replay does not assume that a runtime controller knows those errors.

| Relative tolerance | Both paths pass | im2col only | Winograd only | Neither tested path passes |
| --- | ---: | ---: | ---: | ---: |
| 1/16 | 23 | 2 | 3 | 4 |
| 1/32 | 13 | 2 | 5 | 12 |
| 1/64 | 3 | 3 | 6 | 20 |

Winograd finishes earlier in all four bank calendars of every group
where both paths pass, under all reserved hint and scan-cost variants.
The im2col-only groups justify preserving that route in a controller
for this workload. At 1/32 the two tested low-bit paths together cover
20 of the 32 groups. A system with that tolerance needs a third action,
such as wider execution, for the remaining groups. Exact stage
latencies, learned-filter quality, and the latency and capacity of a
wide fallback require separate evaluation.

## Verification

The [source replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49948563416),
[reserved replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49948850442),
[readiness and storage sweep](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49949230977)
and [final comparison](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49949576883)
agree on their shared outcomes. The final replay checks 6,561 word
interval completions and records 5,120 calendars, including 3,072
reserved schedules. It verifies all realized packet bounds, fixed
header equality and the absence of final-output delay under the
reserved policy. The archive comparison independently verifies the
Winograd chosen headers and diagnostic energies against the earlier
width-synthesis ledger. The [archive index](index.json) binds the
four hosted runs, 21 frozen source files and the parent evidence hash.
