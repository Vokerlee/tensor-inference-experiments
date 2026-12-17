# Finite operand-link credit under faster matrix service

This replay adds an explicit link between the prepared operand store
and the consumer of each K256/N128 INT8 issue in the
[matched LTX-Video schedules](../2026-12-17-ltx-fast-matrix). Implicit
im2col and spatial Winograd use the same archived learned convolution
regions and first-prepared times, bank service, weight block reuse,
inverse placement, and FP32 return service as their respective source
schedules. The endpoints are the completed spatial tensor and its
native RMSNorm receiver. Error eligibility uses the original captured
outputs and the same reference at each endpoint.

One transfer occupies the link for 0.1, 0.2, 0.5 or 1 base tick at
the four tested capacities of 2,560, 1,280, 512 and 256 B/tick.
Each 256 B payload carries one prepared LHS vector. The credit pool
reserves 1, 4 or 16 slots (256 B, 1 KiB or 4 KiB) outside the prepared
operand store. A slot is reserved at transfer start and released when
the serialized weight/array consumer accepts the packet into its latch.
Same-tick credit reuse is permitted. Link transfers can run while the
consumer loads weights or waits for a result credit. This is a fixed
issue order with an independent, nonpreemptive link. The study also
retains a zero-duration carrier and zero-duration RHS service as
independent diagnostic controls. RHS bytes remain charged.

## Scheduling and rate--credit synthesis

For each packet, the earliest transfer start is the maximum of its
producer-ready time, the previous transfer finish and the acceptance
time of the packet that last occupied the needed credit. Consumer
acceptance waits for that transfer, previous consumer work and any
external ready event. The recurrence follows from FIFO order and
same-tick credit reuse. It attains the earliest event times for the
declared fixed order. With fixed service order and storage, completion
as a function of transfer duration is a maximum of affine functions
of that duration, so it increases monotonically. More credit relaxes
the feasibility constraints. The report retains the slowest tested
link within 5% of the fastest schedule at zero-duration LHS service,
separately for each lowering, FIFO size and profile.

The literal calendar audit enumerates start and idle choices
independently for link and consumer. Release dates, consumer ready
events and work durations vary across the controls. The hardware
replay checks zero-duration transfers against the prior service model
and checks matched original-rate spatial cases against the banked
archive. Every fixed schedule keeps the same outputs and number of
issued packets across link settings. The winning schedule may change.

## The finite link reverses the preferred lowering

Both modes are within relative RMS 1/128 on 85 of the 105 regions with
native RMSNorm. The table counts strict Winograd timing wins within
those 85 regions, with a tenfold faster core, 2 MiB total result storage,
a local inverse and nine ticks for a missed prepared weight block.
Every remaining region in the jointly admissible subset favors im2col.

| Final LHS link | One slot | Four slots | Sixteen slots |
| --- | ---: | ---: | ---: |
| 256 B/tick | 85 | 85 | 85 |
| 512 B/tick | 85 | 85 | 85 |
| 1,280 B/tick | 42 | 42 | 22 |
| 2,560 B/tick | 22 | 22 | 22 |

At 256 B/tick and one slot, accelerating the core from 1× to 10×
improves median completion over the 20 operators with a native
RMSNorm receiver by 1.020× for im2col and 1.048× for Winograd relative
to the original core with that same link and FIFO. At 2,560 B/tick
the corresponding ratios are 2.235× and 1.462×. This compares
completion times per route. The speedup and the fastest route answer
different questions. At zero added RHS service time with local inverse,
Winograd wins in all 85 regions throughout the tested link and FIFO grid.

The queue alone flips 20 jointly admissible regions at 1,280 B/tick.
For 512 input channels and four output panels, the shared
weight-major batch of eight gives these RMSNorm completion times.

| FIFO size | Implicit im2col, base ticks | Winograd, base ticks |
| --- | ---: | ---: |
| One slot | 5,688.2 | 5,480.5 |
| Four slots | 5,559.6 | 5,251.3 |
| Sixteen slots | 5,046.0 | 5,213.1 |

The schedules send 6,912 im2col and 3,072 Winograd LHS packets, and
load 7,188,480 and 12,779,520 prepared RHS bytes, respectively.
The spatial FP32 return is 65,536 B for either mode. Neither transfer
volume nor weight reuse changes in the queue-size comparison. With
16 slots, im2col overlaps enough LHS service to approach its
5,024.3-tick zero-link completion. For this shape and those 16
slots, the slowest tested link within 5% of zero-link completion
is 1,280 B/tick for im2col and 256 B/tick for Winograd. Their
zero-link targets and scheduled work differ. This is a
capacity-and-deadline comparison for the declared schedule menu.

## Evidence and scope

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50104552429)
checks 1,152 literal calendars, 240 zero-link identities and
432 matched configurations aggregated over archived shapes.
The [index](index.json) preserves 19 immutable source and input
identities with the replay and logs. The recorded times are outcomes
of a service model. Device time, power, optical conversion and task
quality were outside this replay.
