# Implicit im2col and Winograd with faster matrix service

This replay compares implicit im2col and spatial Winograd F(2,3)
on the same archived INT8 LTX-Video convolutions. Each path uses the
same input arrivals, trained filters, reference spatial outputs and
K256/N128 array interface. Both use the bank windows, packed-operand
layouts, finite result credits and weight reuse from the
[banked schedule study](../2026-12-17-ltx-banked-lowering-schedule).
The common timing endpoints are completed spatial outputs and the
native RMSNorm receiver. RMSNorm reserves staging in the same 2 MiB
result memory as the contraction records.

## Matrix acceleration and the effect of weight loading

The script accelerates matrix service alone from one issue per base
tick to five or ten, using exact integer subticks. It also evaluates
the zero-issue-duration limit. Source writes, preparation, result
credits, inverse work, return service and the nine-tick miss penalty
for a prepared weight block keep their original modeled values.
Each mode chooses the earliest finish from its fixed schedule menu.
An additional zero-latency weight service control keeps the original
weight bytes and misses for each schedule. The winning schedule can
change under this control.

Of 105 native RMSNorm regions, both paths satisfy a relative RMS budget of
1/128 in 85, only im2col does so in 17, and both INT8 candidates
exceed the budget in three. Each table entry counts the regions where Winograd finishes sooner
out of the 85 accepted by both paths. Im2col finishes sooner in the
rest of that subset. Eligibility is computed from captured errors.

| Profile with 2 MiB total result storage | Original matrix rate | 5× matrix rate | 10× matrix rate |
| --- | ---: | ---: | ---: |
| Local inverse, nine ticks per weight miss | 85 | 42 | 22 |
| External inverse, nine ticks per weight miss | 63 | 20 | 0 |
| Local inverse, four ticks between Winograd preparations, nine ticks per weight miss | 25 | 0 | 0 |
| Local inverse, zero ticks per weight miss | 85 | 85 | 85 |

With the local inverse and nine-tick weight misses, a tenfold increase
in matrix issue rate improves median modeled RMSNorm completion by
2.24× for im2col and 1.46× for Winograd relative to
the original rate of each path, over the 20 operators with that
receiver. The corresponding 2 MiB spatial comparison favors
Winograd in 45, 21 and 11 of the 45 calls at the original, fivefold
and tenfold matrix rates. With 16 KiB spatial result capacity, the
counts are 11, 0 and 0. Limiting only the issue time leaves the
native quality eligibility unchanged.

## Physical interpretation

The isolated service experiment leaves the final transfer from the
prepared operand store to the matrix core implicit. A physical core
sustaining five or ten full 256-byte LHS issues per base tick needs
1280 or 2560 B/tick at that interface, or an equivalent local reuse
mechanism. With a fixed 256 B/tick interface and one fresh wide
payload per issue, a prefilled queue can sustain bursts and the
long-run issue rate is at most one per tick. The completed spatial
rate can still favor Winograd when it needs fewer issues per output
and its transforms and return path keep pace. In the modeled external
inverse path, the link carries sixteen plane vectors per four
spatial vectors. A local inverse instead transfers just the four
spatial vectors over that link and holds plane state locally.

This comparison describes a hypothetical matrix service change and
uses the stated front end, weight schedule and vector receiver.
Neither physical device time nor energy was measured. An optical
path would require its own input encoding and conversion rates,
weight programming, clock-domain crossing and output service model.

## Reproduction

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50102940581)
evaluated 3,520 matched operator/profile cases. It checks the
original-rate spatial schedules against the frozen archive for
completion, weight and activation movement, returned bytes and
result credit. It also verifies monotonic completion times when
matrix issue time or weight load latency decreases. The
[index](index.json) binds the report, hosted log and 18 source and
input files to their archived bytes.
