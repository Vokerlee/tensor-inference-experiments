# Causal inverse precision with byte credits and a wider completion

This study proceeds from the [compact 2 KiB Winograd inverse state](../2026-12-17-ltx-inverse-state-schedule).
It uses archived FP32 plane products of learned INT8 LTX convolutions and
the real, pre-modulation RMSNorm receiver of 20 residual-block first
convolutions. There are 105 common regions with complete output channels.
The integer dot products are unchanged. The new decisions happen when a
result vector of the inverse expression is about to be stored.

## Causal width and format choices

A table compiled from the fixed inverse expression enumerates the width
states that have a feasible completion within 2,048 B of live data per
N128 tile result. It checks the full FP32 incoming accumulator and keeps
each final vector in FP32. Every admitted transition has a feasible suffix.
At a choice point, the controller sees that vector's range and compares
its conversion error radius plus a forecast-weighted suffix cost. The
forecast updates by a quarter of the latest change in the observed radius.
The controller sees no suffix operands during this choice.

The candidates include FP32, a 256 B floating format and a 132 B scaled
INT8 format, including its 4 B scale storage. Binary16 is admitted on a
safe range. The two-sided 16-bit guard selects BF16 when its spacing bound
is tighter or FP16 would overflow. The modeled data capacity excludes the
separate controller state and format tags. The two-width graph has 778
enumerated states for the spatial objective. Adding INT8 raises this to
6,002 before hardware encoding of the table.

| Precision policy | Pooled relative RMS after native RMSNorm | Regions passing 1/128 against the original spatial FP64 reference followed by RMSNorm | Online range observations before certification |
| --- | ---: | ---: | ---: |
| Fixed BF16 widths | 0.607931% | 79 / 105 | 0 |
| Causal BF16 widths | 0.609447% | 79 / 105 | 67,227 |
| Fixed binary16 widths, with format range checks | 0.556866% | 85 / 105 | 21,120 |
| Causal range-aware 16-bit widths | 0.556873% | 85 / 105 | 84,480 |
| Causal range-aware 16-bit widths or scaled INT8 | 0.556873% | 85 / 105 | 84,480 |

The two causal floating policies select binary16 at all 21,120 narrow
writes on these nominal regions. The INT8 offer adds decision states
without changing any selected format or result. Fixed binary16 matches
their RMSNorm admission count and has slightly lower pooled error here.
The observed advantage comes from the narrower FP16 significand spacing
in this exponent regime.

## Exponent-shift stress controls

The stress test takes 20 learned tile/panel instances at each exponent,
multiplies every plane of a tile by a common \(2^\alpha\), undoes the shift
after the inverse, and then adds the original bias. This is a controlled
change of units with the same exact target. The last column uses the
upstream shift supplied by the fixture and performs fixed binary16 state
updates in the corresponding units.

| Common shift | Fixed FP16 | Upper-range-only FP16/BF16 guard | Two-sided FP16/BF16 guard | Fixed FP16 with producer shift |
| --- | ---: | ---: | ---: | ---: |
| \(2^{-40}\) | 85.2933% | 105.1125% | 0.2778% | 0.0348% |
| \(2^0\) | 0.0348% | 0.0334% | 0.0334% | 0.0348% |
| \(2^{40}\) | 0 / 20 with finite storage | 0.2778% | 0.2778% | 0.0348% |

Numbers are pooled spatial relative RMS against the exact inverse on the
same plane values. At \(2^{-40}\) the upper-range-only controller with
the INT8 alternative uses INT8 and gives 1.5865%. Adding the two-sided
BF16 option gives 0.2778% and selects BF16 at all narrow writes. The
fixture's shared shift is information available at the producer in this
control. An implementation needs to carry the exponent and account for
scale handling. These common rescalings are stress controls for the
format decision.

## Certifying and pricing the wider branch

The additional-error contract compares the reconstructed candidate with
the exact inverse of the *same encoded-convolution plane products*. A
signed downstream transfer maps each local rounding error to the output
coordinates. One certificate uses exponent-derived maximum residuals.
A second uses the observed vector norm of the conversion residual.
A third retains the residual norms separately in groups of up to 32
lanes. All include a separate FP32 arithmetic rounding bound. For native
RMSNorm, an augmented-vector angular bound uses the candidate norm and
the propagated error radius to certify the additional normalized error.

| Policy and receiver | Peak radii | Whole-vector residual norms | Grouped residual norms |
| --- | ---: | ---: | ---: |
| Fixed FP16, native RMSNorm | 0 / 105 | 105 / 105 | 105 / 105 |
| Causal range-aware FP16/BF16, native RMSNorm | 5 / 105 | 105 / 105 | 105 / 105 |
| Fixed FP16, diagnostic horizontal difference | 0 / 105 | 79 / 105 | 83 / 105 |
| Causal range-aware FP16/BF16, diagnostic horizontal difference | 0 / 105 | 85 / 105 | 85 / 105 |

The table uses an additional-error tolerance of 1/256. At the RMSNorm
cut, a whole-vector residual reduction is sufficient on these regions.
Grouping gives more admissions for some horizontal-difference cases at
the cost of extra reduction state. The reduction covers 2,703,360
conversion-residual lane values per policy on this corpus. Its model
charges difference, square and reduction service per retained vector.

The completion schedule retains the sixteen original FP32 planes in
general SRAM until the decision. Rejection rereads those values and
evaluates the wider inverse without repeating the matrix contractions.
The independent wider replay meets 1/512 additional normalized error
on all sampled regions. Shadow writes across the 105 regions total
15 MiB per mode. At 1/256 after RMSNorm, the fixed FP16 peak certificate
would reread all 15 MiB and the residual-norm certificate rereads zero.
The writes are charged on either branch.

The [inverse capacity model](../2026-12-17-ltx-inverse-state-schedule) is
replayed on 56 eligible captured profiles with measured conversion,
observer and decision counts, fixed phase barriers and a separate
serialized shadow service. For fixed FP16 and the grouped certificate,
four observer operations per tick, and budget 1/256, the modeled
completion beats the eligible FP32 inverse in 8 of 56 profiles at
128 shadow bytes/tick and 24 at 1,024 shadow bytes/tick. The corresponding
median differences are +1,367 and +919 modeled ticks. The median remains
positive even though some matrix-dominated profiles benefit. For call 1
with split ports and four matrix ticks/issue, shadow at 1,024 bytes/tick
gives 72,156 ticks for certified fixed FP16 and 73,020 for the causal
range-aware policy. The wider FP32 comparison takes 81,156 ticks.
Both compact variants use 1,536 RHS loads against 3,072 on the wider path.

The timing model prices a spatial completion and the additional
certificate/fallback service under declared rates. Device energy,
controller synthesis, and end-to-end video accuracy remain unmeasured.
The certificate is local to the inverse and declared receiver. The
original convolution error and other network stages require separate
bounds for a complete accuracy contract.

## Verification

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49963639878)
verifies 4,123 small controller and format cases, 105 learned regions,
60 range stress cases, wider recovery and 56 service profiles. The
[archive index](index.json) binds 87 source and capture identities and
all seven hosted logs. Overlapping records agree exactly.
