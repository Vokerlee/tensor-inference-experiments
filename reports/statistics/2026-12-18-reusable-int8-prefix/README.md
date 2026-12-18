# Exact INT8 continuation after a narrower activation prefix

The [resident repair admission audit](../2026-12-18-resident-repair-admission)
found that late wider fallback can pay for an entire matrix pass
twice. This experiment builds the narrow representation from the
same INT8 codes as the wider route. It sends a prefix field first
and sends low digits only for packets selected for refinement.
Three width splits, 4+4, 5+3 and 6+2, are compared under the same
K256 issue geometry. The audit uses 24 captured GEMM pairs and
three captured Wan pairs each for implicit im2col and temporal
Winograd. Both compute paths feed a diagnostic RMSNorm.

## Fields, arithmetic and retained state

Sign-magnitude prefixes preserve zero. In the centered variant
the nonzero prefix cells use their midpoint and the two
zero-magnitude cells decode to zero. A third, midrise, prefix
uses the middle of every interval and therefore represents
zero by a positive half-cell. A four-bit zero-preserving prefix
has a minimum possible worst error of 15 INT8 code units when
each prefix supports at most 16 exact continuations. A smaller
radius would require eight prefixes for values from 15 to 127,
eight for values from -127 to -15, and another for zero.
The tested midrise representation reaches radius 8 with the
specified nonzero approximation of zero. For 5+3 and 6+2,
the respective zero-preserving limits are 7 and 3, compared
with 4 and 2 for the midrise construction.

The decoded prefix and suffix use the same integer weight matrix.
Each exact fragment sum equals the direct INT8 fragment product.
The experiment joins the retained INT32 prefix and suffix
products before scaling and summing the fragments in the same
FP32 order. This recovers the direct INT8 output words.
The tested split that instead adds separately rounded output
vectors changes 1,063 of 6,144 GEMM words for the 4+4 midrise
case. Bitwise equality at the integer boundary is therefore
insufficient if the accumulation order is changed afterwards.

Retaining all potential extensions explicitly takes three
512 B partials per GEMM row, before the final output record.
For the N256 Wan cases, storing the 36 im2col or 27 Winograd
partials would take 36 or 27 KiB per row. The count assumes
each partial remains live until a continuation decision. An
alternative schedule or an exact packed representation can
change that memory requirement. The fields describe operand
traffic. The three formats are evaluated with the same physical
K256 issue capacity, with any needed lane expansion considered
part of the operand format.

## Receiver error and measurement boundaries

Each prefix is compared as-is, with one common suffix packet
for the two rows, and with all suffixes. The common packet is
chosen by the estimated source error reduction weighted by
the prepared weight energy. The spectral guard uses the
remaining source energy, an offline weight cap and a separate
rounding allowance from the available INT32 fragment products.
The observed output supplies the normalization denominator
bound at each decision. The guard's reference uses the decoded
fixed weight map. Realized errors are additionally recorded
against the original learned weight map. The energy observer
does not validate the error of weight preparation relative
to that second reference.

The following GEMM results count pairs whose two rows meet the
common fixed-weight receiver target. Direct fixed-width operands use
their own covering scale. The midrise prefix uses the established
INT8 scale, and its single suffix adds one matrix issue.

| Target | Prefix width | Direct fixed-width | Prefix only | Prefix and one suffix |
| ---: | ---: | ---: | ---: | ---: |
| 1/16 | 4 | 0/24 | 1/24 | 11/24 |
| 1/16 | 5 | 16/24 | 22/24 | 24/24 |
| 1/16 | 6 | 24/24 | 24/24 | 24/24 |
| 1/32 | 4 | 0/24 | 0/24 | 0/24 |
| 1/32 | 5 | 1/24 | 1/24 | 12/24 |
| 1/32 | 6 | 21/24 | 14/24 | 22/24 |

Full INT8 meets both targets on all 24 GEMM pairs. The
spectral guard certifies zero early departures on these pairs
at the tested tolerances. The finite codebook split can
improve or degrade early accuracy compared with a directly
fitted narrow codebook. On the captured Wan cases, none of
the prefixes achieves 1/16 with zero or one suffix on both
rows. At full INT8 two of three Winograd pairs and zero
im2col pairs meet the same diagnostic threshold.

## What continuation saves in the service model

The calendar compares early access to measured decisions,
a checker after each available output, and a fallback
that discards the previous work and recomputes the wide path.
Continuation and restart take the same guard decisions.
Continuation sends only the missing suffix packets and uses
the retained INT32 state. The static wide and narrow controls
use the faster of transferring a whole row before array work
and starting each array issue as soon as its packet arrives.
The model retains different row record sizes for static and
progressive paths and prices an extra suffix issue and
per-packet message boundaries. Weight residency is assumed
at this interface.

For the 5+3 midrise case at the 1/32 target, one modeled
profile uses 64 B/tick, one tick per issue and observation,
and 8 KiB for active result records. All 48 rows finish in
625 ticks with direct INT8, 552 with continuation using
perfect measured decisions, 626 with the implemented guard
and exact continuation, and 1,110 with that same guard
and full restart. Fixed INT5 finishes in 385 ticks, with
measured eligibility for one pair at that target. The all-wide
fallback therefore benefits from arithmetic reuse without
establishing a saving over the streamed direct implementation.
Across the 1,620 modeled profiles, the guard with continuation
always beats its restart version and wins none against
direct INT8.

## Reproducibility

The [final hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50219446192)
checks 2,301 codec and calendar controls, 270 pair/format
cases and bitwise equality of 82,944 output words.
Separately rounding and adding the two digit results
changes 8,114 of those words. The prior successful runs
agree on overlapping numerical results and progression
decisions. The final calendar additionally compares the
packet-streamed static controls. The first run exposed a
comparison that accidentally used FP32 in part of the RMSNorm
decomposition check. The audit now explicitly performs that
reference comparison in binary64, keeping the preceding
FP32 accumulation unchanged.
The [manifest](index.json) binds 195 source and capture
objects and the five hosted logs. Timing, storage and
bandwidth are model assumptions.
