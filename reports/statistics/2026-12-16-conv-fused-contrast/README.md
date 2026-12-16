# Winograd plane pruning for a known receiving contrast

This experiment reuses the [audited non-prefix masks](../2026-12-16-conv-subset-schedule/README.md)
for positive SANA/4 and signed LTX-128/9. The receiver forms the
horizontal difference of each row of a 2×2 spatial output tile.
For the exact inverse Y = Aᵀ M A and contrast d = (1, −1)ᵀ,
the experiment computes the active planes by pulling the receiving
rows back through the inverse.

The declared F(2,3) matrix gives A d = (1, 0, 2, 1)ᵀ. This removes
four of sixteen channel reductions, all in the second transform
column. Horizontal-first reconstruction adds column 0, twice
column 2, and column 3, then applies the one-dimensional inverse
along the other axis. It uses twelve additions or subtractions
and four doublings before accounting for storage and delivery.

The basis-vector audit also finds 12 planes for vertical contrast
and 9 for a single spatial output. Adding the first spatial output
as a sibling of horizontal contrast makes 15 planes live.
Another spatial sibling on the bottom row restores all 16. The
pruning applies when the declared receivers exhaust the live uses
and the inverse path between them is treated as exact linear
arithmetic.

## Matched schedules

Full variants materialize all four spatial outputs before the
contrast. Fused keep changes the inverse and output stage with
all sixteen matrix planes retained. Fused prune drops four
planes, discards their precision conversions, and returns the
contrast directly. All variants keep the same raw acquisition,
input preparation time and resource rates. The narrow variants
pay the same sixteen-packet observation charge. Matrix return
placement and result capacities are varied independently.

There are twenty reserved FP32 slots for the full inverse
path, eighteen for fused keep and fourteen for fused prune,
including its two outputs. The fused graph updates the first
plane slot of each live row in place until the last read by the
vertical inverse. Other slots are released after their last
modeled consumer. The auditor checks the resulting storage
leases under the discrete shared-link lending rule.

| Cohort and inverse placement | Full, wide | Full, tuned narrow | Fused keep, tuned narrow | Fused prune, wide | Fused prune, tuned narrow |
| --- | ---: | ---: | ---: | ---: | ---: |
| SANA/4, external | 552 | 506–530 | 498–520 | 384 | 370–380 |
| SANA/4, local | 568 | 522 | 498–500 | 384 | 370 |
| LTX-128/9, external | 552 | 520–552 | 512–544 | 384 | 384 |
| LTX-128/9, local | 568 | 536 | 512–520 | 384 | 384 |

The table shows period intervals in model ticks per four tiles
with the 10,240-byte result arena and FFFFR calendar. Wide
fused pruning is strictly faster than the unpruned narrow path
over both capacities, calendars and placements for both cohorts.
For the signed LTX/9 cohort, the tuned narrow masks used only
the dead planes. After pruning that mask has no remaining
narrow decisions and the period stays 384. For SANA/4, seven
narrow decisions remain across the four tiles and lower the
period below 384 under FFFFR. This compares one particular
receiving operation and fixed hardware resource model.

In the wide pruned variants, 12 planes need 24 K128 issues per
tile. At four ticks an issue this gives the attained 384-tick
matrix floor per four tiles. External placement also has 24
forward and 24 return tokens per tile, giving the same link
floor at two ticks per token. Narrowing seven remaining planes
lowers the external link floor to 370 ticks without changing
its return count. The local variant carries only the two
contrast outputs across the return link.

## Rounding and observed equivalence

The exact integer-lattice reconstructions match on all eight
captured tiles, in both wide and tuned narrow conditions.
The separate binary32 replay rounds each plane and each inverse
operation with nearest-even rounding. The fused and full
binary32 outputs differ in 10 of 64 scalar lanes for the wide
case and 11 of 64 for the tuned case. The largest observed
difference is 1.15 × 10⁻⁷ of the pre-bias reference amplitude.
The independently propagated rounding envelopes bound the
largest normalized difference by 2.43 × 10⁻⁷ on the wide
captures and 1.43 × 10⁻⁷ on the tuned captures. These are
bounds for the replayed values, with no global guarantee for
arbitrary activations or a native floating-point datapath.

A constructed common-mode plane changes the separately rounded
binary32 contrast from −2 to −4 even though it cancels in
exact arithmetic. A sibling that observes a spatial output
blocks some pruning directly. A spatial ReLU before the
contrast also makes a common-mode shift observable. Both
cases delimit applying the linear liveness rule across graph
boundaries.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49809276627)
checks the basis liveness, finite-rounding witnesses, eight
numerical tiles, 59,868 periodic dependency inequalities, and
80 repeating schedules. The [archive index](index.json) binds
the inputs and implementation. An equally fused implicit-im2col
baseline would use a 3×4 contrast stencil; this experiment
compares Winograd variants. No hardware time, energy, or neural
task accuracy was measured.
