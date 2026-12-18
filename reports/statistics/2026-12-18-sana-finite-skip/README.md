# Finite carrier decisions before the shared skip arrives

This replay uses the same 896 native BF16 rows from 56 SANA-Sprint calls
as the [gated-carrier comparison](../2026-12-18-sana-gated-carrier).
The modeled vector receiver rounds the product with the timestep gate to
BF16, then rounds the addition of the shared skip to BF16. The carrier
candidates use the same contiguous N128 panels, covered INT4, INT8 and
E4M3 codes, and original BF16 fallback. The metric is the relative norm
of the completed finite residual error. Prefix credit starts with a
lower bound on that reference energy from a four-byte upstream skip
norm. Exact finite reference energy replaces the lower contribution as
the full skip becomes available.

## An increment bound for the common late operand

For a fixed lane let \(a\) and \(b\) be the two already rounded gate
products. The error is the difference of the rounded sums of those
products with the same unknown skip. When \(a=b\), the difference
vanishes on the whole skip domain. A peak descriptor bounds the
remaining error by the product difference plus a worst-case rounding
pitch for the sum. Grouped peaks use smaller ranges on four
contiguous groups. A code-free control bounds the product before
rounding from the codebook gap and uses monotone rounded endpoints.
The experiment only reconstructs its candidate codes to verify the
resulting bound.

A finer skip descriptor puts each coordinate in one of four
magnitude classes relative to the panel's maximum binade. The first
three classes fix the skip lattice in that lane. Split the allowed
positive and negative intervals where either sum reaches a different
rounding pitch. Within a fixed-pitch piece, the difference repeats
every twice the coarser pitch. Evaluating lattice neighbors of the
coarser transition points gives the exact maximum on that piece,
including ties. The fourth class uses a conservative peak envelope.
A cheap band control evaluates two tie parities when both rounded
paths keep the skip spacing throughout the interval. These bounds
maximize per lane independently. Full known-skip arithmetic is a
favorable oracle for the numerator.

The norm-constrained rule reuses the same skip norm and peak to
couple the lane bounds. For each dyadic multiplier, charge the
shared norm upper bound and the maximum penalized lane cost over
the thresholds of its pitch envelope. This is a conservative dual
bound on the sum of errors, with zero and six positive multipliers
in the tested menu. Its input metadata cost is the same as the
independent peak rule.

## Exact escape entries

For a fixed code scale and a given error allowance, an escape entry
retains a lane's original BF16 value. The other candidate codes and
their certified charges are unchanged. Uniform entry prices make
the largest certified charges optimal to remove first for any
given count of escape entries. Escape entries are appended to a
complete base payload. An escaped panel adds one count byte and
three bytes per entry, including the index. The selection compares
all feasible counts with exact BF16 storage at the same prefix credit.
This is a fixed-scale, current-panel optimum. It does not time the
candidate computations, ranking, or the on-chip handoff.

## Equal-location byte comparison

The table fixes three panels of skip delay and includes nine metadata
records per row. The dense BF16 carrier has 2,304 B and sends no
metadata. The basic peak and joint-energy policies use 6 B of
metadata per panel. The full band descriptor uses 38 B. Each
policy selects a legal format using its own accumulated credit.

| Relative budget | Peak only | Four grouped peaks | Code-free grouped peaks | Exact band increment | Joint energy with peak | Known-skip oracle |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1/128 | 1,834.43 | 1,822.68 | 1,879.61 | 1,929.70 | 1,712.38 | 1,312.73 |
| 1/256 | 2,151.70 | 2,124.98 | 2,224.55 | 2,059.52 | 1,941.71 | 1,509.26 |
| 1/512 | 2,337.33 | 2,358.98 | 2,399.62 | 2,353.22 | 2,257.17 | 1,682.16 |

The shared-energy bound improves the tested peak-only policy at
the same metadata size in each of these profiles. At 1/256 it
saves 362.29 payload-plus-metadata bytes relative to the raw
carrier. At 1/512 the remaining byte advantage is 46.83.
Unlike the earlier real-arithmetic guard, each finite bound is
compared with the two-round reference and includes exact zero
when the rounded gate products agree. An improvement in total
payable bytes does not time the support calculation or measure
device energy. The known-skip oracle does not supply an early
implementation.

## The current-panel optimum can worsen later panels

Allowing escapes in the greedy selector does not guarantee a smaller
row. At three panels of skip delay and 1/128, the finite peak mode
moves from 1,834.43 to 1,905.81 B with escapes, despite being
locally no worse for the same current credit. Smaller early messages
can spend more credit and leave fewer choices later. At 1/256
the known-skip oracle moves in the opposite direction, from 1,509.26
to 1,438.31 B, when allowed to use escapes.

A second policy preserves a shadow baseline ledger and requires
each panel to cost no more in charged error than its baseline
decision. The baseline choice always remains feasible, by induction
on spent credit. Choosing the least-byte eligible option then
preserves or improves the byte count at each panel. In the archived
runs this constraint admits zero escapes for all tested causal
peak, grouped-peak and code-free peak profiles. It has only negligible
savings in the known-skip oracle. This verifies the dominance property
and gives a negative result for narrow escapes under that particular
conservative selector. It leaves joint allocation across panels and
different exception packing open.

## Verification

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50206307966)
checks 120,834 finite-increment and energy-envelope cases and
18,432 exhaustive exception-count controls. Across 896 native rows
it verifies candidate bounds against literal two-round BF16 receiver
arithmetic and checks prefix admission and baseline dominance.
All five successful runs agree on their overlapping numerical
records. The [archive](index.json) binds 69 frozen source and input
objects and five hosted logs. Timing, energy, native kernel
arithmetic and full-model quality remain outside this replay.
