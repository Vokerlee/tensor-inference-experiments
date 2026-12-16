# Partial reference-scale observations in timed convolution

The matched receiver and finite candidate menus in the
[pooled-error experiment](../2026-12-16-conv-pooled-error-service)
compare hardware implicit im2col, hardware Winograd F(2,3) and their
mixtures on a shared matrix array. They use captured BF16 activation
patches from SANA and LTX, declared synthetic filters and a spatial
ReLU receiver. The timing model includes the bank, conversion,
matrix, return and vector stages, with two input slots and an
11,264-byte result budget. This replay keeps the refined result
lifetimes and two service regimes. It tests equal aggregate weights,
a normalized bound of 1/64 and a per-tile bound of 1/32.

The previous offline search used each exact reference amplitude
(A=max(F,lVert zVert_infty)), where (F) is a fixed positive
floor and (z) is the spatial preactivation. This replay replaces
(A) with a lower bound (L). Dividing a certified absolute error
bound by (L) safely upper-bounds its ratio to (A). Coefficient
ranges fixed by the filter and signed and absolute sums over
32 activation lanes enclose each reference output. The distance
of an enclosure to zero lower-bounds its output magnitude.
Using the maximum of these distances and the floor gives (L).

The observer may refine the widest tap intervals for one selected
spatial site across the four modeled outputs. It chooses the site
with the largest possible absolute output and orders its taps by
coarse interval width. These choices use the coarse enclosures.
Each probe replaces one tap interval by an exact dot-product
panel. The replay evaluates 0, 1, 3 and 9 probes at every tile.
The priced version waits two model slots for moment statistics
after raw readiness, then uses two K128 issues of the same matrix
array per 256-lane tap panel. It gates the lowering-dependent
stages. Probe coefficients are warm. Probe result traffic and
partial-product reuse are both absent from the model.

## Results

The table gives strict improvements over admission with the constant
floor for 32 service cases. The last column counts 64 tiles on
which the lower bound is at least half the exact amplitude.

| Observation | Faster with free observation | Faster with modeled price | At least half the reference scale |
| --- | ---: | ---: | ---: |
| 32-lane moments | 8 | 8 | 4 |
| Moments and 1 tap | 8 | 8 | 10 |
| Moments and 3 taps | 8 | 4 | 16 |
| Moments and 9 taps | 26 | 1 | 58 |

No priced observer matches the exact-scale optimum in any of
the 32 scenarios. With the constant floor, every retained
optimum is a Winograd-only sequence. With priced moments, five
retained optima mix paths. The selected sequence in a positive
SANA/16 case changes from four Winograd tiles at 346 model slots
to Winograd, Winograd, im2col, Winograd at 239. Nine probes recover
the exact-scale optimum of 219 slots when the observation is free,
and take 344 slots with the declared price. These are selected
minimizers in the archived candidate menu. Equal-time schedules
can have different lowering sequences.

The independent checker reconstructs each interval using a
positive/negative split of activation sums, validates each probe
against the exact reference construction and uses a separate
resource-graph replay with rational admission. It checks 198,564
timed admissible choices across 32 service cases. The first
hosted audit failed when serializing the summary because it used
an undefined name. The [successful rerun](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49750456693)
uses the corrected variable. The [verification record](index.json)
binds the source and retained results.

The filters, activation slices, receiver and service rates define
a controlled architectural comparison. The modeled slots and
observer charges give no device or energy measurement. A deployed
implementation needs an inexpensive absolute error certificate,
a feasible exact-probe datapath and validated downstream quality.
