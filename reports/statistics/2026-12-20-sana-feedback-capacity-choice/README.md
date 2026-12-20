# Packed SANA feedback under a smaller result SRAM budget

The [FP16/INT8 panel comparison](../2026-12-20-sana-feedback-format-menu/README.md)
found a static mask covering the archived rows. A row-based oracle
with paid selection kept a smaller feedback reservation but was
slower at 1.5 MiB. This replay asks whether the capacity reduction
lets a different schedule win when the result SRAM is smaller.

## Matched alternatives

Reuse the validated FP16/INT8 choices at K8 and K16 and the same
SANA FC2, residual, LayerNorm and QKV dependency graph. The matrix,
vector and service rates remain unchanged. The result arena has
640 KiB, 656 KiB, 704 KiB or the reference 1.5 MiB. Calculate
the live reservation of the producer and bridge, the independent
QKV workspace and the normalized prefix together. The original
replay checks both selected schedules at 1.5 MiB through their
event hashes.

The fixed eight-panel mask can retile its M cohort to 128, 256,
320, 384, 448, 480 or 512 rows while preserving each row's K reduction. Compare
early QKV issue with phase-ordered issue. Offer the same physical
options to the repeated row oracle. Both pay for code payload,
metadata, packing and the local result port. The oracle pays one
vector tick per flag. The numerical headroom still comes from
the captured choices. No error predictor is supplied.

If the packed state exceeds the arena, the compiler may move a
whole packed group to global backing. The static menus try
moving groups from the front, from the end or by largest packed
size, to fit the budget with the fewest moves in that ordering.
Charge one write and one read per spilled group on the same DMA
as all other operands. Preserve the FP16 conversion and INT8
codec service. The model grants a direct streamed codec-to-DMA
path with the existing line-assembly scratch, which is an
optimistic control when choosing among the static routes.
The exact controls include whole-K cohort orders, panel order
through backing and FP32 K-window feedback with optional backing.
Use the same 900,000-tick objective for the first QKV tile.
The timed row oracle uses the aligned cohort sizes. The finer cohorts
are an additional static control.

A second static control stores the 512 power-of-two exponents for an
INT8 panel in one 512 B line across all groups of the cohort. This
replaces four per-group scale lines when using 512 rows. The codec
holds one line for reading the previous checkpoint and one for
assembling the next checkpoint. It reads the shared line at the
start of the panel and writes it at the end. Moving data to backing
leaves this small scale map available locally. The model prices the
extra assembly capacity and both scale-line transfers.


## Results

The table gives the fastest plan in each family meeting the first-tile
deadline. The static route uses the shared panel scale line under
the three smaller budgets. All listed winners use a 512-row producer
cohort. Whole-K orders and smaller cohorts remain in the comparison.

| Result arena | Static first tile | Static Q/K export | Oracle first tile | Oracle Q/K export |
| --- | ---: | ---: | ---: | ---: |
| 640 KiB | 878,127 | 2,964,062 | 877,988 | 2,963,784 |
| 656 KiB | 874,964 | 2,957,736 | 875,132 | 2,958,072 |
| 704 KiB | 866,200 | 2,940,208 | 866,193 | 2,940,194 |
| 1.5 MiB | 807,459 | 2,758,267 | 813,969 | 2,764,063 |

At 640 KiB the static plan uses 131,072 B of aggregate feedback
backing traffic, with two normalized rows retained. The oracle
uses no feedback backing and retains 14 rows. The difference in
export is 278 model ticks. Using independent group scales for
the static plan would have suggested a 7,538-tick difference.
At 656 KiB the compact static plan fits with no feedback backing
and finishes 336 ticks earlier. At 704 KiB the schedules differ
by fourteen ticks at export. With the first-tile deadline removed,
the fastest static schedule finishes earlier at every tested capacity.

The capacity advantage therefore survives as a difference in
backing traffic and normalized rows. Its effect on the end boundary
is small under these controls. A different bandwidth or graph may
make that traffic critical. The result uses repeated captured width
choices, an estimated selector, declared port rates and tested
layouts and schedules. It makes no claim about native numerical
accuracy through QKV, or global optimality over arbitrary tile
sizes, schedules and coding layouts.

## Reproduction

Run `python3 scripts/sana_feedback_capacity_choice.py --output /tmp/sana-capacity.json`
with the pinned NumPy version. The [first capacity replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50587705047)
and [finer tiling and scale-line replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50587922217)
agree on the overlapping schedules. The final [result](result.json.gz)
was generated from `snapshot/sana-feedback-capacity-choice-20261220`.
