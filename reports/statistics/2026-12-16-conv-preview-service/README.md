# The service cost of acquiring a four-tile convolution preview

The [selective-refinement experiment](../2026-12-16-conv-selective-refinement)
gave the selector all four coarse observations before choosing a
hardware implicit im2col or Winograd sequence. This replay charges
for reading all four raw activation patches before any lowering-
dependent stage. It keeps the 16 four-tile SANA/LTX cohorts,
synthetic filters, fixed INT8 prefix choices, two receiving
joins, exact reference normalization and two producer service
regimes. Each complete raw patch read occupies 16 model slots.
The coarse statistics can finish at the final read with no
separate arithmetic charge. Fine observation of a selected patch
still charges eight slots after that patch is ready for execution.

| Preview layout | Available raw slots | Retained at the decision | Full raw reads per cohort |
| --- | ---: | --- | ---: |
| Reread | 2 | None | 8 |
| First retained | 2 | Tile 0 | 7 |
| Edges retained | 2 | Tiles 0 and 3 | 6 |
| All resident | 4 | All four tiles | 4 |

Each raw slot carries the declared 16 KiB patch representation.
The all-resident layout provisions 64 KiB of this raw storage.
Input records stay allocated until their tile's last matrix
issue. A skipped read advances the dependent service without
advancing the physical bank clock. A later tile that needs a
reread waits for a real input slot release.

The experiment replays the prior coarse-optimal, full fine,
oracle subset, unguarded and guarded schedule choices under
each layout, holding their observer masks fixed. The all-resident
case also reoptimizes over the original action menu and all
relevant fine observer subsets. Since all tiles are immediately
available at the common gate, that timed optimum lower-bounds
the same plan family under smaller raw storage and the same
source preview. Compare against the fastest all-wide sequence,
using only prefix-zero choices and regular on-demand reads
without the four-tile preview. This all-wide control is exact
in the declared numerical model.

## Results

The table counts times strictly lower than the no-preview
all-wide control, out of 32 cases per readout.

| Policy and layout | Sum | Contrast |
| --- | ---: | ---: |
| Prior guarded plan, free supplied preview | 26 | 4 |
| Prior guarded plan, reread all | 8 | 0 |
| Prior guarded plan, retain first | 8 | 0 |
| Prior guarded plan, retain first and last | 4 | 0 |
| Prior guarded plan, retain all | 8 | 0 |
| Reoptimized coarse, retain all | 8 | 0 |
| Reoptimized selective observation, retain all | 9 | 1 |

Under the all-resident mandatory preview, selective observation
improves on the reoptimized preview-based coarse optimum in
six cases per readout. Most of those improvements do not recover
the time already spent acquiring the overview. The best
observed contrast case is a positive-filter SANA/4 setting
at 343 slots with reoptimization and full raw residency, versus
346 for no-preview wide execution. Its all-resident coarse
time is 394. Replaying the previously selected guarded sequence
under the same layout gives 364.

Keeping both edges saves two reads relative to rereading all,
but pins a slot with the last tile while the middle tiles
still need source service. The old guarded plan is slower
than the old coarse plan in 18 settings per join under this
layout. For a signed LTX-256/9 sum case, both plans take 406
slots when rereading all. With the edges retained, the previous
coarse plan still takes 406 and the previous guarded plan
takes 422. The previously certified timing guard therefore
needs reevaluation after input residence changes. In the
all-resident and full-reread layouts, the frozen guarded plan
retains four improvements and no regressions against the
frozen coarse plan.

The independent checker reconstructs preview slots, per-slot
releases and bank reads, then evaluates the downstream
precedence graph. It verifies 85,698 join/choice combinations,
50,844 resident timing checks and 1,280 frozen plan
timelines. The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49756771338)
and [verification index](index.json) retain the complete replay.
The timing comparison is for drained cohorts and the declared
raw service, with no overlapping preceding producer, physical
hardware timing, energy, task accuracy or policy search cost
measured here.
