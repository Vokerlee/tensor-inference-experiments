# What the existing BF16/FP8 decisions and packing experiments measure

This is a source and evidence readback, not a new experiment. The November
campaigns already distinguish precision selection, reduction boundaries,
M-row ordering and format residency. Treating them as one packing decision
would misattribute both numerical changes and potential hardware savings.

## Decision and execution units

| Change | Implemented unit | What can change | What the comparison does not establish |
|---|---|---|---|
| BF16 versus paired FP8 | One current K256 source slice and one N128 output window, shared by the chosen M cohort | Operand representation and one K256 result instead of two K128 results | Native FP8 execution, target cycles or energy |
| Cohort32 versus cohort1 | Acceptance across M rows, with the same K256 score definition | Which rows select FP8 and therefore the modified network's outputs | A benefit caused by reordering identical decisions |
| Natural versus bounded partitioned row order | The next available M-row window under frozen decisions | Mode runs, gather/scatter and declared format-residency requirements | A further quantization-quality improvement |
| Paired versus split FP8 | The same K256-encoded operands, retired through one K256 or two K128 products | Finite accumulation boundaries and subsequent network trajectories | A stronger baseline than feasible uniform paired FP8 |
| Causal format-setup replay | Preserved eligibility windows within a declared resident phase | Hypothetical setup/service costs and additional BF16 fallbacks | Outputs or quality of the changed network policy |

The [implementation](../scripts/paired_precision_reference.py) encodes the
complete current slice before selecting a mode. The max/L1 selector and the
[moment selectors](../scripts/precision_moments.py) evaluate that slice
directly. They do not construct the decision by accepting two independent
K128 halves. In particular, existing FP8 product fractions cannot be read as
measured marginal half-eligibility rates. A separate half-based controller
would need its own compatible-scale and joint-error contract and evidence.
The joint selection is also present in recorded row-campaign source
`0b373ebba66f5588dfde03cdd2fd04b354f382af`; the row executor was checked in
phase-campaign source `711d64d0148841f903504467c51f50bdf9f66740`.

The source loop keeps K in its original order. The
[row scheduler](../scripts/row_precision_schedule.py) groups M rows by their
already selected mode and restores their output positions. It does not make
different logical dot products into one K sum. The proposed native geometry
remains K128/N128 for BF16 and K256/N128 for FP8, with streamed M rows and
128 FP32 output scalars.

## Existing evidence and its consequence

The [initial max/L1 campaign](2026-11-23-paired-precision.md) retains almost
all work in BF16 at strict tested thresholds. The later
[complete adaptive archive](statistics/2026-11-23-adaptive/README.md) already
contains centered/diagonal moment comparisons, six cohort/row runs, complete
resident-phase traces and a separate 1000-image ConvNeXt-V2 holdout. These are
completed historical experiments, not pending designs.

The [limitations register](limitations-and-negative-results.md) records the
result: per-row decisions expose more FP8 work and bounded ordering reduces
mode changes, but mixed formats require additional weight capacity. The
1000-image classifier comparison does not establish a quality advantage over
uniform FP8. The more complex centered score does not clearly outperform the
cheaper diagonal control. More eligible rows alone do not justify another
controller or show that its complete cost beats the fixed low-precision path.

Full-model row campaigns use the dense-candidate numerical oracle with
BF16-reconstructed FP8 operands. The optional gathered executor is a separate
software contract; its existence does not make those full-model runs packed
FP8 hardware executions. See the [row schedule](../docs/row-precision-schedule.md)
and [moment contract](../docs/precision-moments.md) for the corresponding limits.

The [format-setup replay](../docs/format-residency-replay.md) retains the
eligibility stream from a particular numerical policy. If its causal strategy
serves additional rows in BF16, applying that strategy to a network could
change later activations and decisions. Replay cost checks therefore remain
conditional on the frozen stream; they cannot supply missing full-model
quality evidence for that different policy.

No historical outputs, statistics, source snapshots or counter definitions are
changed by this readback. No new numerical validation, native accumulator
model, hardware benefit or algorithmic novelty is claimed.
