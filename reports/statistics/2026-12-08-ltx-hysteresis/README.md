# Current-grid deadband hold curves and ordinary-width controls

[Index](index.json) preserves four complete payloads: all live deadband curves,
additional fixed-width controls, the initial 7/8-bit allocation comparison and
the stronger 2–8-bit comparison. No numerical records are removed from the
initial comparison when the stronger control is introduced.

Each width visits the same twelve existing contiguous LTX inputs, independent
CFG branches, K256 groups and sixteen-row resets. Caps .5/.625/.75/1/1.5 are
normalized absolute error limits, not relative source-error or task budgets.
RNE zeros remain zero; retained operands survive zero bypass. The .5 cases
match the complete [nearest-tie controls](../2026-12-08-ltx-tie-holds/README.md).

The audit checks 32,805 scalar sequence/cap combinations and recounts all
145,920 saved family records. The multiwidth control uses an offline convex
relaxation with one ordinary precision choice per cohort; its final fractional
cohort is not executable. Thirty-two constructed small allocations agree with
independent exhaustive complete-plan mixing.

[Evidence](evidence.json) binds all seven prototypes/helpers, historical source
hashes, successful bounded jobs, complete live totals and the stronger control.
Only successful complete numerical runs are archived here. The first attempt
was rejected before producing evidence because experiment sources were dirty;
its private failure log is not a scientific result.

To reproduce, place the preserved sources together with repository `scripts`
on `PYTHONPATH`. Run the live curve and static controls, then the two audits.
The audits also read the earlier nearest-tie capsule. Original hash-bound
source inputs are required; weights, new capture and model execution are not.

Input-change events, source error, offline bounds, receiving quality and
physical energy are separate quantities.
