# Saved-data finite probe and acquisition ceilings

`evidence.zip` preserves 1,572,680 bytes in 12 members: the complete report,
independent audit, eight case arrays and two family arrays. The input is the
previous 717,431-byte full-output capsule; no parameter payload is fetched.
Read the [interpretation](../../2026-12-11-norm-probe-ceiling.md) before reuse.

Each case retains `upper_acceptance` with axes calibration, probe risk,
count 1..127, 72 source configurations, four relative budgets and three input
widths; the shape is (2,3,127,72,4,3). `valid_plans` has layout/count axes.
The selected-count costs have layout, paired price, calibration, probe risk,
source configuration, budget and width axes. Count-and-width selection removes
the final width axis. Invalid encoded plans cannot become free probes.

Family arrays preserve always-probe and selective fixed-count minima and
minimizing counts, plus per-case count and count/width oracle choices. Case
ceilings and the declared geometries reconstruct the full price/count curves.
The JSON report defines all configurations and contains human-readable primary
examples and summaries, including both risk allocations and layouts.

`manifest.json` binds all member identities. `audit.json` records independent
replay of 5,266,944 admission ceilings and 762 calibration constants, using a
different calibration search. `runner.json` binds the successful actual run,
immutable source/tag, owning package pins, source hashes and resource bounds.

`run-log.json.gz` together with `evidence.zip` reconstructs the exact original
log using `scripts/research_log_archive.py restore`; byte identity was checked.
Local processing consisted only of byte/hash/JSON operations. All numerical
computation and tests ran on the bounded standard public hosted runner.

These are conditional upper bounds on admission and optimistic lower bounds
on issue cost. No actual sign banks were sampled, and no native arithmetic,
final-task fidelity or energy claim follows from a lower cost below one.
