# Actual conditional sign-bank sampling evidence

The 4,160,200-byte `evidence.zip` contains 12 members: report, independent
audit, eight case arrays and two family arrays. `manifest.json` binds each
member and all input capsules. No full model or raw parameter file is stored.

Case arrays preserve four complete candidate outputs and their 1,024-bank
projection energies at all nine declared counts. Admissions and intervals
have candidate, calibration, probe risk, relative budget and count axes.
`probe_failures` compares projection energy with its candidate-norm ceiling;
these counts do not validate native probe risk. Actual error/norm/radius
energies are retained separately. Nearest-even is explicitly a control without
the stochastic source certificate.

`valid_plans` has layout/count axes. `cost_intervals` has candidate, layout,
paired price, calibration, probe risk, budget, count and interval axes. The
last axis is lower / empirical point / upper cost. Invalid coefficient plans
are NaN and cannot become free probes. Family arrays retain issue-weighted
always-probe and optimistic selective-acquisition intervals on the same axes.
Seeds, batch law, comparison count and all contracts are in the JSON report.

`audit.json` records independent replay of 32 candidates, 32,768 banks and
294,912 selected energy values. The auditor regenerates candidate grids using
another count formula, reverses projection products, reduces selected prefixes
separately, and verifies all admissions, confidence bounds and price controls.
Parameter receipts must equal those already audited for the full-output input.

`runner.json` binds the actual successful run/source/tag, owning package pins,
source hashes and resource bounds. `run-log.json.gz` plus `evidence.zip`
reconstructs the exact successful log with `scripts/research_log_archive.py
restore`. `failed-48813270031.log.gz` and `failed-48813650341.log.gz` are exact
gzip archives of setup failures; runner metadata identifies both source tags.
No failed-run result capsule is claimed. All archive restores were byte-checked.

Local processing used byte/hash/JSON operations only. The bounded hosted
runner performed all numerical work. Read the [interpretation](../../2026-12-11-norm-probe-sampling.md)
before treating conditional intervals as a source-risk or final-task result.
