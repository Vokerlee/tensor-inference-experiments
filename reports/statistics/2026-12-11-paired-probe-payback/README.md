# Paired-observation payback evidence

The 775,547-byte `evidence.zip` has 12 members: complete report, independent
audit, eight case arrays and two family arrays. `manifest.json` binds all
members and the input capsule. Only saved scalar error/reference energies
were needed. No directions, paired observations or new source draws were
invented. Read the [interpretation](../../2026-12-11-paired-probe-payback.md).

`admission_bounds` axes are candidate, total risk, error/reference risk split,
relative budget, count1..127 and lower/upper probability. `valid_plans`
retains positive lower-tail calibration and legal signed-byte slots. No
invalid count becomes a free observer. Exact case error/reference energies
are retained separately.

Case optimal costs have candidate, total risk, risk split, budget, preparation
scenario, paired-reference price and lower/upper cost axes. The count minimum
is taken separately for each endpoint, with both minimizing counts retained.
Family arrays preserve always-probe, selective fixed-count and per-case-count
optima. Full curves can be reconstructed from admission bounds and the stated
native issue-price formulas. These are analytic probability/cost bounds, not
Monte Carlo confidence intervals or measured acceptance rates.

The report contains all 3,810 numerical calibration constants and risk labels.
The lower calibration uses a moment-based negative-Laplace proxy; the auditor
maximizes its Laplace threshold independently of the producer's binary-KL root.
`audit.json` records 243,840 replayed probability-bound pairs, all preparation
and memory profiles, cost envelopes, tied minima and family summaries.

`runner.json` binds the actual successful run/source/tag, owning package pins,
source hashes and resource bounds. `run-log.json.gz` plus the capsule restores
the exact original log with `scripts/research_log_archive.py restore`; byte
identity was checked. Local work was restricted to byte/hash/JSON processing;
all numerical work and tests were bounded and hosted.

Zero-preparation is explicitly unpaid. Reuse16/reuse64 are hypothetical and
not justified across diffusion feedback. Fresh same-array preparation is
charged to both branches. Byte capacity checks do not price memory energy,
weight loading, conversion, programming or arithmetic error. No native or
final-task certificate is established by these FP64 diagnostic tables.
