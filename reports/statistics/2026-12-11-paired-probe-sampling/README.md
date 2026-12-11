# Actual paired probe sampling

The 4,730,196-byte `evidence.zip` retains the complete hosted result: the report,
eight case NPZ files, two family NPZ files and independent audit. It adds only
missing reference rows; candidate matrices stay in the authenticated parent
`2026-12-11-norm-probe-sampling` capsule. Parameters are not retained here.

Each case stores reference Y, joint error/reference energies at nine declared
counts, all-127-count moment/covariance summaries, every admission count,
separate probe-risk component failures, price minima and minimizing counts,
and packed count-42 decisions. Seeds and parent candidates regenerate all
unsaved projection prefixes. No favorable candidate or failed configuration
was omitted. The original source-shape report is retained separately in
`../2026-12-11-paired-invocation-scope/`.

`manifest.json` binds all members and inputs; `audit.json` records actual
independent replay. `runner.json` records the successful run, immutable source,
limits, package provenance, reproduction times and the failed initial test.
The failed run has its own source tag and exact gzip log; it produced no
numeric result. The corrected test asserts the actual shared-SRAM boundary;
no admission threshold or price constraint was relaxed.

`run-log.json.gz` losslessly preserves the successful raw job log through
literal metadata and offsets into the existing capsule, avoiding a second
base64 copy. Restore it with the recorded `scripts/research_log_archive.py`
revision and `evidence.zip`; the reconstructed bytes must match the runner
record. No cache or artifact uploads were used. Hosted time is reproduction
time, not target-chip performance. See `../../2026-12-11-paired-probe-sampling.md`
for the result and its limits.
