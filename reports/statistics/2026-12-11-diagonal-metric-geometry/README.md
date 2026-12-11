# Prepared source metrics and exact condition-target witnesses

The 321,304-byte capsule retains the full report, all 18 spectra and metric
coefficient vectors, all six dyadic witness vectors, their exact product
vectors, rational bounds and the independent audit. It has eight members and
contains no raw checkpoint weights or activations. The committed
`scripts/full_operator_cases.json` identifies the same pinned model revisions
as the earlier complete-operator control. Only 41,877,504 selected weight bytes
were read remotely; their hashes and scales match the earlier inputs exactly.

`manifest.json` binds every member and the complete capsule. `audit.json`
records independent replay of 18,432,000 exact integer product terms and all
spectra. Eigenvalues remain numerical diagnostics. Exact necessary target
exclusions concern the real fixed dyadic W8 operator and every positive
source-diagonal metric, not finite device accumulation or arbitrary policies.

`runner.json` binds the successful immutable source/tag, original dependency
owners, actual run and resource limits. `run-log.json.gz` and `evidence.zip`
reconstruct the exact successful job log with `research_log_archive.py restore`.
The failed predecessor is separately pinned and its full log is retained in
`failed-signed-zero-run.log.gz`. It stopped on strict weight byte identity
before certificate replay. No result capsule was emitted from that failed job.
The corrected rerun retains all six complete outputs; no local numerical audit
or model download was used to obtain them.

Read [the interpretation](../../2026-12-11-diagonal-metric-geometry.md) before
using the bounds or treating metric conditioning as an admission improvement.
