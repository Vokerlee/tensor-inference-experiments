# Sparse HIGH receiver evidence — 2026-12-07

Five immutable statistical payloads. [index.json](index.json) records source,
compressed and uncompressed hashes. No models or numerical activation/output
tensors are included.

- [SANA receivers](results/sparse-high-sana-receivers-20261207/report.json.gz):56 calls/all 1152N, three grids and four fixed limits.
- [LTX receivers](results/sparse-high-ltx-receivers-20261207/report.json.gz):12 inputs/all 256 rows/full K/first N128, historical dense byte gates.
- [Complete SANA trajectories](results/sparse-high-sana-trajectories-20261207/report.json.gz):native historical/repeat gates and two exact sparse/dense modified trajectories.
- [Joined counts](results/sparse-high-summary-20261207/full-summary.json.gz):all controls, whole-K versus valid support, complete trajectory matches.
- [Resources](results/sparse-high-summary-20261207/resources.json.gz):successful bounded probes/tests and zero OOM/kills.

See the [comparison and limitations](../../2026-12-07-sparse-high-receivers.md).
Verify with `python scripts/archive_statistics.py --verify --output reports/statistics/2026-12-07-sparse-high-receivers` from the repository root.
