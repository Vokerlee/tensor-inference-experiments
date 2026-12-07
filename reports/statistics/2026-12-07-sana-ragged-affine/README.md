# SANA-Sprint ragged affine evidence — 2026-12-07

Five immutable statistical JSON payloads, with original payload and compressed
hashes in [index.json](index.json). No checkpoint, activation or output tensors.

- [Frozen receivers](results/sana-ragged-mean-receivers-v2-20261207/report.json.gz): all56 calls, nine controls, all1152 output columns.
- [Complete trajectories](results/sana-ragged-trajectories-20261207/report.json.gz): native historical/repeat gates and all nine two-step controls.
- [Fresh repetition](results/sana-ragged-repeat-20261207/report.json.gz): independent process, native gates and two exact repeated controls.
- [Evidence audit](results/sana-ragged-audit-20261207/summary.json.gz): counts/grid joins, repeat equality and pooled errors.
- [Resources](results/sana-ragged-audit-20261207/resources.json.gz): bounded execution, initial M16 failure and successful tests.

See the [comparison and limitations](../../2026-12-07-sana-ragged-affine.md).
Verify with `python scripts/archive_statistics.py --verify --output reports/statistics/2026-12-07-sana-ragged-affine` from the repository root.
