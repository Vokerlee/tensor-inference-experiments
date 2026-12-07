# Integer-center fusion — 8 December 2026

Five immutable statistical payloads with original/payload/compressed hashes in
[index.json](index.json). No model, source, output or image arrays are included.

- [SANA frozen receivers](results/fused-center-sana-receivers-20261208/report.json.gz): 56 calls, all fixed modes/limits and exact dense/reference identities.
- [LTX frozen receivers](results/fused-center-ltx-receivers-20261208/report.json.gz): 12 original full-row inputs and unchanged source/output identities.
- [SANA complete trajectories](results/fused-center-sana-trajectory-20261208/report.json.gz): both original sparse trajectories, historical native gates and complete changed projection records.
- [Matched audit](results/fused-center-audit-v2-20261208/report.json.gz): unchanged matrix/weight/source work, declared vector/scalar differences and historical instrumentation boundary.
- [Resources](results/fused-center-resources-20261208/report.json.gz): tests, all campaigns, corrected initial audit rejection and negative integrity checks.

See the [arithmetic and cost comparison](../../2026-12-08-fused-integer-center.md).
From the repository root, verify with:

```sh
python3 scripts/archive_statistics.py --verify --output reports/statistics/2026-12-08-fused-integer-center
```
