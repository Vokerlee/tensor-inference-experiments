# Compatible INT32 receiver evidence — 2026-12-07

Three immutable statistical payloads; original/payload/compressed hashes in
[index.json](index.json). No model, activation or output tensors.

- [Width certificates](results/compatible-width-screen-20261207/report.json.gz):per-window positive sums/decisions and historical observed prefixes.
- [Actual INT32 replay](results/compatible-int32-replay-20261207/report.json.gz):all 48 operators/270 receiving groups, exact historical integer/FP32 identities and metrics.
- [Resources](results/compatible-width-resources-20261207/report.json.gz):tests, certificate/replay runs and complete 342-test regression, no OOM.

See the [arithmetic and memory boundary](../../2026-12-07-compatible-int32-receiver.md).
Verify with `python scripts/archive_statistics.py --verify --output reports/statistics/2026-12-07-compatible-int32-receiver` from the repository root.
