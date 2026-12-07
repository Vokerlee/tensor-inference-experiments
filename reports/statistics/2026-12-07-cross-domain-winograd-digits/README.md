# Cross-domain Winograd digit screen — 2026-12-07

Five immutable statistical payloads; original/payload/compressed hashes in
[index.json](index.json). No model, activation or output tensors.

- [Full screen](results/cross-domain-decoder-screen-20261207/report.json.gz): 48 operators, 76 source groups, all fixed controls and actual filter/source contribution checks.
- [Independent count audit](results/cross-domain-count-audit-20261207/report.json.gz):literal matrices and integer loops, 2,432 controls.
- [Initial cost summary](results/cross-domain-cost-summary-20261207/report.json.gz):retained numerical analysis revision.
- [Cost summary with provenance](results/cross-domain-cost-summary-v2-20261207/report.json.gz):conditional resource intervals, explicitly excluding costs on both sides.
- [Resources](results/cross-domain-resources-20261207/report.json.gz):successful bounded runs and the initial test-budget correction.

See the [comparison and limitations](../../2026-12-07-cross-domain-winograd-digits.md).
Verify with `python scripts/archive_statistics.py --verify --output reports/statistics/2026-12-07-cross-domain-winograd-digits` from the repository root.
