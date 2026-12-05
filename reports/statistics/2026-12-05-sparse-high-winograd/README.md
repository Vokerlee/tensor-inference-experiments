# Exact sparse high-weight substitution

- [Native report](sparse-high-winograd-20261205/report.json.gz): six fixed-selector
  routes for all 48 frozen operators, 53084160 integer mode values checked.
- [Independent audit](sparse-high-winograd-audit-20261205/report.json.gz):
  8847360 direct integer values, all 4320 packets and all routing/padding/bank
  ledgers. Every route output identity is bound to the canonical parent values.
- [Native log](sparse-high-winograd-20261205/execution.log),
  [audit log](sparse-high-winograd-audit-20261205/execution.log),
  [terminal bounded-job record](sparse-high-winograd-20261205/queue-state.json).
- [Interpretation and reproduction](../../2026-12-05-sparse-high-winograd.md).

All 48 logical NPZ containers preserve actual ELL index/value/header bytes.
Identical programs share 24 physical NPZ containers; resolve logical paths with
`evidence.json` or the existing archive restore tool. There are 51 logical
attachments, 27 physical attachments and two canonical gzip reports. Unchanged
parent integer arrays remain in the
[linear-scale capsule](../2026-12-05-spatial-linear-controls/README.md), with
original captures and model checkpoint bound by their existing hashes.

The audit independently checks canonical direct outputs and binds new mode
identities; it is not a second sparse-executor run. Evidence preservation is
separate from that numerical/work audit, and neither establishes target
cycles, energy, gather hardware availability or modified-network quality.
