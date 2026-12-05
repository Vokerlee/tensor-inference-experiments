# Current source/weight scale ablations

Seven canonical compressed reports retain three full native probes, their
independent audits and the matched pooled summary. All 144 new NPZ containers
are preserved byte for byte. The manifests also retain eight logical execution
logs, both CSV tables and the upgraded POT/POT regression audit as supplements;
identical attachments share one physical file. Verification finds 155 logical
attachments and 150 unique physical attachments, plus seven gzip reports.

- [Pooled quality/work comparison](spatial-scale-control-summary-20261205/report.json.gz),
  [input CSV](spatial-scale-control-summary-20261205/inputs.csv),
  [operator CSV](spatial-scale-control-summary-20261205/operators.csv).
- [POT source / linear weights](spatial-pot-linear-quality-20261205/report.json.gz)
  and [independent replay](spatial-pot-linear-quality-20261205-audit/report.json.gz).
- [Linear source / POT weights](spatial-linear-pot-quality-20261205/report.json.gz)
  and [independent replay](spatial-linear-pot-quality-20261205-audit/report.json.gz).
- [Linear source / linear weights](spatial-linear-linear-quality-20261205/report.json.gz)
  and [independent replay](spatial-linear-linear-quality-20261205-audit/report.json.gz).
- [Upgraded POT/POT regression audit](spatial-winograd-digit-quality-audit-v2-20261205/report.json)
  references the original arrays in the
  [earlier capsule](../2026-12-05-spatial-digit-quality/README.md); they are not
  copied again. Restore that capsule and its hash-bound parent inputs as well.
- [Interpretation and rerun commands](../../2026-12-05-spatial-linear-controls.md).

`index.json` records original JSON/source identities; `evidence.json` maps every
logical attachment to its retained physical file. Shared logs must be resolved
through that map. The original source reports, captured operands and checkpoint
are hash-bound dependencies, not embedded copies. Preserved statistics establish
frozen-operator numerical/work evidence, not final-network quality or hardware
energy. Archive verification checks preservation rather than scientific validity.
