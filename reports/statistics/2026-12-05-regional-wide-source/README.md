# Wider current-region source precision

- [Complete frozen-operator screen](regional-wide-source-20261205/report.json.gz):
  all 48 operators, four source precisions, original W8 preparation, every group
  code/scale/integer/output identity, metrics and presence-derived obligations.
- [Independent replay](regional-wide-source-audit-20261205/report.json.gz):
  35389440 integer group values, 18087936 FP32 values and 192 quality records.
- [Native log](regional-wide-source-20261205/execution.log) and
  [audit log](regional-wide-source-audit-20261205/execution.log).
- [Native job](regional-wide-source-20261205/job-state.json) and
  [audit job](regional-wide-source-audit-20261205/job-state.json) preserve commands,
  public source commits, terminal states and resource limits.
- [Interpretation and rerun commands](../../2026-12-05-regional-wide-source.md).

All 48 small NPZ containers retain complete per-region squared-error arrays.
Full codes and outputs are regenerated from pinned existing parents and checked
by identity, avoiding another encoded model/output dataset. The eight-bit
regression checks original integer groups and retired FP32 outputs directly.
`index.json` retains two canonical compressed reports; `evidence.json` maps 52
attachments. Local completed attachments use hard links and must remain immutable.
Preservation verification does not establish hardware or final-network results.
