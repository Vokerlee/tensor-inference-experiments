# Executed one-sided post-transform precision controls

- [Complete native report](one-sided-post-precision-20261205/report.json.gz):
  three controls on all48 operators, every integer/FP32/code/scale identity,
  actual digit work, per-region metrics and copied matched reference points.
- [Independent replay](one-sided-post-audit-20261205/report.json.gz):
  106168320 integer values, 13565952 FP32 values and144 quality records.
- [Native log](one-sided-post-precision-20261205/execution.log),
  [audit log](one-sided-post-audit-20261205/execution.log),
  [native job](one-sided-post-precision-20261205/job-state.json) and
  [audit job](one-sided-post-audit-20261205/job-state.json).
- [Interpretation and reproduction](../../2026-12-05-one-sided-post-precision.md).

Two canonical compressed reports and52 attachments retain all48 small NPZ
per-region statistic containers plus both logs and terminal commands. Full code
and output tensors are regenerated from existing hash-bound parents and verified
by identity, avoiding another encoded model/output dataset. Complete local
attachments use hard links and must remain immutable. Archive verification
checks preservation; the independent replay checks numerical/work assertions.
Neither establishes final-network quality or hardware cycles/energy.
