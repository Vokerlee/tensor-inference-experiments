# Full post-transform precision controls

- [Completed producer](winograd-post-precision-v2-20261205/report.json.gz):
  48 operators × five precision pairs; all outputs, scales and per-region errors.
- [Completed independent replay](winograd-post-precision-audit-v3-20261205/report.json.gz):
  176947200 integer values, 22609920 floating outputs and 240 quality records.
- [First aborted probe checkpoint](winograd-post-precision-20261205/report.json.gz)
  is retained unchanged with its `status: running` checkpoint. Its
  [terminal queue record](winograd-post-precision-20261205/queue-state.json)
  and [log](winograd-post-precision-20261205/execution.log) establish the failure;
  it produced no operator output containers.
- [Second queue record](winograd-post-precision-v2-20261205/queue-state.json)
  records successful numerical execution followed by the initial failed audit.
  That [audit log](winograd-post-precision-v2-audit-20261205/execution.log) and the
  [successful corrected audit log](winograd-post-precision-audit-v3-20261205/execution.log)
  are preserved. No completed output arrays were changed for the pooling fix.
- [Interpretation, limitations and rerun commands](../../2026-12-05-winograd-precision-controls.md).

The capsule has three canonical gzip reports and 54 logical/physical attachments:
48 NPZ containers, four logs and two terminal queue records. The manifests bind
all original hashes. Native operand captures, the regional comparison and model
checkpoint are existing hash-bound dependencies, not copied datasets. Use the
existing archive restore tool to recover logical paths, and restore those
parent capsules as well. Archive verification establishes preservation; the
separate audit establishes the recorded local numerical/work checks.
