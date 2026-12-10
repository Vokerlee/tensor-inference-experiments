# Complete finite decision evidence

`evidence.zip` stores the complete executed report, all 6561 state records,
all action reconstructions/errors, 18 complete policy arrays, source snapshots
and resource receipts. `manifest.json` binds every member and the capsule hash.

From the experiments root, under the usual resource limits:

```sh
python3 reports/statistics/2026-12-10-decision-information/audit.py
```

The wrapper verifies every member, uses temporary extraction and runs the
independent auditor. Only the standard library is required for replay; the
auditor imports no producer, policy evaluator, model or numerical library.
It uses Fraction rounding and set intersections to reconstruct all results.

This is a complete declared finite-domain test, not a sampled neural workload.
Abstract bit-label costs omit observation and hardware costs. No neural-task,
target timing, energy, or novelty result follows from these records.
