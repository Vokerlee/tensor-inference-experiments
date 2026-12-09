# Paired-rounding support and probability evidence

The capsule preserves all statistics from twelve existing matched LTX source
captures and both executed producer versions. No checkpoint, activation
capture or model output is copied into it. The final per-vector arrays are
stored once; removing the added dyadic fields reconstructs every initial NPZ
byte for byte, checked against its original SHA-256.

`manifest.json` binds all members, executed source versions and public source
revisions. Resource logs include the initial numerical probability estimate,
the directed/integer extension and the complete independent raw-input audit.
The two versions repeat the same inputs and are not independent samples.

From the experiments repository root, with the pinned Python dependencies:

```sh
python3 reports/statistics/2026-12-09-paired-rounding-reuse/audit.py
```

This verifies every member hash, reconstructs the original NPZs, replays all
122880 stored vector records and exact probability budgets, and independently
checks the scalar probability envelope on all 67011 normalized BF16 values
in the declared domain. It uses Torch's native FP8 format and exact fractions.

The preserved `scripts/audit_paired_rounding_bounds.py` additionally recomputes
all brackets, support masks and statistics from the original twelve hash-bound
capture files. Those must already exist at their recorded paths. Passing the
final result directory to that script performs raw-input replay; it neither
loads a model nor downloads missing assets. Its successful full receipt is
archived separately from the portable stored-statistics audit above.

The universal disjoint-support statement and the stronger product-marginal-law
probability statement have different scopes. Neither establishes task quality,
finite RNG implementation, accelerator latency or energy savings. Recorded
jobs use 3 GiB maximum memory, 2560 MiB high threshold, no swap, two CPUs and a
live Windows free-space floor of 4 GiB; apply comparable limits to replay.
