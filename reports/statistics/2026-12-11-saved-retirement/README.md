# Complete posterior-gate and fallback-price prescreen

Actual [run 48788359550](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48788359550),
job 149994517447, attempt 1 passed 11 tests, the complete producer and the
independent scalar/count auditor. Numerical source:
`40c03bcac91cf7f3b719baa5e32abdbe4b340a26`, retained by immutable tag
`snapshot/saved-retirement-2026-12-11`.

All 20 cases and 1,888 rows remain, with every original width, budget and risk.
The audit checks 1,631,232 row-region and 17,280 cohort-region decisions,
radius identities and weighted cost aggregates. Earlier oracle-admission
counts are preserved. Previously audited hash-bound MGF profiles are inputs;
they were not regenerated or reinterpreted as new neural measurements.

- `evidence.zip`: 2,176,217 bytes, 29 members: report, audit, all 20 case NPZ
  files and seven executed producer/helper source snapshots.
- `manifest.json`: exact member/input/output identities and original raw-log
  SHA-256 and length.
- `audit.json`: separate actual-report validation receipt.
- `runner.json`: run identity, resource caps, source hashes and the separately
  validated log-archive helper's immutable revision/hash.
- `run-log.json.gz`: 25,854 bytes of **lossless log metadata**. Its literal
  timestamps, BOM segments and stderr combine with base64 slices of the
  existing `evidence.zip` to reconstruct the entire original 2,968,515-byte
  log exactly. It avoids storing a second copy of the large result payload.

Capsule SHA-256:
`340c0d6a21cbd598348346ad7f573ae0f778f77af0c0089eaee84ab63d542e0f`.
Report SHA-256:
`a6b3510ad82fac8475c5d29b4db16138071ceae5e9d71e636eab5eaa6f54b6fc`.

The report indexes all four methods, receiver/bias variants and price scenarios.
Each case retains row/cohort squared radii and uint8 categorical region arrays.
Family aggregates retain all region counts, native demands and normalized
cost lower/upper bounds; negative observer headroom is recoverable as one
minus cost and is not clipped away. Source/result/weight bytes and scalar
norm work are separate from the unmeasured observer cost.

For numerical replay on a suitable host using the immutable numerical source
and its owning dependency pins:

```sh
python -m pytest -q -p no:cacheprovider tests/test_retirement_headroom.py
python scripts/probe_saved_retirement.py --output results/saved-retirement-replay
python scripts/audit_saved_retirement.py results/saved-retirement-replay
```

The input capsules are tracked in that source. For archived-output audit,
verify all manifest hashes, extract to a new owned directory below `results/`,
then run the auditor on that directory. The embedded snapshots alone do not
constitute a complete dependency closure; the source tag retains the separate
auditor dependencies, tests and workflow. Manual hosted replay selects
`diagnostic=retirement` with the full source SHA.

For exact log reconstruction, use `scripts/research_log_archive.py` from
revision `1c25da9ed454572e0c9f21d73cb40784235fb293` recorded in `runner.json`.
This standard-library helper was added after the numerical run and validated
locally by byte-exact reconstruction, without importing arrays or numerical
packages. It is not claimed to be part of the numerical source tag.

```sh
python scripts/research_log_archive.py restore \
    reports/statistics/2026-12-11-saved-retirement/run-log.json.gz \
    reports/statistics/2026-12-11-saved-retirement/evidence.zip \
    /tmp/saved-retirement-original-job.log
```

The output must be a new file. Reconstruction checks the original log hash
and byte count. The hosted runner used no model downloads or artifact/cache
uploads; local processing handled only bytes, metadata and hashes.

This is an ideal-reference prescreen with zero additional finite-kernel
allowance and no actual candidate draws/live gate. It establishes neither
an implemented joint RNG law, native certificate, final-task accuracy nor
device energy/speed. See the [interpretation report](../../2026-12-11-saved-retirement.md)
for the failed strict-budget payback and limited wider-budget opportunity.
