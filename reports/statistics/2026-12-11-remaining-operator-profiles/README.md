# Complete remaining-operator profile evidence

`evidence.zip` contains report.json, audit.json, four weight profile NPZ files
and eight case NPZ files. No weight payload or complete Gram is retained.
`manifest.json` binds every member and all parent capsules. `runner.json`
identifies source, hosted limits, package ownership and source checksums.

All prefixes, both weight-only orders, exact/FP32-upward/numerical-spectral
metadata, candidates, tolerances, denominator controls, fixed and causal
stopping policies, and resource-price controls are retained. Numerical spectral
values and free complete reference norms are explicitly unpaid controls.
Metadata exactness does not certify native finite gates or task quality.

The standard hosted run passed nine tests and independent complete replay.
The primary profitable window has no admissions; negative cases are preserved.
See [the report](../../2026-12-11-remaining-operator-profiles.md) for scope.

`run-log.json.gz` losslessly references the already retained capsule rather
than duplicating its base64 body. With the recorded helper revision:

```sh
python scripts/research_log_archive.py restore \
    reports/statistics/2026-12-11-remaining-operator-profiles/run-log.json.gz \
    reports/statistics/2026-12-11-remaining-operator-profiles/evidence.zip \
    /tmp/remaining-operator-profiles.log
```

The helper validates the complete restored log hash and byte count. Hosted
CPU times are not target-accelerator times. No model execution or local
numerical job was performed.
